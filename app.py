import json,uuid,time,threading,logging
from collections import Counter
from urllib.parse import urlsplit
from flask import Flask,request,jsonify,render_template,Response
from werkzeug.exceptions import HTTPException
import config
from detector import Detector,classify
from imaging import decode,diagnostics,filename,ApiError,TRANSFORMS
from storage import db,init,now,csv_text
from experiments import Experiments

DISCLAIMER="Оценка модели не доказывает происхождение изображения. Диагностика не изменяет scores."
def create_app(detector=None,database=None):
    app=Flask(__name__)
    app.config.update(MAX_CONTENT_LENGTH=config.BATCH_BYTES+4*1024**2,MAX_FORM_PARTS=config.BATCH_LIMIT+50)
    path=database or config.DB; init(path)
    model=detector or Detector()
    lab=Experiments(path,model)
    inference_gate=threading.Lock()
    if detector is None:
        try: model.load()
        except Exception: app.logger.warning("Model unavailable; see README setup")
    @app.before_request
    def origin_check():
        if request.host.split(":")[0] not in ("127.0.0.1","localhost","[::1]","testserver"):
            raise ApiError("HOST","Разрешён только локальный сервер.",403)
        if request.method not in ("GET","HEAD","OPTIONS"):
            origin=request.headers.get("Origin")
            if origin and urlsplit(origin).netloc!=request.host: raise ApiError("ORIGIN","Запрос с другого сайта запрещён.",403)
            if request.headers.get("Sec-Fetch-Site")=="cross-site": raise ApiError("ORIGIN","Запрос с другого сайта запрещён.",403)
            if request.headers.get("X-Requested-With")!="RealOrAI": raise ApiError("CSRF","Отсутствует защитный заголовок.",403)
        if request.path=="/api/analyze" and request.content_length and request.content_length>config.FILE_LIMIT+65536: raise ApiError("TOO_LARGE","Файл больше лимита.",413)
    @app.errorhandler(ApiError)
    def handle(e): return jsonify(error={"code":e.code,"message":e.message}),e.status
    @app.errorhandler(HTTPException)
    def http(e): return jsonify(error={"code":f"HTTP_{e.code}","message":"Запрос не выполнен."}),e.code
    @app.errorhandler(Exception)
    def unexpected(e):
        app.logger.error("Unexpected failure: %s",type(e).__name__)
        return jsonify(error={"code":"INTERNAL","message":"Внутренняя ошибка."}),500
    @app.after_request
    def headers(r):
        r.headers.update({"X-Content-Type-Options":"nosniff","Referrer-Policy":"no-referrer","Content-Security-Policy":"default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; script-src 'self'; object-src 'none'; frame-ancestors 'none'","Cache-Control":"no-store"})
        return r
    @app.get("/")
    @app.get("/analyze")
    @app.get("/history")
    @app.get("/stats")
    @app.get("/lab")
    @app.get("/about")
    def page(): return render_template("index.html",page=request.path.strip("/") or "home",transforms=TRANSFORMS,limit=config.FILE_LIMIT//1024**2,batch=config.BATCH_LIMIT)
    @app.get("/api/health")
    def health():
        i=model.info(); return jsonify(status="ok" if i["ready"] else "degraded",model_ready=i["ready"],model_id=i["id"])
    @app.get("/api/model/info")
    def info(): return jsonify(**model.info(),thresholds={"low":config.LOW,"high":config.HIGH})
    @app.post("/api/analyze")
    def analyze():
        f=request.files.get("image")
        if not f: raise ApiError("INVALID_FILE","Выберите изображение.")
        if not model.info()["ready"]: raise ApiError("MODEL_UNAVAILABLE","Модель не готова. См. инструкцию установки.",503)
        if not inference_gate.acquire(False): raise ApiError("BUSY","Другой анализ выполняется.",503)
        try:
            t=time.perf_counter(); name=filename(f.filename); im,file,meta=decode(f.read(config.FILE_LIMIT+1),name)
            scores=model.predict(im)
            p=scores["ai"]
            if not 0<=p<=1 or not 0<=scores["real"]<=1 or abs(sum(scores.values())-1)>1e-6: raise ApiError("INFERENCE_ERROR","Недопустимый результат модели.",422)
            data=dict(id=uuid.uuid4().hex,created_at=now(),filename=name,file=file,scores=scores,verdict=classify(p),thresholds={"low":config.LOW,"high":config.HIGH},model=model.info(),diagnostics={**meta,**diagnostics(im)},duration_ms=(time.perf_counter()-t)*1000,disclaimer=DISCLAIMER)
            with db(path) as c: c.execute("INSERT INTO analyses VALUES(?,?,?,?,?,?,?)",(data["id"],data["created_at"],name,p,data["verdict"],data["duration_ms"],json.dumps(data,ensure_ascii=False)))
            return jsonify(data)
        finally: inference_gate.release()
    def records():
        with db(path) as c: return [json.loads(r[0]) for r in c.execute("SELECT data FROM analyses ORDER BY created_at DESC")]
    def one(id):
        with db(path) as c: r=c.execute("SELECT data FROM analyses WHERE id=?",(id,)).fetchone()
        if not r: raise ApiError("NOT_FOUND","Запись не найдена.",404)
        return json.loads(r[0])
    @app.get("/api/history")
    def history():
        q=request.args.get("query","").casefold(); v=request.args.get("verdict",""); sort=request.args.get("sort","new")
        if v not in ("","ai","real","uncertain") or sort not in ("new","old","ai_desc","ai_asc"): raise ApiError("FILTER","Некорректный фильтр.")
        try: page=max(1,int(request.args.get("page",1))); size=max(1,min(100,int(request.args.get("page_size",20))))
        except ValueError: raise ApiError("PAGINATION","Некорректная страница.")
        rows=[r for r in records() if q in r["filename"].casefold() and (not v or v==r["verdict"])]
        rows.sort(key=lambda r:r["scores"]["ai"] if sort.startswith("ai") else r["created_at"],reverse=sort in ("new","ai_desc"))
        return jsonify(items=rows[(page-1)*size:page*size],total=len(rows),page=page,page_size=size)
    @app.get("/api/history/<id>")
    def detail(id): return jsonify(one(id))
    @app.delete("/api/history/<id>")
    def delete(id):
        one(id)
        with db(path) as c:c.execute("DELETE FROM analyses WHERE id=?",(id,))
        return jsonify(success=True)
    @app.delete("/api/history")
    def clear():
        if (request.get_json(silent=True) or {}).get("confirm") is not True: raise ApiError("CONFIRM","Требуется подтверждение.")
        with db(path) as c:c.execute("DELETE FROM analyses")
        return jsonify(success=True)
    def download(body,name,mime): return Response(body,mimetype=mime,headers={"Content-Disposition":f'attachment; filename="{name}"'})
    @app.get("/api/history/export")
    def export(): return download(csv_text([dict(id=r["id"],filename=r["filename"],created_at=r["created_at"],ai=r["scores"]["ai"],real=r["scores"]["real"],verdict=r["verdict"],duration_ms=r["duration_ms"],model=r["model"],thresholds=r["thresholds"]) for r in records()]),"history.csv","text/csv")
    @app.get("/api/history/<id>/report")
    def report(id): return download(json.dumps(one(id),ensure_ascii=False,indent=2),"analysis.json","application/json")
    @app.get("/api/stats")
    def stats():
        rows=records(); counts=Counter(r["verdict"] for r in rows); days=Counter(r["created_at"][:10] for r in rows); bins=[0]*10
        for r in rows: bins[min(9,int(r["scores"]["ai"]*10))]+=1
        return jsonify(total=len(rows),counts={v:counts[v] for v in ("real","ai","uncertain")},average_ms=sum(r["duration_ms"] for r in rows)/len(rows) if rows else 0,distribution=bins,days=dict(sorted(days.items())))
    @app.post("/api/experiments")
    def create_experiment():
        eid=lab.start(request.form,[(label,f) for label in ("real","ai") for f in request.files.getlist(label) if f.filename]); return jsonify(id=eid),202
    @app.get("/api/experiments")
    def list_experiments():
        with db(path) as c: return jsonify(items=[dict(r) for r in c.execute("SELECT id,title,status,created_at,total,source_count FROM experiments ORDER BY created_at DESC")])
    @app.get("/api/experiments/<id>")
    def experiment(id): return jsonify(lab.detail(id))
    @app.get("/api/experiments/<id>/export")
    def experiment_csv(id): return download(csv_text(lab.detail(id)["items"]),"experiment.csv","text/csv")
    @app.get("/api/experiments/<id>/report")
    def experiment_report(id): return download(json.dumps(lab.detail(id),ensure_ascii=False,indent=2),"experiment.json","application/json")
    @app.delete("/api/experiments/<id>")
    def delete_experiment(id):
        if lab.detail(id)["status"] in ("queued","running"): raise ApiError("BUSY","Эксперимент выполняется.",409)
        with db(path) as c:c.execute("DELETE FROM experiments WHERE id=?",(id,))
        return jsonify(success=True)
    return app

if __name__=="__main__":
    create_app().run(host="127.0.0.1",port=5000,debug=False)
