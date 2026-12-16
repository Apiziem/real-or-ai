import json, hashlib, threading, time, uuid
from storage import db,now
from imaging import decode,filename,transform,TRANSFORMS,ApiError
from detector import classify
from metrics import metrics
import config

class Experiments:
    def __init__(self,path,detector):
        self.path,self.detector=path,detector
        self.lock=threading.Lock()
    def start(self,form,files):
        if not self.lock.acquire(False):
            raise ApiError("BUSY","Уже выполняется эксперимент.",503)
        try:
            if not self.detector.info()["ready"]: raise ApiError("MODEL_UNAVAILABLE","Модель не готова.",503)
            try:
                low,high=float(form.get("low",config.LOW)),float(form.get("high",config.HIGH))
            except ValueError: raise ApiError("THRESHOLDS","Некорректные пороги.")
            if not 0<=low<high<=1: raise ApiError("THRESHOLDS","Необходимо 0 ≤ low < high ≤ 1.")
            variants=list(dict.fromkeys(["original"]+form.getlist("transforms")))
            if any(v not in TRANSFORMS for v in variants): raise ApiError("TRANSFORM","Неизвестное преобразование.")
            if len(files)>config.BATCH_LIMIT or len(files)*len(variants)>1500: raise ApiError("BATCH_LIMIT","Слишком много файлов или прогонов.",413)
            samples=[]; seen={}; size=0
            for label,f in files:
                raw=f.read(config.FILE_LIMIT+1); size+=len(raw)
                if size>config.BATCH_BYTES or len(raw)>config.FILE_LIMIT: raise ApiError("BATCH_LIMIT","Превышен лимит размера.",413)
                h=hashlib.sha256(raw).hexdigest()
                if h in seen:
                    if seen[h]!=label: raise ApiError("LABEL_CONFLICT","Одинаковые файлы имеют разные метки.")
                    continue
                seen[h]=label
                samples.append((label,filename(f.filename or "image"),raw,h,form.get(label+"_source","")[:200]))
            if set(seen.values())!={"real","ai"}: raise ApiError("LABELS","Загрузите файлы обоих классов.")
            eid=uuid.uuid4().hex; total=len(samples)*len(variants)
            with db(self.path) as c:
                c.execute("INSERT INTO experiments VALUES(?,?,?,?,?,?,?,?,?)",(eid,form.get("title","Эксперимент")[:200],now(),"queued",json.dumps(self.detector.info()),json.dumps({"low":low,"high":high}),json.dumps({v:TRANSFORMS[v] for v in variants}),total,len(samples)))
            threading.Thread(target=self.worker,args=(eid,samples,variants,low,high),daemon=True).start()
            return eid
        except BaseException:
            self.lock.release(); raise
    def worker(self,eid,samples,variants,low,high):
        errors=0
        try:
            with db(self.path) as c: c.execute("UPDATE experiments SET status='running' WHERE id=?",(eid,))
            for label,name,raw,h,source in samples:
                original=None
                try: original,*_=decode(raw,name)
                except ApiError as e: err=e.code
                for v in variants:
                    t=time.perf_counter()
                    row=dict(filename=name,source_label=label,source_name=source,file_hash=h,transform_name=v,transform_parameters=TRANSFORMS[v])
                    try:
                        if original is None: raise ApiError(err,"Ошибка изображения")
                        scores=self.detector.predict(transform(original,v)); p=scores["ai"]
                        row.update(status="ok",ai_score=p,real_score=scores["real"],verdict=classify(p,low,high))
                    except Exception as e:
                        row.update(status="error",error_code=e.code if isinstance(e,ApiError) else "INFERENCE_ERROR"); errors+=1
                    row["duration_ms"]=(time.perf_counter()-t)*1000
                    with db(self.path) as c: c.execute("INSERT INTO experiment_items(experiment_id,data) VALUES(?,?)",(eid,json.dumps(row,ensure_ascii=False)))
            with db(self.path) as c: c.execute("UPDATE experiments SET status=? WHERE id=?",("partial" if errors else "completed",eid))
        except Exception:
            with db(self.path) as c: c.execute("UPDATE experiments SET status='failed' WHERE id=?",(eid,))
        finally: self.lock.release()
    def detail(self,eid):
        with db(self.path) as c:
            r=c.execute("SELECT * FROM experiments WHERE id=?",(eid,)).fetchone()
            if not r: raise ApiError("NOT_FOUND","Эксперимент не найден.",404)
            rows=[json.loads(i[0]) for i in c.execute("SELECT data FROM experiment_items WHERE experiment_id=? ORDER BY id",(eid,))]
        out=dict(r)
        for k in ("model","thresholds","transforms"): out[k]=json.loads(out[k])
        low,high=out["thresholds"].values()
        original={r["file_hash"]:r for r in rows if r["transform_name"]=="original" and r["status"]=="ok"}
        for r in rows:
            o=original.get(r["file_hash"])
            if o and r["status"]=="ok":
                r.update(original_score=o["ai_score"],delta_pp=100*(r["ai_score"]-o["ai_score"]),category_changed=r["verdict"]!=o["verdict"])
        variants={}
        for v in out["transforms"]:
            subset=[r for r in rows if r["transform_name"]==v]
            m=metrics(subset,low,high)
            pairs=[r for r in subset if "delta_pp" in r]
            m.update(pairs=len(pairs),mean_delta_pp=sum(r["delta_pp"] for r in pairs)/len(pairs) if pairs else None,paired_original_accuracy=metrics([original[r["file_hash"]] for r in pairs],low,high)["accuracy"],paired_accuracy=metrics(pairs,low,high)["accuracy"])
            variants[v]=m
        return dict(out,processed=len(rows),items=rows,metrics=variants)
