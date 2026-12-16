import io,time,math,pytest
from PIL import Image
from werkzeug.datastructures import MultiDict
from app import create_app
from detector import classify,scores_from_logits
from imaging import decode,transform,diagnostics,ApiError
from metrics import metrics
from storage import csv_text
class Fake:
    def __init__(self,ready=True):self.ready=ready
    def info(self):return dict(id="TEST_ONLY",revision="test",ready=self.ready,device="cpu")
    def predict(self,im):return {"ai":.8,"real":.2}
def image(fmt="PNG",mode="RGB",color=None):
    f=io.BytesIO();Image.new(mode,(12,10),color).save(f,fmt);return f.getvalue()
def post(client,url,data):return client.post(url,data=data,headers={"X-Requested-With":"RealOrAI"})
@pytest.fixture
def client(tmp_path):return create_app(Fake(),str(tmp_path/"db.sqlite")).test_client()
@pytest.mark.parametrize("fmt,mode",[("JPEG","RGB"),("PNG","RGBA"),("WEBP","RGB"),("PNG","L")])
def test_decode(fmt,mode):
    im,meta,d=decode(image(fmt,mode));assert im.mode=="RGB" and meta["format"]==fmt
    assert abs(sum(diagnostics(im)["brightness_histogram"])-1)<1e-8
def test_invalid(monkeypatch):
    import config
    for raw in (b"",b"not an image",image("GIF")):
        with pytest.raises(ApiError):decode(raw)
    monkeypatch.setattr(config,"PIXEL_LIMIT",10)
    with pytest.raises(ApiError) as e:decode(image())
    assert e.value.status==413
    monkeypatch.setattr(config,"FILE_LIMIT",2)
    with pytest.raises(ApiError) as e:decode(image())
    assert e.value.status==413
def test_scores():
    assert classify(.3)=="real" and classify(.7)=="ai" and classify(.5)=="uncertain"
    assert scores_from_logits([0,1],{0:"REAL",1:"FAKE"})["ai"]>.5
    with pytest.raises(ValueError):scores_from_logits([0,float("nan")],{0:"REAL",1:"FAKE"})
    with pytest.raises(ValueError):scores_from_logits([0,1],{0:"LABEL_0",1:"LABEL_1"})
def test_api(client):
    assert client.get("/").status_code==200
    assert client.get("/api/stats").json["total"]==0
    assert post(client,"/api/analyze",{}).status_code==400
    assert client.post("/api/analyze",data={"image":(io.BytesIO(image()),"test.png")}).status_code==403
    r=post(client,"/api/analyze",{"image":(io.BytesIO(image()),"=sample.png")})
    assert r.status_code==200,r.json
    id=r.json["id"];assert r.json["scores"]["ai"]==.8
    assert client.get("/api/history?query=sample&verdict=ai").json["total"]==1
    assert client.get("/api/stats").json["total"]==1
    assert "'=sample.png" in client.get("/api/history/export").text
    assert client.get(f"/api/history/{id}/report").status_code==200
    assert client.delete(f"/api/history/{id}",headers={"X-Requested-With":"RealOrAI"}).status_code==200
    assert client.get("/api/stats").json["total"]==0
def test_unready(tmp_path):
    c=create_app(Fake(False),str(tmp_path/"db")).test_client()
    assert post(c,"/api/analyze",{"image":(io.BytesIO(image()),"a.png")}).status_code==503
def test_metrics():
    rows=[dict(status="ok",source_label=y,ai_score=p) for y,p,n in [("ai",.9,7),("real",.1,8),("real",.9,2),("ai",.1,3)] for i in range(n)]
    m=metrics(rows);assert m["accuracy"]==.75 and m["precision"]==7/9 and m["recall"]==.7 and m["f1"]==14/19 and m["balanced_accuracy"]==.75
    assert metrics([])["accuracy"] is None
    assert metrics([dict(status="ok",source_label="ai",ai_score=.5)])["roc_auc"] is None
def test_transform():
    im=Image.new("RGB",(20,10));assert transform(im,"resize50").size==(10,5);assert transform(im,"crop80").size==(16,8)
    assert im.size==(20,10)
def test_lab(client):
    def data(same=False):
        return MultiDict([("real",(io.BytesIO(image(color="white")),"real.png")),("ai",(io.BytesIO(image(color="white" if same else "black")),"ai.png")),("transforms","jpeg70")])
    assert post(client,"/api/experiments",data(True)).status_code==400
    r=post(client,"/api/experiments",data());assert r.status_code==202,r.json
    for _ in range(100):
        d=client.get("/api/experiments/"+r.json["id"]).json
        if d["status"] not in ("queued","running"):break
        time.sleep(.02)
    assert d["processed"]==4 and d["metrics"]["original"]["accuracy"]==.5
    assert client.get("/api/history").json["total"]==0
def test_orientation():
    x=Image.new("RGB",(9,5)); ex=x.getexif();ex[274]=6;buf=io.BytesIO();x.save(buf,"JPEG",exif=ex)
    assert decode(buf.getvalue())[0].size==(5,9)
def test_persistence(tmp_path):
    p=str(tmp_path/"db");c=create_app(Fake(),p).test_client()
    assert post(c,"/api/analyze",{"image":(io.BytesIO(image()),"a.png")}).status_code==200
    assert create_app(Fake(),p).test_client().get("/api/history").json["total"]==1
