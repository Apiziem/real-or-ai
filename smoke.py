import argparse,time,json
from PIL import Image
from detector import Detector
p=argparse.ArgumentParser(); p.add_argument("--download",action="store_true"); p.add_argument("image",nargs="?"); args=p.parse_args()
m=Detector(); m.load(download=args.download)
im=Image.open(args.image).convert("RGB") if args.image else Image.new("RGB",(224,224),"gray")
t=time.perf_counter(); scores=m.predict(im)
print(json.dumps(dict(model=m.info(),scores=scores,duration_ms=(time.perf_counter()-t)*1000,note="Проверка инференса, не измерение точности"),ensure_ascii=False))
