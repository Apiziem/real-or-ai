import io, warnings, hashlib, re
from PIL import Image, ImageOps, ImageEnhance, ImageFilter, UnidentifiedImageError
import numpy as np
import config

class ApiError(Exception):
    def __init__(self, code, message, status=400):
        self.code, self.message, self.status = code, message, status

def decode(raw, filename="image"):
    if not raw:
        raise ApiError("INVALID_FILE","Выберите непустое изображение.")
    if len(raw)>config.FILE_LIMIT:
        raise ApiError("TOO_LARGE","Файл больше допустимого лимита.",413)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error",Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw)) as im:
                if im.format not in {"JPEG","PNG","WEBP"}:
                    raise ApiError("UNSUPPORTED_FORMAT","Поддерживаются только JPEG, PNG и WEBP.",415)
                if im.width*im.height > config.PIXEL_LIMIT:
                    raise ApiError("PIXEL_LIMIT","Слишком большое разрешение.",413)
                if getattr(im,"n_frames",1)!=1:
                    raise ApiError("ANIMATED","Анимированные изображения не поддерживаются.",415)
                exif=im.getexif()
                meta={"exif_present":bool(exif),"color_mode":im.mode,
                      "exif":{n:str(exif[k])[:150] for k,n in [(271,"manufacturer"),(272,"camera"),(305,"software")] if k in exif},
                      "orientation":str(exif.get(274,1))}
                file=dict(format=im.format,width=im.width,height=im.height,size_bytes=len(raw))
                im.load()
                oriented=ImageOps.exif_transpose(im)
                if "A" in oriented.getbands() or "transparency" in oriented.info:
                    rgba=oriented.convert("RGBA")
                    rgb=Image.new("RGBA",rgba.size,(128,128,128,255)); rgb.alpha_composite(rgba)
                    image=rgb.convert("RGB")
                    meta["alpha_background"]="#808080"
                else:
                    image=oriented.convert("RGB")
                image.info.clear()
                return image,file,meta
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise ApiError("PIXEL_LIMIT","Слишком большое разрешение.",413)
    except (UnidentifiedImageError,OSError,ValueError,SyntaxError) as e:
        raise ApiError("DECODE_ERROR","Не удалось декодировать изображение.",422) from e

def filename(name):
    return re.sub(r"[\x00-\x1f\x7f]","",name.replace("\\","/").split("/")[-1])[:200] or "image"

def diagnostics(image):
    small=image.copy(); small.thumbnail((512,512),Image.Resampling.LANCZOS)
    a=np.asarray(small,dtype=np.float64)
    gray=a @ np.array([.299,.587,.114])
    def hist(x):
        return (np.histogram(x,bins=64,range=(0,256))[0]/x.size).tolist()
    lap=-4*gray+np.roll(gray,1,0)+np.roll(gray,-1,0)+np.roll(gray,1,1)+np.roll(gray,-1,1)
    power=np.abs(np.fft.fftshift(np.fft.fft2(gray-gray.mean())))**2
    fy=np.fft.fftshift(np.fft.fftfreq(gray.shape[0])); fx=np.fft.fftshift(np.fft.fftfreq(gray.shape[1]))
    mask=fy[:,None]**2+fx[None,:]**2>=.25**2
    log=np.log1p(power); spectrum=Image.fromarray((log/(log.max() or 1)*255).astype("uint8")).resize((32,32))
    return dict(brightness_histogram=hist(gray),rgb_histograms={c:hist(a[:,:,i]) for i,c in enumerate("RGB")},laplacian_variance=float(lap[1:-1,1:-1].var()) if min(gray.shape)>2 else 0.,high_frequency_energy=float(power[mask].sum()/power.sum()) if power.sum() else 0.,frequency_spectrum=np.asarray(spectrum).tolist(),diagnostic_size=list(small.size))

TRANSFORMS={"original":{},"jpeg90":{"quality":90},"jpeg70":{"quality":70},"jpeg50":{"quality":50},"resize50":{"factor":.5,"method":"Lanczos"},"crop80":{"factor":.8},"blur":{"sigma":1.0},"brightness":{"factor":1.2},"contrast":{"factor":1.2},"strip_exif":{"pixel_preserving":True}}
def transform(im,name):
    x=im.copy()
    if name.startswith("jpeg"):
        buf=io.BytesIO(); x.save(buf,format="JPEG",quality=TRANSFORMS[name]["quality"])
        with Image.open(buf) as y: return y.convert("RGB")
    if name=="resize50": return x.resize(tuple(max(1,round(n*.5)) for n in x.size),Image.Resampling.LANCZOS)
    if name=="crop80":
        w,h=x.size; cw,ch=max(1,int(w*.8)),max(1,int(h*.8)); l,t=(w-cw)//2,(h-ch)//2
        return x.crop((l,t,l+cw,t+ch))
    if name=="blur": return x.filter(ImageFilter.GaussianBlur(1))
    if name=="brightness": return ImageEnhance.Brightness(x).enhance(1.2)
    if name=="contrast": return ImageEnhance.Contrast(x).enhance(1.2)
    return x
