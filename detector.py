"""Local, pinned standard ViT inference. No fallback predictions."""
import math
import threading
import config

def classify(p, low=config.LOW, high=config.HIGH):
    return "ai" if p >= high else "real" if p <= low else "uncertain"

def scores_from_logits(values, labels):
    if len(values) != 2 or not all(math.isfinite(x) for x in values):
        raise ValueError("Invalid logits")
    mapping = {int(k): v.lower() for k,v in labels.items()}
    if set(mapping.values()) != {"real","fake"} or set(mapping) != {0,1}:
        raise ValueError("Unknown labels")
    exp = [math.exp(x-max(values)) for x in values]
    p = exp[next(k for k,v in mapping.items() if v=="fake")] / sum(exp)
    return {"ai": p, "real": 1-p}

class Detector:
    def __init__(self):
        self.lock = threading.RLock()
        self.model = None
        self.device = None
        self.error = None
    def load(self, download=False):
        with self.lock:
            if self.model is not None:
                return
            try:
                import torch
                from transformers import AutoImageProcessor, ViTForImageClassification
                self.device = ("cuda" if torch.cuda.is_available() else "cpu") if config.MODEL_DEVICE=="auto" else config.MODEL_DEVICE
                if self.device not in ("cpu","cuda"):
                    raise ValueError("Invalid device")
                opts = dict(local_files_only=not download, trust_remote_code=False)
                source = config.MODEL_PATH or config.MODEL_ID
                if not config.MODEL_PATH:
                    opts["revision"] = config.MODEL_REVISION
                self.processor = AutoImageProcessor.from_pretrained(source, use_fast=False, **opts)
                model = ViTForImageClassification.from_pretrained(source, use_safetensors=True, **opts)
                if {int(k): v.lower() for k,v in model.config.id2label.items()} != {0:"real",1:"fake"}:
                    raise ValueError("Unexpected label mapping")
                self.model = model.to(self.device).eval()
                self.error = None
            except Exception:
                self.error = "Модель недоступна. Выполните python smoke.py --download и перезапустите сервер."
                raise
    def predict(self, image):
        import torch
        with self.lock, torch.inference_mode():
            if self.model is None:
                raise RuntimeError("MODEL_UNAVAILABLE")
            inp = self.processor(images=image, return_tensors="pt").to(self.device)
            return scores_from_logits(self.model(**inp).logits[0].tolist(), self.model.config.id2label)
    def info(self):
        return dict(id=config.MODEL_ID, revision=config.MODEL_REVISION, device=self.device, ready=self.model is not None, error=self.error, license="Apache-2.0", labels={"0":"REAL","1":"FAKE"}, custom_path=bool(config.MODEL_PATH))
