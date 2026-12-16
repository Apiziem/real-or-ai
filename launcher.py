"""Portable launcher: local only, opens a browser and checks the real model."""
from __future__ import annotations

import argparse
import io
import os
from pathlib import Path
import tempfile
import threading
import webbrowser

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Real or AI? desktop launcher")
    parser.add_argument("--offline", action="store_true", help="Never download model files")
    parser.add_argument("--check", action="store_true", help="Test the real model and HTTP API, then exit")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("MODEL_DEVICE", "cpu")
    if (ROOT / "model" / "model.safetensors").is_file():
        os.environ.setdefault("MODEL_PATH", str(ROOT / "model"))
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("HF_HOME", str(ROOT / ".realai" / "huggingface"))

    from detector import Detector
    from app import create_app
    from PIL import Image
    from werkzeug.serving import make_server

    detector = Detector()
    print("Real or AI? — loading the neural network...", flush=True)
    try:
        # Cached/bundled model first; network is only used when necessary.
        try:
            detector.load(download=False)
        except Exception:
            if args.offline:
                raise
            print("Downloading pretrained weights (first launch, about 343 MB)...", flush=True)
            detector.load(download=True)
    except Exception as exc:
        print(f"Model unavailable: {exc}", flush=True)
        return 1

    if args.check:
        with tempfile.TemporaryDirectory() as temp:
            app = create_app(detector=detector, database=str(Path(temp) / "check.sqlite"))
            client = app.test_client()
            health = client.get("/api/health")
            assert health.status_code == 200 and health.json["model_ready"]
            assert client.get("/").status_code == 200
            sample = io.BytesIO()
            Image.new("RGB", (224, 224), "gray").save(sample, "PNG")
            sample.seek(0)
            response = client.post("/api/analyze", data={"image": (sample, "smoke.png")},
                                   headers={"X-Requested-With": "RealOrAI"})
            assert response.status_code == 200, response.json
            scores = response.json["scores"]
            assert 0 <= scores["ai"] <= 1 and abs(sum(scores.values()) - 1) < 1e-6
            assert client.get("/api/history").json["total"] == 1
            print("PASS: model + API + history;", scores, flush=True)
        return 0

    # Ask the OS for a free port; never open a possibly unrelated server.
    app = create_app(detector=detector)
    server = make_server("127.0.0.1", 0, app, threaded=True)
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"Ready: {url}\nKeep this window open. Press Ctrl+C to stop.", flush=True)
    if not args.no_browser:
        threading.Thread(target=lambda: webbrowser.open(url), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
