"""Drag-and-drop web page for the PIGEOT model, served on this computer only.

    python scripts/app.py            # or double-click run_app.bat

Opens http://127.0.0.1:7860 in the browser. Drop any photo on the page (JPEG, PNG
or WebP) or press "Random test image" to try one from OSV-5M with the true
location shown. The models load in the background in about 30-60 s; the page
says when they are ready. Uses only the Python standard library for serving.
"""
import io
import json
import random
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pigeot import DATA, OUTPUTS  # noqa: E402

HOST, PORT = "127.0.0.1", 7860
MAX_UPLOAD = 30 * 1024 * 1024
PAGE = Path(__file__).resolve().parent / "app.html"

state = {"status": "starting", "log": [], "predictor": None, "error": None, "started": time.time()}
LOAD_STEPS = 7  # log lines before "ready": imports, StreetCLIP, OCR, text encoder, gazetteer, retrieval, "ready in"
predict_lock = threading.Lock()

test = pd.read_parquet(DATA / "osv5m" / "test.parquet", columns=["id", "path"]).set_index("id")
train = pd.read_parquet(DATA / "osv5m" / "train.parquet", columns=["id", "path"]).set_index("id")
with_text = pd.read_parquet(OUTPUTS / "runs" / "tcf_gaz" / "test_predictions.parquet", columns=["id", "has_text"])
text_ids = with_text.id[with_text.has_text].tolist()


def load_models() -> None:
    def log(msg):
        state["log"].append(msg)
        state["status"] = msg
        print(msg, flush=True)
    try:
        log("importing PyTorch, Transformers and EasyOCR")
        from predict import Predictor
        state["predictor"] = Predictor(log=log)
        state["status"] = "ready"
    except Exception:  # shown on the page instead of failing silently in a thread
        state["error"] = traceback.format_exc()
        state["status"] = "error"
        print(state["error"], flush=True)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # keep the console quiet
        pass

    def send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, obj, code: int = 200) -> None:
        self.send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        if self.path == "/":
            self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/status":
            self.send_json({"status": state["status"], "log": state["log"], "error": state["error"],
                            "step": min(len(state["log"]), LOAD_STEPS - 1), "steps": LOAD_STEPS - 1,
                            "elapsed": round(time.time() - state["started"])})
        elif self.path.startswith("/random"):
            pool = text_ids if "text=1" in self.path else test.index
            self.send_json({"id": random.choice(list(pool))})
        elif self.path.startswith(("/image/", "/train_image/")):
            table = test if self.path.startswith("/image/") else train
            image_id = self.path.rsplit("/", 1)[1]
            if image_id not in table.index:  # only ids from the split's index, never a raw path
                return self.send_json({"error": "unknown image"}, 404)
            self.send(200, (DATA / "osv5m" / table.loc[image_id, "path"]).read_bytes(), "image/jpeg")
        else:
            self.send_json({"error": "not found"}, 404)

    def do_POST(self):
        if self.path != "/predict":
            return self.send_json({"error": "not found"}, 404)
        if state["predictor"] is None:
            return self.send_json({"error": f"models are still loading: {state['status']}"}, 503)
        size = int(self.headers.get("Content-Length", 0))
        if not 0 < size <= MAX_UPLOAD:
            return self.send_json({"error": "send one image under 30 MB"}, 400)
        data = self.rfile.read(size)
        try:
            img = Image.open(io.BytesIO(data))
            img.load()
        except Exception:
            return self.send_json({"error": "could not read that file as an image (use JPEG, PNG or WebP)"}, 400)
        image_id = Path(unquote(self.headers.get("X-Filename", ""))).stem
        try:
            with predict_lock:  # one image at a time on the GPU
                result = state["predictor"].predict(img, image_id)
        except Exception:
            traceback.print_exc()
            return self.send_json({"error": "prediction failed, see the console window"}, 500)
        result["image_size"] = [img.width, img.height]
        self.send_json(result)


def main() -> None:
    port = PORT
    while True:
        try:
            server = ThreadingHTTPServer((HOST, port), Handler)
            break
        except OSError:  # port taken, e.g. by a second copy of the app
            port += 1
    threading.Thread(target=load_models, daemon=True).start()
    url = f"http://{HOST}:{port}"
    print(f"PIGEOT demo at {url}  (close this window to stop it)", flush=True)
    print("Loading the models. The first start after a reboot can take a few minutes; later starts are faster.",
          flush=True)
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
