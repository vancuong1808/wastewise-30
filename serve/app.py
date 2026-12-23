"""Local web demo for the SE-ResNeXt-50-D waste classifier (15 labels).

    python serve/app.py                 # http://127.0.0.1:8000
    python serve/app.py --host 0.0.0.0  # reachable from a phone on the same Wi-Fi
"""
import argparse
from contextlib import asynccontextmanager
import io
import sys
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image, UnidentifiedImageError

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference import Classifier  # noqa: E402

MAX_BYTES = 10 * 1024 * 1024
STATIC = Path(__file__).resolve().parent / "static"
classifier: Classifier | None = None


@asynccontextmanager
async def lifespan(_app):
    global classifier
    torch.set_num_threads(4)
    classifier = Classifier()
    yield


app = FastAPI(title="WasteWise-30 demo", docs_url="/docs", lifespan=lifespan)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    meta = classifier.meta[0]
    return dict(status="ok", model=classifier.config["model"], arch=classifier.config["arch"],
                checkpoints=len(classifier.models), split_fingerprint=meta["split_fingerprint"],
                val_macro_f1=meta["val_macro_f1"], min_confidence=classifier.config.get("min_confidence", 0.0))


@app.get("/labels")
def labels():
    return [dict(label=c, name_vi=classifier.names_vi.get(c, c)) for c in classifier.classes]


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Ảnh quá lớn (tối đa 10 MB).")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "Không đọc được file ảnh.")
    return JSONResponse(classifier.predict(image))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)
