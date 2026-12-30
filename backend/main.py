"""Dhwani Drishti - backend.

Two endpoints:
    POST /detect   -> objects in the frame as numbers (where + how big)
    POST /label    -> one short spoken label for the frame

If YOLO or the vision API is not available, the app falls back to a mock
detector and a canned label so the demo still runs without internet.
"""

import base64
import io
import os

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

app = FastAPI(title="Dhwani Drishti")

# the phone page is served from somewhere else, so allow any origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

FRAME_WIDTH = 320  # small frames keep the upload fast on mobile data

_model = None
_model_tried = False


def get_model():
    """Load YOLOv8 once. Returns None if it is not installed."""
    global _model, _model_tried
    if _model_tried:
        return _model
    _model_tried = True
    try:
        from ultralytics import YOLO

        _model = YOLO("yolov8n.pt")
        print("YOLO loaded")
    except Exception as exc:  # noqa: BLE001 - we really do want to continue
        print("YOLO not available, using mock detector:", exc)
        _model = None
    return _model


# used when there is no model, and as the cached demo response
MOCK_BOXES = [
    {"label": "person", "x": 0.18, "y": 0.52, "w": 0.20, "h": 0.42},
    {"label": "chair", "x": 0.62, "y": 0.72, "w": 0.18, "h": 0.22},
    {"label": "door", "x": 0.86, "y": 0.45, "w": 0.12, "h": 0.55},
]


def shrink(data: bytes) -> Image.Image:
    """Decode the uploaded frame and make it small."""
    img = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = img.size
    new_h = max(1, int(h * FRAME_WIDTH / w))
    return img.resize((FRAME_WIDTH, new_h))


def boxes_from_result(result, width: int, height: int):
    """Turn YOLO output into plain numbers the browser can use."""
    out = []
    names = result.names
    for box in result.boxes:
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
        cls = int(box.cls[0])
        out.append(
            {
                "label": names.get(cls, "object"),
                "x": round((x1 + x2) / 2 / width, 3),      # 0 = left, 1 = right
                "y": round((y1 + y2) / 2 / height, 3),
                "w": round((x2 - x1) / width, 3),
                "h": round((y2 - y1) / height, 3),
            }
        )
    return out


@app.get("/health")
def health():
    return {"ok": True, "model": "yolo" if get_model() else "mock"}


@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    raw = await file.read()
    img = shrink(raw)
    model = get_model()

    if model is None:
        return {"objects": MOCK_BOXES, "source": "mock"}

    result = model.predict(img, imgsz=FRAME_WIDTH, verbose=False)[0]
    objects = boxes_from_result(result, img.width, img.height)
    return {"objects": objects, "source": "yolo"}


@app.post("/label")
async def label(file: UploadFile = File(...)):
    """One short spoken label for the frame. Falls back to a fixed string."""
    raw = await file.read()
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        return {"label": "object ahead", "source": "fallback"}

    try:
        from openai import OpenAI

        client = OpenAI(api_key=key)
        b64 = base64.b64encode(raw).decode()
        reply = client.chat.completions.create(
            model="gpt-4o-mini",
            max_tokens=20,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Name the single most important thing a blind "
                            "person should know about, in four words or fewer. "
                            "No punctuation.",
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                        },
                    ],
                }
            ],
        )
        text = reply.choices[0].message.content.strip()
        return {"label": text, "source": "vision"}
    except Exception as exc:  # noqa: BLE001
        print("label failed:", exc)
        return {"label": "object ahead", "source": "fallback"}
