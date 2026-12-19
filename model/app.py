## for images

import torch
import io
import os
import tempfile

from fastapi import FastAPI, File, UploadFile, HTTPException
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
from fastapi.middleware.cors import CORSMiddleware

MODEL_ID = "dima806/deepfake_vs_real_image_detection"

MAX_IMAGE_BYTES = 10 * 1024 * 1024   # 10 MB
MAX_VIDEO_BYTES = 100 * 1024 * 1024  # 100 MB
READ_CHUNK_BYTES = 1024 * 1024       # 1 MB

model = None
processor = None

#loading model
def load_model():
    global model, processor
    if model is None:
        processor = AutoImageProcessor.from_pretrained(MODEL_ID)
        model = AutoModelForImageClassification.from_pretrained(MODEL_ID)
        model.eval()


app = FastAPI(title="Deepfake image detection API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],  # ✅ NOT "*"
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@torch.inference_mode()

def detect_deepfake_pil(image: Image.Image):
    inputs = processor(images=image, return_tensors="pt")
    outputs = model(**inputs)

    logits = outputs.logits
    pred_id = logits.argmax(dim=1).item()
    confidence = torch.softmax(logits, dim=1)[0, pred_id].item()
    label = model.config.id2label[pred_id]

    return { "label":label, "confidence":round(confidence*100, 2)}

async def read_upload_limited(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an upload in chunks, rejecting empty files and files over max_bytes."""
    data = bytearray()
    while True:
        chunk = await upload.read(READ_CHUNK_BYTES)
        if not chunk:
            break
        data.extend(chunk)
        if len(data) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File too large. Maximum allowed size is {max_bytes // (1024 * 1024)} MB",
            )
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    return bytes(data)

@app.post("/predict")
async def predict(queryObject: UploadFile = File(...)):
    if queryObject.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        raise HTTPException(status_code=400, detail="Invalid image format")

    image_bytes = await read_upload_limited(queryObject, MAX_IMAGE_BYTES)

    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    except Exception:
        raise HTTPException(status_code = 400, detail="Failed to read the image.")

    load_model()
    result = detect_deepfake_pil(image)
    return result


## for videos
import cv2

def extract_frames(video_path, every_n_frames=10):
    cap = cv2.VideoCapture(video_path)
    frames = []
    idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if idx % every_n_frames == 0:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(frame))
        idx += 1
    
    cap.release()
    return frames

def predict_video(frames):
    labels = []
    fake_scores = []

    for frame in frames:
        result = detect_deepfake_pil(frame)
        labels.append(result["label"])
        if result["label"] == "FAKE":
            fake_scores.append(result["confidence"])
        else:
            fake_scores.append(100 - result["confidence"])

    if not fake_scores:
        raise HTTPException(status_code=400, detail="No frames analyzed")
    avg_fake_confidence = sum(fake_scores)/len(fake_scores)
    avg_real_confidence = 100 - sum(fake_scores)/len(fake_scores)
    ans = "FAKE" if avg_fake_confidence>50 else "REAL"
    return{
        "label": ans,
        "confidence": round(avg_fake_confidence, 2) if ans == "FAKE" else round(avg_real_confidence, 2),
        "frames_analyzed": len(frames)
    }

@app.post("/predict-video")
async def predict_video_api(queryObject: UploadFile = File(...)):
    filename = (queryObject.filename or "").lower()
    if not filename.endswith((".mp4", ".mov", ".avi", ".mkv")):
        raise HTTPException(status_code=400, detail="Invalid video format")

    video_bytes = await read_upload_limited(queryObject, MAX_VIDEO_BYTES)

    suffix = os.path.splitext(filename)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_video:
        temp_video.write(video_bytes)
        video_path = temp_video.name

    try:
        frames = extract_frames(video_path)
    except Exception:
        raise HTTPException(status_code=400, detail="Failed to read the video.")
    finally:
        # always remove the temp file, even if frame extraction fails
        os.remove(video_path)

    if not frames:
        raise HTTPException(
            status_code=400,
            detail="Could not extract frames (unsupported codec or corrupted video)"
        )

    load_model()
    return predict_video(frames)
