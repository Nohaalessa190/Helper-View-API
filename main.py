from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from ultralytics import YOLO
from PIL import Image
import io

app = FastAPI()

model = YOLO("last.onnx")

@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    try:
        img_bytes = await file.read()
        image = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        results = model(image)
        boxes = results[0].boxes

        if len(boxes) == 0:
            return {"label": "none", "confidence": 0.0}

        best = boxes.conf.argmax().item()
        label = results[0].names[int(boxes.cls[best])]
        confidence = float(boxes.conf[best])

        return {"label": label, "confidence": confidence}

    except Exception as e:
        return JSONResponse({"error": str(e)})

