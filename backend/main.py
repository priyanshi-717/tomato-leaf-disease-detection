
from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image, UnidentifiedImageError
from io import BytesIO

from model import TomatoDiseaseModel

import os


app = FastAPI(
    title="Tomato Disease Detection API",
    description="Deep learning-based tomato leaf disease classification with Grad-CAM",
    version="2.0"
)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)

MODEL_DIR = os.path.join(PROJECT_ROOT, "models")

model = TomatoDiseaseModel(
    model_path=os.path.join(MODEL_DIR, "tomato_resnet50.pth"),
    mapping_path=os.path.join(MODEL_DIR, "class_mapping.json"),
    config_path=os.path.join(MODEL_DIR, "preprocessing.json")
)


@app.get("/")
def home():
    return {
        "message": "Tomato Disease Detection API is running",
        "classes": len(model.class_names)
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True,
        "device": str(model.device)
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if file.content_type not in [
        "image/jpeg",
        "image/png",
        "image/jpg",
        "image/webp"
    ]:
        raise HTTPException(
            status_code=400,
            detail="Please upload a JPEG, PNG, or WebP image."
        )

    contents = await file.read()

    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Image size must be less than 10 MB."
        )

    try:
        image = Image.open(BytesIO(contents))
        image.verify()

        image = Image.open(
            BytesIO(contents)
        ).convert("RGB")

    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image."
        )

    result = model.predict_with_gradcam(image)

    predictions = result["predictions"]

    return {
        "filename": file.filename,
        "predicted_disease": predictions[0]["disease"],
        "confidence": predictions[0]["confidence"],
        "top_3_predictions": predictions,
        "gradcam_base64": result["gradcam_base64"]
    }
