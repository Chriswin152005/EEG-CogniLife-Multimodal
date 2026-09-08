import os
import sys
import pickle
import numpy as np
import pandas as pd
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
from contextlib import asynccontextmanager

# 1. Path Safety: Dynamically add the 'src' directory to Python's import path
# This prevents "ModuleNotFoundError" for local files
sys.path.append(str(Path(__file__).resolve().parent))

from config import PROCESSED_DIR, SAMPLING_RATE
from signal_processor import process_patient_eeg
from nlp_processor import parse_clinical_report

# 2. PyTorch Safety: Check if torch is installed. If not, don't crash, just disable images.
try:
    import torch
    import torchvision.transforms as transforms
    from image_processor import ScalpTopomapCNN, extract_image_features
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("\n[WARNING] PyTorch or TorchVision is not installed. Image topomap predictions will be disabled.")
    print("Run: pip install torch torchvision\n")

# 3. Lifespan event handler: Modern way to load ML models in FastAPI
@asynccontextmanager
async def lifespan(app: FastAPI):
    global regressor_info, classifier
    
    # Load ML models if they exist
    if REGRESSOR_PATH.exists() and CLASSIFIER_PATH.exists():
        try:
            with open(REGRESSOR_PATH, 'rb') as f:
                regressor_info = pickle.load(f)
            with open(CLASSIFIER_PATH, 'rb') as f:
                classifier = pickle.load(f)
            print("Successfully loaded trained models.")
        except Exception as e:
            print(f"Error loading models: {e}. Running in simulation mode.")
    else:
        print("Models not found. Running in simulation mode.")
        
    yield
    # Cleanup code can go here when server shuts down

# Initialize FastAPI with our safety configurations
app = FastAPI(
    title="SleepCognition-Net Multimodal API", 
    version="4.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

REGRESSOR_PATH = Path(PROCESSED_DIR) / "best_mmse_regressor.pkl"
CLASSIFIER_PATH = Path(PROCESSED_DIR) / "cognitive_staging_classifier.pkl"
regressor_info = None
classifier = None

# Instantiate 2D-CNN if PyTorch is present
if TORCH_AVAILABLE:
    cnn_model = ScalpTopomapCNN()
    cnn_model.eval()
    img_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

@app.post("/predict")
async def predict_cognitive_status(
    age: int = Form(...),
    gender: str = Form(...),
    height_cm: float = Form(...),
    weight_kg: float = Form(...),
    hdl_mgdl: float = Form(...),
    ldl_mgdl: float = Form(...),
    tgl_mgdl: float = Form(...),
    eeg_file: UploadFile = None,
    report_file: UploadFile = None,
    image_file: UploadFile = None
):
    has_eeg = eeg_file is not None and eeg_file.filename != ""
    has_report = report_file is not None and report_file.filename != ""
    has_image = image_file is not None and image_file.filename != ""
    
    # Calculate BMI
    height_m = height_cm / 100.0
    bmi = weight_kg / (height_m ** 2)
    bmi_category = "Normal Weight" if bmi < 25.0 else ("Overweight" if bmi < 30.0 else "Obese")

    # Assess Cardiovascular Risk
    if ldl_mgdl >= 130.0 or tgl_mgdl >= 200.0 or bmi_category == "Obese":
        cardio_risk = "High"
        cv_notes = "High cardiovascular risk. Obese BMI and/or elevated atherogenic lipids present."
    elif ldl_mgdl >= 100.0 or tgl_mgdl >= 150.0 or bmi_category == "Overweight":
        cardio_risk = "Moderate"
        cv_notes = "Moderate cardiovascular risk. Lifestyle changes recommended."
    else:
        cardio_risk = "Low"
        cv_notes = "Healthy lipid profile. Low cardiovascular risk."

    # Calculate BMR calories
    if gender.lower() == "male":
        bmr = 88.362 + (13.397 * weight_kg) + (4.799 * height_cm) - (5.677 * age)
    else:
        bmr = 447.593 + (9.247 * weight_kg) + (3.098 * height_cm) - (4.330 * age)
    daily_calories = bmr * 1.2

    temp_dir = Path("temp")
    temp_dir.mkdir(exist_ok=True)
    temp_files = []
    eeg_features, text_features, image_features = {}, {}, {}

    if has_eeg or has_report or has_image:
        if has_eeg and has_report and has_image: model_key = "Tri-Modal"
        elif has_eeg and has_report: model_key = "EEG+Text"
        elif has_eeg and has_image: model_key = "EEG+Image"
        elif has_report and has_image: model_key = "Text+Image"
        elif has_eeg: model_key = "EEG-Only"
        elif has_report: model_key = "Text-Only"
        else: model_key = "Image-Only"

        # Safe Image check
        if model_key in ["Image-Only", "EEG+Image", "Text+Image", "Tri-Modal"] and not TORCH_AVAILABLE:
            raise HTTPException(status_code=400, detail="Topomap Image prediction is disabled because PyTorch is missing.")

        try:
            if has_eeg:
                eeg_temp_path = temp_dir / eeg_file.filename
                temp_files.append(eeg_temp_path)
                with open(eeg_temp_path, "wb") as f: f.write(await eeg_file.read())
                eeg_features = process_patient_eeg(eeg_temp_path, SAMPLING_RATE)
            if has_report:
                report_temp_path = temp_dir / report_file.filename
                temp_files.append(report_temp_path)
                with open(report_temp_path, "wb") as f: f.write(await report_file.read())
                text_features = parse_clinical_report(report_temp_path)
            if has_image and TORCH_AVAILABLE:
                image_temp_path = temp_dir / image_file.filename
                temp_files.append(image_temp_path)
                with open(image_temp_path, "wb") as f: f.write(await image_file.read())
                vector = extract_image_features(image_temp_path, cnn_model, img_transform)
                image_features = {f"image_feat_{i}": float(v) for i, v in enumerate(vector)}

            if regressor_info is not None:
                feature_vector = []
                if "EEG" in model_key or model_key == "Tri-Modal":
                    for col in regressor_info["eeg_cols"]: feature_vector.append(eeg_features.get(col, 0.0))
                if "Text" in model_key or model_key == "Tri-Modal":
                    for col in regressor_info["text_cols"]: feature_vector.append(text_features.get(col, 0.0))
                if "Image" in model_key or model_key == "Tri-Modal":
                    for col in regressor_info["image_cols"]: feature_vector.append(image_features.get(col, 0.0))
                
                feature_vector.append(age)
                feature_vector.append(1 if gender.lower() == "male" else 0)
                
                input_vector = np.array(feature_vector).reshape(1, -1)
                pred_mmse = float(regressor_info["models"][model_key].predict(input_vector)[0])
                pred_cond = str(classifier[model_key].predict(input_vector)[0])
            else:
                pred_mmse, pred_cond = 24.5, "MCI"
        except Exception as e:
            for f in temp_files: 
                if f.exists(): os.remove(f)
            raise e
    else:
        pred_mmse, pred_cond = None, "Evaluation skipped"

    # Clean up files
    for f in temp_files:
        if f.exists(): os.remove(f)

    return {
        "patient_info": {"age": age, "gender": gender, "height_cm": height_cm, "weight_kg": weight_kg},
        "metabolic_health": {
            "bmi": round(bmi, 2), "bmi_category": bmi_category,
            "cardiovascular_risk": cardio_risk, "cardiovascular_risk_notes": cv_notes,
            "nutritional_guidelines": {
                "daily_calories_kcal": int(daily_calories),
                "protein_requirement_g": round(1.2 * weight_kg, 1),
                "fiber_requirement_g": 30 if gender.lower() == "male" else 25
            }
        },
        "diagnostics": {"predicted_mmse": pred_mmse, "cognitive_stage": pred_cond} if pred_mmse else None
    }

# 4. Uvicorn execution block
if __name__ == "__main__":
    import uvicorn
    # Start the server on http://127.0.0.1:8000
    uvicorn.run(app, host="127.0.0.1", port=8000)