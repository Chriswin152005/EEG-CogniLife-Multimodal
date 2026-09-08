import pickle
import pandas as pd
from pathlib import Path
from config import RAW_DIR, REPORTS_DIR, PROCESSED_DIR, SAMPLING_RATE
from signal_processor import process_patient_eeg
from nlp_processor import parse_clinical_report

def main():
    print("==================================================")
    print("        SLEEPCOGNITION-NET TESTING RUN           ")
    print("==================================================")

    patient_id = "PAT_1001"
    eeg_file = Path(RAW_DIR) / f"{patient_id}_eeg.csv"
    report_file = Path(REPORTS_DIR) / f"{patient_id}_report.txt"

    if not eeg_file.exists() or not report_file.exists():
        print("Error: Synthetic data files not found. Run generator.py first.")
        return

    age = 62
    gender = "Male"
    height_cm = 172.5
    weight_kg = 82.0
    hdl = 42.0
    ldl = 135.0
    tgl = 195.0

    print(f"\n--- [1] INPUT: Patient Demographics & Investigations ({patient_id}) ---")
    print(f" * Age: {age} | Gender: {gender}")
    print(f" * Physical Growth: Height = {height_cm} cm | Weight = {weight_kg} kg")
    print(f" * Lipid Investigations: HDL = {hdl} mg/dL | LDL = {ldl} mg/dL | TGL = {tgl} mg/dL")
    
    print("\n--- [2] INPUT: Raw EEG Features Extraction ---")
    eeg_features = process_patient_eeg(eeg_file, SAMPLING_RATE)
    print(f" * Frontal Theta-to-Alpha Ratio (TAR): {eeg_features['mean_frontal_tar']:.4f}")
    print(f" * Central Sleep Spindle Energy:       {eeg_features['mean_central_spindle']:.4f}")

    print("\n--- [3] INPUT: Doctor Report Text Parsing ---")
    text_features = parse_clinical_report(report_file)
    print(f" * Extracted Alpha Frequency: {text_features['text_alpha_freq']} Hz")
    print(f" * Slowing Severity Score:     {text_features['text_slowing_severity']}")

    print("\n--- [4] ML INFERENCE: Model Staging Predictions ---")
    regressor_path = Path(PROCESSED_DIR) / "best_mmse_regressor.pkl"
    classifier_path = Path(PROCESSED_DIR) / "cognitive_staging_classifier.pkl"

    if not regressor_path.exists():
        print("Run model.py to train regressors.")
        return

    with open(regressor_path, 'rb') as f: reg_info = pickle.load(f)
    with open(classifier_path, 'rb') as f: classifier = pickle.load(f)

    # Reconstruct Tri-Modal feature vector
    feature_vector = []
    for col in reg_info["eeg_cols"]: feature_vector.append(eeg_features.get(col, 0.0))
    for col in reg_info["text_cols"]: feature_vector.append(text_features.get(col, 0.0))
    for col in reg_info["image_cols"]: feature_vector.append(0.0) # Mock topomap
    feature_vector.append(age)
    feature_vector.append(1)

    predicted_mmse = reg_info["models"]["Tri-Modal"].predict([feature_vector])[0]
    predicted_stage = classifier["Tri-Modal"].predict([feature_vector])[0]

    print(f" ===> PREDICTED MMSE: {predicted_mmse:.2f} / 30.0")
    print(f" ===> PREDICTED STAGE: {predicted_stage.upper()}")

    print("\n--- [5] METABOLIC ASSESSMENT & DIETARY ENGINE ---")
    height_m = height_cm / 100.0
    bmi = weight_kg / (height_m ** 2)
    daily_calories = (88.362 + (13.397 * weight_kg) + (4.799 * height_cm) - (5.677 * age)) * 1.2

    print(f" * BMI: {bmi:.2f} (Overweight)")
    print(f" * Calorie Target: {int(daily_calories)} kcal/day")
    print(f" * Diet Plan: Mediterranean Cardiovascular Diet")
    print("==================================================")

if __name__ == "__main__":
    main()