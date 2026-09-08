import os
import sys
import pickle
import numpy as np
import pandas as pd
from pathlib import Path

# Add src to sys.path
sys.path.append(str(Path(__file__).resolve().parent))
from config import PROCESSED_DIR, SAMPLING_RATE
from signal_processor import process_patient_eeg
from nlp_processor import parse_clinical_report

def load_models():
    models_path = Path(PROCESSED_DIR) / "three_models_tri_modal.pkl"
    if not models_path.exists():
        print(f"[ERROR] Models file not found at: {models_path}")
        print("Please train the models first using: python src/train_three_models.py")
        sys.exit(1)
    
    with open(models_path, 'rb') as f:
        model_payload = pickle.load(f)
    return model_payload

def get_input(prompt, default_val=None, val_type=str):
    while True:
        raw = input(f"{prompt} " + (f"[{default_val}]: " if default_val is not None else ": ")).strip()
        if not raw and default_val is not None:
            return default_val
        try:
            val = val_type(raw)
            return val
        except ValueError:
            print(f"Invalid input. Please enter a valid {val_type.__name__}.")

def administer_mmse():
    print("\n" + "=" * 60)
    print("      MANUAL MINI-MENTAL STATE EXAMINATION (MMSE) SCORES      ")
    print("=" * 60)
    print("Enter sub-scores for the 6 MMSE clinical sections:\n")

    score_time = get_input("1. Orientation to Time (0-5 points)", default_val=4, val_type=int)
    score_place = get_input("2. Orientation to Place (0-5 points)", default_val=4, val_type=int)
    score_reg = get_input("3. Registration (0-3 points)", default_val=3, val_type=int)
    score_att = get_input("4. Attention & Calculation (0-5 points)", default_val=3, val_type=int)
    score_rec = get_input("5. Recall (0-3 points)", default_val=2, val_type=int)
    score_lang = get_input("6. Language & Construction (0-9 points)", default_val=7, val_type=int)

    total_mmse = score_time + score_place + score_reg + score_att + score_rec + score_lang
    print("-" * 60)
    print(f"TOTAL MMSE SCORE: {total_mmse} / 30")
    
    if total_mmse >= 24:
        stage = "Normal Cognitive Function"
    elif total_mmse >= 20:
        stage = "Mild Cognitive Impairment (MCI)"
    elif total_mmse >= 10:
        stage = "Moderate Cognitive Impairment"
    else:
        stage = "Severe Cognitive Impairment / Dementia"
        
    print(f"CLINICAL MMSE IMPRESSION: {stage}")
    print("-" * 60)
    return total_mmse, stage

def main():
    print("=" * 80)
    print("        SLEEPCOGNITION-NET: MANUAL PATIENT RECORD ENTRY & AI DIAGNOSER      ")
    print("=" * 80)
    
    model_payload = load_models()
    
    # 1. Manually input Demographics
    print("\n--- Step 1: Patient Demographics & Health Profile ---")
    patient_id = get_input("Patient ID / Name", default_val="PAT_CUSTOM_01")
    age = get_input("Age (years)", default_val=68, val_type=int)
    gender = get_input("Gender (Male/Female)", default_val="Female").capitalize()
    height_cm = get_input("Height (cm)", default_val=165.0, val_type=float)
    weight_kg = get_input("Weight (kg)", default_val=70.0, val_type=float)
    hdl = get_input("HDL Cholesterol (mg/dL)", default_val=50, val_type=int)
    ldl = get_input("LDL Cholesterol (mg/dL)", default_val=130, val_type=int)
    tgl = get_input("Triglycerides (mg/dL)", default_val=160, val_type=int)

    # 2. Manually administer MMSE
    print("\n--- Step 2: Administer Clinical MMSE ---")
    total_mmse, mmse_stage = administer_mmse()

    # 3. Features for Model
    print("\n--- Step 3: Diagnostic Input Data Source ---")
    print("1. Use Average Patient Baseline Features (Simulated clinical vector)")
    print("2. Path to custom EEG CSV file")
    choice = get_input("Select Option (1 or 2)", default_val=1, val_type=int)

    # Load default average values from consolidated dataset
    df_ref = pd.read_csv(Path(PROCESSED_DIR) / "consolidated_features.csv")
    
    # Base feature vector on average or specific row
    eeg_cols = model_payload["eeg_cols"]
    text_cols = model_payload["text_cols"]
    image_cols = model_payload["image_cols"]
    demo_cols = model_payload["demo_cols"]
    
    if choice == 2:
        eeg_file_path = get_input("Enter full absolute path to EEG .csv file")
        if os.path.exists(eeg_file_path):
            extracted_eeg = process_patient_eeg(eeg_file_path, SAMPLING_RATE)
            sample_row = df_ref.mean(numeric_only=True)
            for k, v in extracted_eeg.items():
                if k in sample_row:
                    sample_row[k] = v
        else:
            print("[Warning] File not found. Falling back to baseline feature vector.")
            sample_row = df_ref.mean(numeric_only=True)
    else:
        # Scale baseline features depending on MMSE score
        if total_mmse >= 24:
            ref_idx = df_ref[df_ref['condition'] == 'Healthy'].index[0]
        elif total_mmse >= 20:
            ref_idx = df_ref[df_ref['condition'] == 'MCI'].index[0]
        else:
            ref_idx = df_ref[df_ref['condition'] == 'Dementia'].index[0]
        sample_row = df_ref.iloc[ref_idx]

    feature_vector = []
    for col in eeg_cols:
        feature_vector.append(float(sample_row[col]))
    for col in text_cols:
        feature_vector.append(float(sample_row[col]))
    for col in image_cols:
        feature_vector.append(float(sample_row[col]))
        
    # Gender numeric: Male=1, Female=0
    gender_numeric = 1 if gender == 'Male' else 0
    feature_vector.append(float(age))
    feature_vector.append(float(gender_numeric))
    
    input_vector = np.array(feature_vector).reshape(1, -1)
    
    # 4. Predict using the 3 algorithms
    models = model_payload["models"]
    rf_pred = models["Random Forest"].predict(input_vector)[0]
    svm_pred = models["SVM"].predict(input_vector)[0]
    gb_pred = models["Gradient Boosting"].predict(input_vector)[0]
    
    # 5. Output Diagnosis & Metabolic Health Summary
    height_m = height_cm / 100.0
    bmi = weight_kg / (height_m ** 2)
    
    print("\n" + "=" * 80)
    print("                      CUSTOM PATIENT DIAGNOSTIC REPORT                          ")
    print("=" * 80)
    print(f" Patient ID: {patient_id:<20} Age: {age:<10} Gender: {gender}")
    print(f" BMI: {bmi:.2f} kg/m² | Lipids: HDL={hdl}, LDL={ldl}, TGL={tgl}")
    print("-" * 80)
    print(f" Manually Entered MMSE Score:          {total_mmse} / 30 ({mmse_stage})")
    print("-" * 80)
    print(" AI MULTIMODAL PREDICTIONS:")
    print(f"  1. Random Forest Classifier:         {rf_pred.upper()}")
    print(f"  2. Support Vector Machine (SVM):     {svm_pred.upper()}")
    print(f"  3. Gradient Boosting Classifier:     {gb_pred.upper()}")
    print("-" * 80)
    
    predictions = [rf_pred, svm_pred, gb_pred]
    consensus = max(set(predictions), key=predictions.count)
    print(f" CONSENSUS DIAGNOSIS:                   {consensus.upper()}")
    print("=" * 80)

if __name__ == "__main__":
    main()
