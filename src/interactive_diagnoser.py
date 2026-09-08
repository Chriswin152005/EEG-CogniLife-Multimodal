import os
import sys
import pickle
import pandas as pd
import numpy as np
from pathlib import Path

# Add src to sys.path
sys.path.append(str(Path(__file__).resolve().parent))
from config import PROCESSED_DIR

def print_banner():
    print("=" * 80)
    print("      SLEEPCOGNITION-NET: CLINICAL INTERACTIVE DIAGNOSER (MMSE & ML)      ")
    print("=" * 80)

def load_data_and_models():
    csv_path = Path(PROCESSED_DIR) / "consolidated_features.csv"
    models_path = Path(PROCESSED_DIR) / "three_models_tri_modal.pkl"

    if not csv_path.exists():
        print(f"[ERROR] Consolidated features file not found at: {csv_path}")
        print("Please run preprocessing/generation first.")
        sys.exit(1)
        
    if not models_path.exists():
        print(f"[ERROR] Trained classifiers file not found at: {models_path}")
        print("Please run 'python src/train_three_models.py' first to train and save the models.")
        sys.exit(1)

    df = pd.read_csv(csv_path)
    
    with open(models_path, 'rb') as f:
        model_payload = pickle.load(f)
        
    return df, model_payload

def get_integer_input(prompt, min_val, max_val):
    while True:
        try:
            val = int(input(prompt).strip())
            if min_val <= val <= max_val:
                return val
            else:
                print(f"[Invalid] Please enter a number between {min_val} and {max_val}.")
        except ValueError:
            print("[Invalid] Please enter a valid integer.")

def administer_mmse():
    print("\n" + "-" * 50)
    print("        MANUAL MINI-MENTAL STATE EXAMINATION (MMSE)        ")
    print("-" * 50)
    print("Administer the following tasks to the patient and enter their scores.\n")

    # 1. Orientation to Time
    print("--- [1] ORIENTATION TO TIME ---")
    print("Ask the patient: 'What is today's Year, Season, Month, Date, and Day of the week?'")
    score_time = get_integer_input("  Score (0-5 points): ", 0, 5)

    # 2. Orientation to Place
    print("\n--- [2] ORIENTATION TO PLACE ---")
    print("Ask the patient: 'Where are we now? (State, County, Town/City, Building, Floor)'")
    score_place = get_integer_input("  Score (0-5 points): ", 0, 5)

    # 3. Registration
    print("\n--- [3] REGISTRATION ---")
    print("Name three objects clearly (e.g., Apple, Table, Penny) taking 1 second to say each.")
    print("Ask the patient to repeat them. (Repeat trials up to 6 times, but score only the first trial).")
    score_reg = get_integer_input("  Score (0-3 points): ", 0, 3)

    # 4. Attention and Calculation
    print("\n--- [4] ATTENTION & CALCULATION ---")
    print("Ask the patient to subtract 7 from 100, then subtract 7 from the result, and repeat 5 times.")
    print("Alternatively, ask them to spell the word 'WORLD' backwards (D-L-R-O-W).")
    score_att = get_integer_input("  Score (0-5 points): ", 0, 5)

    # 5. Recall
    print("\n--- [5] RECALL ---")
    print("Ask the patient to recall the three objects named in the Registration step earlier.")
    score_rec = get_integer_input("  Score (0-3 points): ", 0, 3)

    # 6. Language & Copying
    print("\n--- [6] LANGUAGE & COPYING ---")
    print("Perform the following sub-tests:")
    print("  a. Naming: Show a wrist-watch and a pencil and ask to name them (2 pts)")
    print("  b. Repetition: Repeat: 'No ifs, ands, or buts' (1 pt)")
    print("  c. 3-Stage Command: 'Take paper in right hand, fold in half, put on floor' (3 pts)")
    print("  d. Reading: Ask them to read and obey the card: 'CLOSE YOUR EYES' (1 pt)")
    print("  e. Writing: Write a spontaneous, grammatical sentence (1 pt)")
    print("  f. Copying: Copy design of two intersecting pentagons (1 pt)")
    score_lang = get_integer_input("  Total Language Score (0-9 points): ", 0, 9)

    total_mmse = score_time + score_place + score_reg + score_att + score_rec + score_lang
    
    print("-" * 50)
    print(f"===> TOTAL CLINICAL MMSE SCORE: {total_mmse} / 30")
    
    # Interpret MMSE
    if total_mmse >= 24:
        interpret = "Normal Cognitive Function"
    elif total_mmse >= 20:
        interpret = "Mild Cognitive Impairment (MCI)"
    elif total_mmse >= 10:
        interpret = "Moderate Cognitive Impairment"
    else:
        interpret = "Severe Cognitive Impairment / Dementia"
        
    print(f"===> CLINICAL INTERPRETATION: {interpret}")
    print("-" * 50)
    
    return total_mmse, interpret

def main():
    print_banner()
    df, model_payload = load_data_and_models()

    print(f"Successfully loaded {len(df)} patient records and the 3 saved classifiers.")
    
    # Patient selection
    print("\nAvailable patients in database:")
    for idx, row in df.iterrows():
        print(f"  [{idx + 1}] Patient ID: {row['patient_id']} | Age: {row['age']} | Gender: {row['gender']} | Actual Staging: {row['condition']}")

    p_idx = get_integer_input("\nSelect a patient index to load features (1-20): ", 1, len(df)) - 1
    selected_patient = df.iloc[p_idx]
    patient_id = selected_patient['patient_id']
    
    print("\n" + "=" * 80)
    print(f" LOADING FEATURE VECTOR FOR PATIENT: {patient_id} ".center(80, "="))
    print("=" * 80)
    print(f"  * Age: {selected_patient['age']} | Gender: {selected_patient['gender']}")
    print(f"  * Lipids: HDL = {selected_patient['hdl']} | LDL = {selected_patient['ldl']} | TGL = {selected_patient['tgl']}")
    print(f"  * EEG mean frontal TAR: {selected_patient['mean_frontal_tar']:.4f}")
    print(f"  * Clinical report alpha freq: {selected_patient['text_alpha_freq']} Hz")
    
    # Administer the MMSE Test manually
    actual_mmse, mmse_class = administer_mmse()
    
    # Build input feature vector for models
    # Note: Our trained models expect: eeg_cols + text_cols + image_cols + demo_cols
    eeg_cols = model_payload["eeg_cols"]
    text_cols = model_payload["text_cols"]
    image_cols = model_payload["image_cols"]
    demo_cols = model_payload["demo_cols"]
    
    feature_vector = []
    for col in eeg_cols:
        feature_vector.append(selected_patient[col])
    for col in text_cols:
        feature_vector.append(selected_patient[col])
    for col in image_cols:
        feature_vector.append(selected_patient[col])
        
    # Demo columns: age, gender_numeric
    gender_numeric = 1 if selected_patient['gender'] == 'Male' else 0
    feature_vector.append(selected_patient['age'])
    feature_vector.append(gender_numeric)
    
    input_vector = np.array(feature_vector).reshape(1, -1)
    
    # Predict using the three models
    models = model_payload["models"]
    
    rf_pred = models["Random Forest"].predict(input_vector)[0]
    svm_pred = models["SVM"].predict(input_vector)[0]
    gb_pred = models["Gradient Boosting"].predict(input_vector)[0]
    
    # Display Diagnosis Comparison
    print("\n" + "=" * 80)
    print("                         DIAGNOSTIC REPORT COMPARISON                           ")
    print("=" * 80)
    print(f" Patient ID: {patient_id:<15} Age: {selected_patient['age']:<10} Gender: {selected_patient['gender']}")
    print("-" * 80)
    print(f" Actual Database Record Diagnosis:      {selected_patient['condition'].upper()}")
    print(f" Manually Administered MMSE Assessment: {actual_mmse}/30 ({mmse_class})")
    print("-" * 80)
    print(" AI MODEL DIAGNOSES (TRI-MODAL FEATURES):")
    print(f"  1. Random Forest Classifier:          {rf_pred.upper()}")
    print(f"  2. Support Vector Machine (SVM):      {svm_pred.upper()}")
    print(f"  3. Gradient Boosting Classifier:      {gb_pred.upper()}")
    print("-" * 80)
    
    # Simple recommendation engine based on MMSE score and consensus ML prediction
    predictions = [rf_pred, svm_pred, gb_pred]
    consensus_pred = max(set(predictions), key=predictions.count)
    
    print(f" Consensus ML Diagnosis:                {consensus_pred.upper()}")
    print("-" * 80)
    print(" CLINICAL RECOMMENDATIONS:")
    if consensus_pred == "Healthy" and actual_mmse >= 24:
        print("  * Patient is within normal cognitive parameters.")
        print("  * Recommendation: Standard routine health check-up in 12 months.")
    elif consensus_pred == "MCI" or (20 <= actual_mmse <= 23):
        print("  * Signs of Mild Cognitive Impairment (MCI) detected.")
        print("  * Recommendation: Refer to neurology for comprehensive neuropsychological assessment.")
        print("  * Recommendation: Start metabolic support (Mediterranean diet, aerobic exercise, mental training).")
    else:
        print("  * Marked cognitive deterioration compatible with Dementia.")
        print("  * Recommendation: Urgent neurology referral and MRI/PET imaging.")
        print("  * Recommendation: Discuss cognitive therapies and safety planning with family caretakers.")
    print("=" * 80)

if __name__ == "__main__":
    main()
