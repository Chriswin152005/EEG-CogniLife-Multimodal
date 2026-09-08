import os
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from config import PROCESSED_DIR

def load_and_prepare_data():
    csv_path = Path(PROCESSED_DIR) / "consolidated_features.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"\n[ERROR] Consolidated features file not found at: {csv_path}\n"
            f"Please run the full preprocessing pipeline first to generate the dataset:\n"
            f"  1. python src/config.py\n"
            f"  2. python src/generator.py\n"
            f"  3. python src/signal_processor.py\n"
            f"  4. python src/image_processor.py\n"
            f"  5. python src/nlp_processor.py\n"
        )
    
    df = pd.read_csv(csv_path)
    # Ensure gender is numeric for models
    df['gender_numeric'] = df['gender'].map({'Male': 1, 'Female': 0})
    
    # Identify feature columns
    eeg_cols = [col for col in df.columns if any(ch in col for ch in ["F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2"]) or "mean_" in col]
    text_cols = ["text_alpha_freq", "text_slowing_severity", "text_spindle_abundance", "text_architecture_disrupted"]
    image_cols = [col for col in df.columns if "image_feat_" in col]
    demo_cols = ["age", "gender_numeric"]
    
    return df, eeg_cols, text_cols, image_cols, demo_cols

def print_section_header(title):
    print("\n" + "=" * 80)
    print(f" {title.upper()} ".center(80, "="))
    print("=" * 80)

def evaluate_model(model_name, clf, X_train, X_test, y_train, y_test, df_test=None):
    # Fit the classifier
    clf.fit(X_train, y_train)
    
    # Predict
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    print(f"\n>>> Model: {model_name}")
    print(f"Test Accuracy: {acc * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    # Print sample diagnoses (predictions vs actual)
    if df_test is not None:
        print("\nSample Patient Diagnoses (First 5 patients in Test Set):")
        # Get patient IDs for the test set
        patient_ids = df_test['patient_id'].values
        for i in range(min(5, len(y_test))):
            print(f"  * Patient {patient_ids[i]}: Predicted Diagnosis = {y_pred[i]:<10} | Actual Diagnosis = {y_test[i]}")
    print("-" * 80)
    
    return clf, acc

def main():
    try:
        df, eeg_cols, text_cols, image_cols, demo_cols = load_and_prepare_data()
    except FileNotFoundError as e:
        print(e)
        return

    # Split the original dataframe so we can map predictions back to patient IDs
    df_train, df_test = train_test_split(df, test_size=0.2, random_state=42)
    
    # Target variable (condition: Healthy, MCI, Dementia)
    y_train = df_train['condition'].values
    y_test = df_test['condition'].values
    
    # =========================================================================
    # INTERPRETATION A: Three Modality-Specific Models (using Random Forest)
    # =========================================================================
    print_section_header("Approach A: Three Modality-Specific Models (Random Forest)")
    print("Training Random Forest classifiers on different modality combinations:\n"
          "  1. EEG-Only Model\n"
          "  2. Text-Only Model\n"
          "  3. Image-Only Model\n"
          "  (Plus Tri-Modal for reference)")
    
    modalities = {
        "EEG-Only Model": (df_train[eeg_cols + demo_cols].values, df_test[eeg_cols + demo_cols].values),
        "Text-Only Model": (df_train[text_cols + demo_cols].values, df_test[text_cols + demo_cols].values),
        "Image-Only Model": (df_train[image_cols + demo_cols].values, df_test[image_cols + demo_cols].values),
        "Tri-Modal Model (EEG+Text+Image)": (df_train[eeg_cols + text_cols + image_cols + demo_cols].values, df_test[eeg_cols + text_cols + image_cols + demo_cols].values)
    }
    
    modality_results = {}
    for name, (X_tr, X_te) in modalities.items():
        clf = RandomForestClassifier(n_estimators=100, random_state=42)
        trained_clf, acc = evaluate_model(name, clf, X_tr, X_te, y_train, y_test, df_test)
        modality_results[name] = acc

    # =========================================================================
    # INTERPRETATION B: Three ML Algorithms on the Tri-Modal Dataset
    # =========================================================================
    print_section_header("Approach B: Three Classification Algorithms on Tri-Modal Data")
    print("Training three different machine learning models on all combined features:\n"
          "  1. Random Forest Classifier\n"
          "  2. Support Vector Classifier (SVC)\n"
          "  3. Gradient Boosting Classifier")
    
    # Prepare Tri-Modal features
    X_tr_tri = df_train[eeg_cols + text_cols + image_cols + demo_cols].values
    X_te_tri = df_test[eeg_cols + text_cols + image_cols + demo_cols].values
    
    algorithms = {
        "Model 1: Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Model 2: Support Vector Machine (SVM)": SVC(kernel='linear', C=1.0, random_state=42),
        "Model 3: Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42)
    }
    
    algo_results = {}
    trained_algos = {}
    for name, clf in algorithms.items():
        trained_clf, acc = evaluate_model(name, clf, X_tr_tri, X_te_tri, y_train, y_test, df_test)
        algo_results[name] = acc
        trained_algos[name] = trained_clf

    # Save the three trained tri-modal algorithms and column info
    save_path = Path(PROCESSED_DIR) / "three_models_tri_modal.pkl"
    with open(save_path, 'wb') as f:
        pickle.dump({
            "models": {
                "Random Forest": trained_algos["Model 1: Random Forest"],
                "SVM": trained_algos["Model 2: Support Vector Machine (SVM)"],
                "Gradient Boosting": trained_algos["Model 3: Gradient Boosting"]
            },
            "eeg_cols": eeg_cols,
            "text_cols": text_cols,
            "image_cols": image_cols,
            "demo_cols": demo_cols
        }, f)
    print(f"\n[INFO] Successfully saved the three trained tri-modal classifiers to: {save_path}")

    # =========================================================================
    # SUMMARY OF RESULTS
    # =========================================================================
    print_section_header("Summary of Results")
    
    print("\n--- Modality-Specific Performance (Random Forest) ---")
    for name, acc in modality_results.items():
        print(f"  * {name:<35} | Test Accuracy: {acc * 100:.2f}%")
        
    print("\n--- Algorithm Comparison on Tri-Modal Data ---")
    for name, acc in algo_results.items():
        print(f"  * {name:<35} | Test Accuracy: {acc * 100:.2f}%")

if __name__ == "__main__":
    main()
