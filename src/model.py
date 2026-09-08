import os
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, r2_score
from config import PROCESSED_DIR

def load_and_prepare_data():
    df = pd.read_csv(Path(PROCESSED_DIR) / "consolidated_features.csv")
    df['gender_numeric'] = df['gender'].map({'Male': 1, 'Female': 0})
    
    eeg_cols = [col for col in df.columns if any(ch in col for ch in ["F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2"]) or "mean_" in col]
    text_cols = ["text_alpha_freq", "text_slowing_severity", "text_spindle_abundance", "text_architecture_disrupted"]
    image_cols = [col for col in df.columns if "image_feat_" in col]
    demo_cols = ["age", "gender_numeric"]
    
    return df, eeg_cols, text_cols, image_cols, demo_cols

def train_mmse_regressors(df, eeg_cols, text_cols, image_cols, demo_cols):
    print("--- MMSE REGRESSION BENCHMARK ---")
    y = df['mmse'].values
    
    datasets = {
        "EEG-Only": df[eeg_cols + demo_cols].values,
        "Text-Only": df[text_cols + demo_cols].values,
        "Image-Only": df[image_cols + demo_cols].values,
        "EEG+Text": df[eeg_cols + text_cols + demo_cols].values,
        "EEG+Image": df[eeg_cols + image_cols + demo_cols].values,
        "Text+Image": df[text_cols + image_cols + demo_cols].values,
        "Tri-Modal": df[eeg_cols + text_cols + image_cols + demo_cols].values
    }
    
    trained_models = {}
    for name, X in datasets.items():
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        trained_models[name] = model
        print(f"Model: {name:<12} | MAE: {mae:.2f} | R2: {r2:.3f}")
        
    model_save_path = Path(PROCESSED_DIR) / "best_mmse_regressor.pkl"
    with open(model_save_path, 'wb') as f:
        pickle.dump({
            "models": trained_models,
            "eeg_cols": eeg_cols,
            "text_cols": text_cols,
            "image_cols": image_cols,
            "demo_cols": demo_cols
        }, f)

def train_classifiers(df, eeg_cols, text_cols, image_cols, demo_cols):
    print("\n--- COGNITIVE STATE CLASSIFICATION (STAGING) ---")
    y = df['condition'].values
    
    datasets = {
        "EEG-Only": df[eeg_cols + demo_cols].values,
        "Text-Only": df[text_cols + demo_cols].values,
        "Image-Only": df[image_cols + demo_cols].values,
        "EEG+Text": df[eeg_cols + text_cols + demo_cols].values,
        "EEG+Image": df[eeg_cols + image_cols + demo_cols].values,
        "Text+Image": df[text_cols + image_cols + demo_cols].values,
        "Tri-Modal": df[eeg_cols + text_cols + image_cols + demo_cols].values
    }
    
    trained_clfs = {}
    for name, X in datasets.items():
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        clf = RandomForestClassifier(n_estimators=100, random_state=42)
        clf.fit(X_train, y_train)
        trained_clfs[name] = clf
        
        y_pred = clf.predict(X_test)
        acc = np.mean(y_pred == y_test)
        print(f"Classifier: {name:<12} | Test Accuracy: {acc * 100:.1f}%")
        
    clf_save_path = Path(PROCESSED_DIR) / "cognitive_staging_classifier.pkl"
    with open(clf_save_path, 'wb') as f:
        pickle.dump(trained_clfs, f)

def main():
    try:
        df, eeg_cols, text_cols, image_cols, demo_cols = load_and_prepare_data()
        train_mmse_regressors(df, eeg_cols, text_cols, image_cols, demo_cols)
        train_classifiers(df, eeg_cols, text_cols, image_cols, demo_cols)
    except FileNotFoundError as e:
        print(e)

if __name__ == "__main__":
    main()