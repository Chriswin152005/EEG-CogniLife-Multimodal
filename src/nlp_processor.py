import os
import re
import pandas as pd
from pathlib import Path
from config import REPORTS_DIR, PROCESSED_DIR

def parse_clinical_report(file_path):
    with open(file_path, 'r') as f:
        text = f.read()

    alpha_freq = 9.5
    alpha_match = re.search(r"(?:alpha|dominant rhythm|background)\s+(?:rhythm|activity)?\s*(?:is|at|to)\s*(?:symmetric at|slowed at)?\s*(\d+\.?\d*)\s*Hz", text, re.IGNORECASE)
    if alpha_match:
        alpha_freq = float(alpha_match.group(1))

    slowing_score = 0
    if any(k in text.lower() for k in ["severe diffuse", "severe slowing", "marked diffuse"]):
        slowing_score = 3
    elif any(k in text.lower() for k in ["moderate diffuse", "moderate slowing", "moderate to severe"]):
        slowing_score = 2
    elif any(k in text.lower() for k in ["mild diffuse slowing", "mild slowing", "occasional generalized theta"]):
        slowing_score = 1

    spindle_score = 2
    if any(k in text.lower() for k in ["virtually absent", "attenuated to absent", "severely attenuated"]):
        spindle_score = 0
    elif any(k in text.lower() for k in ["somewhat sparse", "reduced in amplitude", "reduced"]):
        spindle_score = 1

    architecture_disrupted = 0
    if any(k in text.lower() for k in ["disrupted", "dysfunction", "loss of sleep architecture"]):
        architecture_disrupted = 1

    return {
        "text_alpha_freq": alpha_freq,
        "text_slowing_severity": slowing_score,
        "text_spindle_abundance": spindle_score,
        "text_architecture_disrupted": architecture_disrupted,
    }

def main():
    print("Parsing clinical text reports...")
    metadata_df = pd.read_csv(Path(PROCESSED_DIR) / "patient_metadata.csv")
    text_features_list = []

    for index, row in metadata_df.iterrows():
        patient_id = row["patient_id"]
        file_path = Path(REPORTS_DIR) / row["report_file"]
        print(f"Parsing report for {patient_id}...")
        feats = parse_clinical_report(file_path)
        feats["patient_id"] = patient_id
        text_features_list.append(feats)

    text_features_df = pd.DataFrame(text_features_list)
    text_features_df.to_csv(Path(PROCESSED_DIR) / "text_features.csv", index=False)

    print("\nConsolidating metadata, signal features, text features, and topomap features...")
    eeg_features_df = pd.read_csv(Path(PROCESSED_DIR) / "eeg_features.csv")
    image_features_df = pd.read_csv(Path(PROCESSED_DIR) / "image_features.csv")
    
    consolidated_df = metadata_df.merge(eeg_features_df, on="patient_id")
    consolidated_df = consolidated_df.merge(text_features_df, on="patient_id")
    consolidated_df = consolidated_df.merge(image_features_df, on="patient_id")
    
    consolidated_df.to_csv(Path(PROCESSED_DIR) / "consolidated_features.csv", index=False)
    print("Successfully created consolidated Tri-Modal dataset.")

if __name__ == "__main__":
    main()