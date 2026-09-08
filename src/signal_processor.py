import numpy as np
import pandas as pd
import pywt
from scipy.signal import butter, filtfilt
from pathlib import Path
from config import RAW_DIR, PROCESSED_DIR, SAMPLING_RATE, CHANNELS

def butter_bandpass_filter(data, lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, data)

def butter_notch_filter(data, notch_freq, fs):
    nyq = 0.5 * fs
    w0 = notch_freq / nyq
    b, a = butter(2, [w0 - 0.01, w0 + 0.01], btype='bandstop')
    return filtfilt(b, a, data)

def extract_wpd_features(channel_data, fs=256, level=5):
    wp = pywt.WaveletPacket(data=channel_data, wavelet='db4', mode='symmetric', maxlevel=level)
    nodes = wp.get_level(level, order='freq')
    
    delta_energy = np.mean(nodes[0].data ** 2)
    theta_energy = np.mean(nodes[1].data ** 2)
    alpha_energy = np.mean(nodes[2].data ** 2)
    spindle_energy = np.mean(nodes[3].data ** 2)
    beta_energy = sum(np.mean(nodes[i].data ** 2) for i in range(4, 8))
    
    return {
        "delta": delta_energy,
        "theta": theta_energy,
        "alpha": alpha_energy,
        "spindle": spindle_energy,
        "beta": beta_energy
    }

def process_patient_eeg(file_path, fs=256):
    df = pd.read_csv(file_path)
    features = {}
    
    for ch in CHANNELS:
        if ch not in df.columns:
            continue
        raw_sig = df[ch].values
        filtered_sig = butter_bandpass_filter(raw_sig, 0.3, 45.0, fs)
        clean_sig = butter_notch_filter(filtered_sig, 50.0, fs)
        wpd_feats = extract_wpd_features(clean_sig, fs)
        
        for band, val in wpd_feats.items():
            features[f"{ch}_{band}"] = val
            
    f3_tar = features.get("F3_theta", 0) / max(features.get("F3_alpha", 1e-5), 1e-5)
    f4_tar = features.get("F4_theta", 0) / max(features.get("F4_alpha", 1e-5), 1e-5)
    features["mean_frontal_tar"] = (f3_tar + f4_tar) / 2.0

    c3_spindle = features.get("C3_spindle", 0)
    c4_spindle = features.get("C4_spindle", 0)
    features["mean_central_spindle"] = (c3_spindle + c4_spindle) / 2.0
    
    return features

def main():
    print("Processing raw EEG signal cohort...")
    patient_metadata_file = Path(PROCESSED_DIR) / "patient_metadata.csv"
    if not patient_metadata_file.exists():
        print(f"Error: Run generator.py first.")
        return

    metadata_df = pd.read_csv(patient_metadata_file)
    eeg_features_list = []

    for index, row in metadata_df.iterrows():
        patient_id = row["patient_id"]
        file_path = Path(RAW_DIR) / row["signal_file"]
        print(f"Extracting features for {patient_id}...")
        feats = process_patient_eeg(file_path, SAMPLING_RATE)
        feats["patient_id"] = patient_id
        eeg_features_list.append(feats)

    features_df = pd.DataFrame(eeg_features_list)
    features_df.to_csv(Path(PROCESSED_DIR) / "eeg_features.csv", index=False)
    print("Signal features saved successfully.")

if __name__ == "__main__":
    main()