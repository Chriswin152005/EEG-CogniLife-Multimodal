import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.tri as tri
from pathlib import Path
from scipy.signal import butter, filtfilt
from config import RAW_DIR, REPORTS_DIR, PROCESSED_DIR, DATA_DIR, SAMPLING_RATE, CHANNELS

# Seed for reproducibility
np.random.seed(42)
random.seed(42)

# Sub-folder for topomap images
IMAGES_DIR = DATA_DIR / "images"

def generate_eeg_signal(duration, fs, condition):
    """Generate synthetic 8-channel EEG signals for a given sleep epoch."""
    t = np.linspace(0, duration, int(duration * fs))
    num_samples = len(t)
    channels_data = {}

    f_delta = 2.0   # Hz
    f_theta = 5.5   # Hz
    f_alpha = 9.5   # Hz
    f_beta = 18.0   # Hz
    f_spindle = 13.0 # Hz

    for ch in CHANNELS:
        noise = np.random.normal(0, 0.5, num_samples)
        
        if condition == "Healthy":
            delta_amp = 1.2 if "C" in ch or "P" in ch else 0.8
            theta_amp = 0.4
            alpha_amp = 2.0 if "O" in ch else 1.0
            beta_amp = 0.8
            spindle_factor = 1.0
        elif condition == "MCI":
            delta_amp = 1.5
            theta_amp = 1.4  # Elevated theta slowing
            alpha_amp = 1.0 if "O" in ch else 0.5
            beta_amp = 0.6
            spindle_factor = 0.4
        else:  # Dementia
            delta_amp = 2.8  # Strong delta slowing
            theta_amp = 2.5  # Strong theta slowing
            alpha_amp = 0.4 if "O" in ch else 0.2
            beta_amp = 0.4
            spindle_factor = 0.0

        signal = (
            delta_amp * np.sin(2 * np.pi * f_delta * t) +
            theta_amp * np.sin(2 * np.pi * f_theta * t) +
            alpha_amp * np.sin(2 * np.pi * f_alpha * t) +
            beta_amp * np.sin(2 * np.pi * f_beta * t) +
            noise
        )

        if ("C" in ch) and spindle_factor > 0:
            spindle_mask = (t >= 4.0) & (t <= 5.5)
            envelope = np.exp(-((t[spindle_mask] - 4.75) ** 2) / (2 * (0.35 ** 2)))
            spindle_wave = 3.5 * spindle_factor * np.sin(2 * np.pi * f_spindle * t[spindle_mask]) * envelope
            signal[spindle_mask] += spindle_wave

        channels_data[ch] = signal

    return pd.DataFrame(channels_data)

def save_eeg_topomap(eeg_df, patient_id, condition):
    """
    Calculate Theta-band power from signals, interpolate over 2D coordinates,
    and save a clean Topomap PNG image.
    """
    coords = {
        "F3": (-0.3, 0.55),  "F4": (0.3, 0.55),
        "C3": (-0.45, 0.0),  "C4": (0.45, 0.0),
        "P3": (-0.3, -0.55), "P4": (0.3, -0.55),
        "O1": (-0.2, -0.85), "O2": (0.2, -0.85)
    }
    
    x = [coords[ch][0] for ch in CHANNELS]
    y = [coords[ch][1] for ch in CHANNELS]
    
    nyq = 0.5 * SAMPLING_RATE
    b, a = butter(4, [4.0 / nyq, 8.0 / nyq], btype='band')
    
    theta_powers = []
    for ch in CHANNELS:
        ch_sig = eeg_df[ch].values
        theta_sig = filtfilt(b, a, ch_sig)
        power = np.mean(theta_sig ** 2)
        theta_powers.append(power)
        
    max_power = max(theta_powers) if max(theta_powers) > 0 else 1.0
    theta_powers = [p / max_power for p in theta_powers]

    boundary_angles = np.linspace(0, 2*np.pi, 12, endpoint=False)
    bx = np.cos(boundary_angles)
    by = np.sin(boundary_angles)
    boundary_powers = [0.1] * len(boundary_angles)
    
    all_x = np.concatenate([x, bx])
    all_y = np.concatenate([y, by])
    all_powers = np.concatenate([theta_powers, boundary_powers])

    fig, ax = plt.subplots(figsize=(2.5, 2.5), dpi=100)
    ax.set_aspect('equal')
    
    triang = tri.Triangulation(all_x, all_y)
    cntr = ax.tricontourf(triang, all_powers, levels=20, cmap="jet")
    
    circle = plt.Circle((0, 0), 1.0, color='black', fill=False, linewidth=2)
    ax.add_patch(circle)
    
    ax.plot([-0.1, 0, 0.1], [1.0, 1.15, 1.0], color='black', linewidth=2)
    ax.plot([-1.0, -1.05, -1.0], [0.15, 0, -0.15], color='black', linewidth=1.5)
    ax.plot([1.0, 1.05, 1.0], [0.15, 0, -0.15], color='black', linewidth=1.5)

    ax.axis('off')
    plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
    
    output_path = IMAGES_DIR / f"{patient_id}_topomap.png"
    plt.savefig(output_path, pad_inches=0, bbox_inches='tight')
    plt.close()

def generate_doctor_report(patient_id, age, gender, mmse, moca, condition):
    """Generate matching medical EEG report texts."""
    healthy_templates = [
        "Patient presents with mild complaints of fatigue. Overnight sleep EEG shows a well-organized background rhythm. "
        "Posterior dominant alpha rhythm is symmetric at {alpha_freq} Hz. Stage N2 sleep was marked by abundant, symmetric sleep spindles "
        "at 13 Hz over central derivations (C3/C4). No focal slowing, epileptiform activity, or spikes observed. "
        "IMPRESSION: Normal sleep EEG for age."
    ]

    mci_templates = [
        "Referral due to subjective cognitive impairment. The awake portion of the EEG background shows mild diffuse slowing. "
        "The occipital alpha activity is slightly slowed at {alpha_freq} Hz. During sleep transitions, generalized theta activity "
        "is occasionally prominent. Sleep spindles are present in central channels (C3/C4) but appear somewhat sparse and reduced in amplitude. "
        "IMPRESSION: Mild generalized background slowing, compatible with early cognitive changes."
    ]

    dementia_templates = [
        "Patient presents with moderate-to-severe cognitive decline. "
        "The background EEG reveals moderate-to-severe diffuse slowing. The alpha rhythm is poorly formed and replaced by "
        "high-amplitude generalized theta and delta activity at {theta_freq} Hz. Sleep spindles are severely attenuated to absent. "
        "IMPRESSION: Abnormal sleep EEG showing marked diffuse background slowing, consistent with a moderate dementia process."
    ]

    if condition == "Healthy":
        text = random.choice(healthy_templates).format(alpha_freq=round(random.uniform(9.0, 10.5), 1))
    elif condition == "MCI":
        text = random.choice(mci_templates).format(alpha_freq=round(random.uniform(8.0, 8.9), 1))
    else:
        text = random.choice(dementia_templates).format(theta_freq=round(random.uniform(4.5, 6.0), 1))

    report = f"""==================================================
METROPOLITAN HOSPITAL NEUROLOGY CLINIC
ELECTROENCEPHALOGRAM (EEG) REPORT
==================================================
PATIENT ID: {patient_id}
AGE: {age}
GENDER: {gender}
COGNITIVE SCORE: MMSE={mmse}, MoCA={moca}
CLINICAL STATE: {condition}
--------------------------------------------------
FINDINGS:
{text}
==================================================
"""
    return report

def main():
    print("Starting synthetic cohort generator (Tri-Modal + Topomaps + Growth/Lab)...")
    num_patients = 20
    epoch_duration = 10
    
    Path(RAW_DIR).mkdir(parents=True, exist_ok=True)
    Path(REPORTS_DIR).mkdir(parents=True, exist_ok=True)
    Path(PROCESSED_DIR).mkdir(parents=True, exist_ok=True)
    Path(IMAGES_DIR).mkdir(parents=True, exist_ok=True)

    patient_records = []

    for i in range(1, num_patients + 1):
        patient_id = f"PAT_10{i:02d}"
        
        rand_val = random.random()
        if rand_val < 0.35:
            condition = "Healthy"
            age = random.randint(50, 68)
            mmse = random.randint(27, 30)
            moca = random.randint(26, 30)
            height = round(random.uniform(160, 185), 1)
            weight = round(random.uniform(55, 80), 1)
            hdl = random.randint(45, 70)
            ldl = random.randint(70, 120)
            tgl = random.randint(80, 140)
        elif rand_val < 0.70:
            condition = "MCI"
            age = random.randint(62, 78)
            mmse = random.randint(20, 26)
            moca = random.randint(18, 25)
            height = round(random.uniform(155, 180), 1)
            weight = round(random.uniform(70, 95), 1)
            hdl = random.randint(35, 55)
            ldl = random.randint(110, 160)
            tgl = random.randint(130, 220)
        else:
            condition = "Dementia"
            age = random.randint(70, 85)
            mmse = random.randint(10, 19)
            moca = random.randint(8, 17)
            height = round(random.uniform(150, 178), 1)
            weight = round(random.uniform(75, 105), 1)
            hdl = random.randint(30, 48)
            ldl = random.randint(130, 210)
            tgl = random.randint(160, 280)
            
        gender = random.choice(["Male", "Female"])

        eeg_df = generate_eeg_signal(epoch_duration, SAMPLING_RATE, condition)
        signal_file = Path(RAW_DIR) / f"{patient_id}_eeg.csv"
        eeg_df.to_csv(signal_file, index=False)

        save_eeg_topomap(eeg_df, patient_id, condition)

        report_text = generate_doctor_report(patient_id, age, gender, mmse, moca, condition)
        report_file = Path(REPORTS_DIR) / f"{patient_id}_report.txt"
        with open(report_file, "w") as f:
            f.write(report_text)

        patient_records.append({
            "patient_id": patient_id,
            "age": age,
            "gender": gender,
            "height_cm": height,
            "weight_kg": weight,
            "hdl": hdl,
            "ldl": ldl,
            "tgl": tgl,
            "mmse": mmse,
            "moca": moca,
            "condition": condition,
            "signal_file": str(signal_file.name),
            "report_file": str(report_file.name),
            "image_file": f"{patient_id}_topomap.png"
        })
        
        print(f"Generated {patient_id} | Condition: {condition:<8} | MMSE: {mmse}")

    metadata_df = pd.DataFrame(patient_records)
    metadata_df.to_csv(Path(PROCESSED_DIR) / "patient_metadata.csv", index=False)
    print("\nGeneration completed successfully!")

if __name__ == "__main__":
    main()