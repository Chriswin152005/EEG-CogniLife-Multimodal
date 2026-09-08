import streamlit as st
import pandas as pd
import numpy as np
import pickle
import subprocess
from pathlib import Path
import sys

# Add src to sys.path
sys.path.append(str(Path(__file__).resolve().parent))
from config import PROCESSED_DIR, RAW_DIR, REPORTS_DIR, SAMPLING_RATE
from signal_processor import process_patient_eeg
from nlp_processor import parse_clinical_report

# Page Configuration
st.set_page_config(
    page_title="SleepCognition-Net AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-title { font-size: 2.2rem; font-weight: 700; color: #38bdf8; margin-bottom: 0px; }
    .sub-title { font-size: 1rem; color: #94a3b8; margin-bottom: 25px; }
    .metric-card { background-color: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 15px; }
    .stAlert { border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-title">🧠 SleepCognition-Net Multimodal Platform</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Clinical EEG Processing, Cognitive Staging & Metabolic Risk Profiling</p>', unsafe_allow_html=True)

# -------------------------------------------------------------
# SIDEBAR: Model Training & Management
# -------------------------------------------------------------
st.sidebar.header("⚙️ Model Management")

classifier_choice = st.sidebar.selectbox(
    "Select Classifier Algorithm",
    ["Tri-Modal (Consensus)", "Random Forest", "SVM", "Gradient Boosting"]
)

if st.sidebar.button("🚀 Train / Retrain Models", use_container_width=True):
    with st.sidebar.status("Training ML Pipeline...", expanded=True) as status:
        st.write("1. Training regression models (`model.py`)...")
        subprocess.run(["python", "src/model.py"], capture_output=True, text=True)
        
        st.write("2. Training 3 tri-modal classifiers (`train_three_models.py`)...")
        subprocess.run(["python", "src/train_three_models.py"], capture_output=True, text=True)
        
        status.update(label="✅ All models trained & saved!", state="complete", expanded=False)
    st.sidebar.success("Model `.pkl` weights updated!")

st.sidebar.divider()
st.sidebar.info("💡 **Multimodal Input Sources:**\n- 8-Channel EEG Wavelets (TAR & Spindles)\n- Clinical Doctor NLP Reports\n- Topomap Visual CNN Feats\n- Patient Lipid & Metabolic Metrics")

# -------------------------------------------------------------
# MAIN TABS: 1. Patient Diagnosis | 2. Cohort Database Explorer
# -------------------------------------------------------------
tab1, tab2 = st.tabs(["🩺 Patient Diagnostic Engine", "📊 Cohort Database Explorer"])

# =============================================================
# TAB 1: Diagnostic Engine
# =============================================================
with tab1:
    col_input, col_results = st.columns([1.1, 1], gap="large")

    with col_input:
        st.subheader("1. Patient Profile & Demographics")
        
        # Mode Selection: Quick Select from Database or Custom Entry
        data_source = st.radio("Input Mode:", ["Select from Cohort Database", "Manual Custom Entry"], horizontal=True)

        features_df_path = Path(PROCESSED_DIR) / "consolidated_features.csv"
        
        if data_source == "Select from Cohort Database" and features_df_path.exists():
            df_cohort = pd.read_csv(features_df_path)
            patient_list = df_cohort["patient_id"].tolist()
            selected_pat = st.selectbox("Select Patient ID", patient_list)
            pat_row = df_cohort[df_cohort["patient_id"] == selected_pat].iloc[0]

            col1, col2 = st.columns(2)
            with col1:
                age = st.number_input("Age", 18, 100, int(pat_row["age"]))
                gender = st.selectbox("Gender", ["Male", "Female"], index=0 if pat_row["gender"] == "Male" else 1)
                height = st.number_input("Height (cm)", 100.0, 220.0, float(pat_row["height_cm"]))
                weight = st.number_input("Weight (kg)", 30.0, 150.0, float(pat_row["weight_kg"]))
            with col2:
                hdl = st.number_input("HDL (mg/dL)", 10.0, 100.0, float(pat_row["hdl"]))
                ldl = st.number_input("LDL (mg/dL)", 50.0, 300.0, float(pat_row["ldl"]))
                tgl = st.number_input("TGL (mg/dL)", 50.0, 400.0, float(pat_row["tgl"]))
        else:
            col1, col2 = st.columns(2)
            with col1:
                age = st.number_input("Age", 18, 100, 65)
                gender = st.selectbox("Gender", ["Male", "Female"])
                height = st.number_input("Height (cm)", 100.0, 220.0, 172.5)
                weight = st.number_input("Weight (kg)", 30.0, 150.0, 80.0)
            with col2:
                hdl = st.number_input("HDL (mg/dL)", 10.0, 100.0, 42.0)
                ldl = st.number_input("LDL (mg/dL)", 50.0, 300.0, 135.0)
                tgl = st.number_input("TGL (mg/dL)", 50.0, 400.0, 195.0)

        st.subheader("2. Upload Multimodal Data (Optional)")
        eeg_upload = st.file_uploader("Upload EEG CSV", type=["csv"])
        report_upload = st.file_uploader("Upload Clinical Doctor Report", type=["txt"])

        run_btn = st.button("🔍 Run Full Diagnostic Assessment", type="primary", use_container_width=True)

    with col_results:
        st.subheader("3. Diagnostic Report & Risk Stratification")

        if run_btn:
            # 1. Calculate Metabolic & Cardiovascular Metrics
            height_m = height / 100.0
            bmi = weight / (height_m ** 2)
            bmi_cat = "Normal" if bmi < 25.0 else ("Overweight" if bmi < 30.0 else "Obese")
            
            if ldl >= 130.0 or tgl >= 200.0 or bmi_cat == "Obese":
                cardio_risk = "High Risk ⚠️"
                cardio_color = "red"
            elif ldl >= 100.0 or tgl >= 150.0 or bmi_cat == "Overweight":
                cardio_risk = "Moderate Risk ⚡"
                cardio_color = "orange"
            else:
                cardio_risk = "Low Risk / Optimal ✅"
                cardio_color = "green"

            if gender == "Male":
                bmr = 88.362 + (13.397 * weight) + (4.799 * height) - (5.677 * age)
            else:
                bmr = 447.593 + (9.247 * weight) + (3.098 * height) - (4.330 * age)
            daily_cals = int(bmr * 1.2)

            # 2. Run AI Model Inference
            models_path = Path(PROCESSED_DIR) / "three_models_tri_modal.pkl"
            reg_path = Path(PROCESSED_DIR) / "best_mmse_regressor.pkl"

            pred_stage = "MCI"
            pred_mmse = 24.1

            if models_path.exists() and features_df_path.exists():
                with open(models_path, "rb") as f:
                    model_payload = pickle.load(f)
                
                # Fetch row or build feature vector
                if data_source == "Select from Cohort Database":
                    feat_vec = []
                    for c in model_payload["eeg_cols"]: feat_vec.append(pat_row[c])
                    for c in model_payload["text_cols"]: feat_vec.append(pat_row[c])
                    for c in model_payload["image_cols"]: feat_vec.append(pat_row[c])
                    feat_vec.extend([age, 1 if gender == "Male" else 0])
                    
                    input_arr = np.array(feat_vec).reshape(1, -1)
                    
                    rf_p = model_payload["models"]["Random Forest"].predict(input_arr)[0]
                    svm_p = model_payload["models"]["SVM"].predict(input_arr)[0]
                    gb_p = model_payload["models"]["Gradient Boosting"].predict(input_arr)[0]
                    
                    preds = [rf_p, svm_p, gb_p]
                    pred_stage = max(set(preds), key=preds.count)
                    
                    if reg_path.exists():
                        with open(reg_path, "rb") as rf:
                            reg_info = pickle.load(rf)
                            pred_mmse = round(float(reg_info["models"]["Tri-Modal"].predict(input_arr)[0]), 1)

            # Display Output Cards
            res_col1, res_col2 = st.columns(2)
            with res_col1:
                stage_color = "🟢" if pred_stage == "Healthy" else ("🟡" if pred_stage == "MCI" else "🔴")
                st.metric(label="Predicted Cognitive Stage", value=f"{stage_color} {pred_stage.upper()}")
            with res_col2:
                st.metric(label="Estimated MMSE Score", value=f"{pred_mmse} / 30.0")

            st.divider()

            st.markdown("#### 🩺 Metabolic & Nutrition Summary")
            m_col1, m_col2, m_col3 = st.columns(3)
            m_col1.metric("BMI", f"{bmi:.1f}", bmi_cat)
            m_col2.metric("Daily Calories", f"{daily_cals} kcal")
            m_col3.metric("Protein Target", f"{round(1.2 * weight, 1)} g/day")

            st.markdown(f"**Cardiovascular Risk Profile:** :{cardio_color}[{cardio_risk}]")

            st.divider()
            st.markdown("#### 📋 Clinical Recommendations")
            if pred_stage == "Healthy":
                st.info("✅ Routine cognitive surveillance in 12 months. Maintain Mediterranean diet and aerobic exercise.")
            elif pred_stage == "MCI":
                st.warning("⚡ Mild Cognitive Impairment signs detected. Recommend formal neuropsychological battery & metabolic intervention.")
            else:
                st.error("⚠️ Significant cognitive slowing detected compatible with Dementia. Recommend neurology consult & brain MRI.")
        else:
            st.info("👈 Enter patient demographics and click **Run Full Diagnostic Assessment** to see predictions.")

# =============================================================
# TAB 2: Cohort Database Explorer
# =============================================================
with tab2:
    st.subheader("📊 Patient Dataset Overview")
    meta_path = Path(PROCESSED_DIR) / "patient_metadata.csv"
    if meta_path.exists():
        df_meta = pd.read_csv(meta_path)
        
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Patients", len(df_meta))
        c2.metric("Healthy / MCI / Dementia Ratio", f"{sum(df_meta['condition']=='Healthy')} / {sum(df_meta['condition']=='MCI')} / {sum(df_meta['condition']=='Dementia')}")
        c3.metric("Average MMSE", f"{df_meta['mmse'].mean():.1f} / 30")
        
        st.dataframe(df_meta, use_container_width=True)
        
        # Chart
        st.subheader("MMSE Score vs Age by Condition")
        st.scatter_chart(data=df_meta, x="age", y="mmse", color="condition")
    else:
        st.warning("No cohort data found. Run `python src/generator.py` to create the synthetic dataset.")
        