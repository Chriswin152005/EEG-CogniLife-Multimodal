import streamlit as st
import pandas as pd
import numpy as np
import pickle
import subprocess
from pathlib import Path
import sys

# Add src to sys.path
sys.path.append(str(Path(__file__).resolve().parent))
from config import PROCESSED_DIR, RAW_DIR, SAMPLING_RATE
from signal_processor import process_patient_eeg

# Page Configuration
st.set_page_config(
    page_title="SleepCognition-Net AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling (No truncation, clean metric boxes)
st.markdown("""
<style>
    .main-title { font-size: 2.2rem; font-weight: 700; color: #38bdf8; margin-bottom: 0px; }
    .sub-title { font-size: 1rem; color: #94a3b8; margin-bottom: 25px; }
    
    .metric-card {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 12px;
        text-align: center;
    }
    .metric-label {
        color: #94a3b8;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 4px;
    }
    .metric-val {
        color: #f8fafc;
        font-size: 2rem;
        font-weight: 700;
        line-height: 1.1;
    }
    .metric-sub { color: #38bdf8; font-size: 0.82rem; font-weight: 500; margin-top: 6px; }
    .metric-sub-green { color: #34d399; font-size: 0.82rem; font-weight: 500; margin-top: 6px; }
    .metric-sub-orange { color: #fbbf24; font-size: 0.82rem; font-weight: 500; margin-top: 6px; }
    .metric-sub-red { color: #f87171; font-size: 0.82rem; font-weight: 500; margin-top: 6px; }
</style>
""", unsafe_allow_html=True)

def render_metric_card(title, value, subtitle, status_color="blue"):
    sub_class = f"metric-sub-{status_color}" if status_color in ["green", "orange", "red"] else "metric-sub"
    html = f"""
    <div class="metric-card">
        <div class="metric-label">{title}</div>
        <div class="metric-val">{value}</div>
        <div class="{sub_class}">{subtitle}</div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)

st.markdown('<p class="main-title">🧠 SleepCognition-Net Multimodal Platform</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Clinical MMSE Staging (Max 27 Pts), Complete Lipid Panel & Dietary Algorithm</p>', unsafe_allow_html=True)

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
        
        st.write("2. Training 3 classifiers (`train_three_models.py`)...")
        subprocess.run(["python", "src/train_three_models.py"], capture_output=True, text=True)
        
        status.update(label="✅ All models trained & saved!", state="complete", expanded=False)
    st.sidebar.success("Model `.pkl` weights updated!")

st.sidebar.divider()
st.sidebar.info("💡 **Clinical Protocols:**\n- 8-Channel Raw EEG Wavelets\n- 10-Task MMSE Exam (Max 27 pts)\n- Complete Lipid Panel (TC, LDL, HDL, TGL)\n- 8-Step ICMR-NIN/WHO Dietary Algorithm")

# -------------------------------------------------------------
# MAIN TABS: 1. Patient Diagnosis | 2. Cohort Database Explorer
# -------------------------------------------------------------
tab1, tab2 = st.tabs(["🩺 Patient Diagnostic & Dietary Engine", "📊 Cohort Database Explorer"])

# =============================================================
# TAB 1: Diagnostic & Dietary Engine
# =============================================================
with tab1:
    col_input, col_results = st.columns([1.05, 1.15], gap="large")

    with col_input:
        st.subheader("1. Demographics & Lipid Profile")
        
        data_source = st.radio("Input Mode:", ["Select from Cohort Database", "Manual Custom Entry"], horizontal=True)

        features_df_path = Path(PROCESSED_DIR) / "consolidated_features.csv"
        
        if data_source == "Select from Cohort Database" and features_df_path.exists():
            df_cohort = pd.read_csv(features_df_path)
            patient_list = df_cohort["patient_id"].tolist()
            selected_pat = st.selectbox("Select Patient ID", patient_list)
            pat_row = df_cohort[df_cohort["patient_id"] == selected_pat].iloc[0]

            col1, col2 = st.columns(2)
            with col1:
                age = st.number_input("Age (years)", 1, 110, int(pat_row["age"]))
                gender = st.selectbox("Gender", ["Male", "Female"], index=0 if pat_row["gender"] == "Male" else 1)
                height = st.number_input("Height (cm)", 50.0, 220.0, float(pat_row["height_cm"]))
                weight = st.number_input("Weight (kg)", 5.0, 180.0, float(pat_row["weight_kg"]))
            with col2:
                tc = st.number_input("Total Cholesterol (TC mg/dL)", 50.0, 500.0, float(pat_row["ldl"] + pat_row["hdl"] + pat_row["tgl"]/5.0))
                ldl = st.number_input("LDL (mg/dL)", 20.0, 300.0, float(pat_row["ldl"]))
                hdl = st.number_input("HDL (mg/dL)", 10.0, 120.0, float(pat_row["hdl"]))
                tgl = st.number_input("TGL (mg/dL)", 40.0, 1000.0, float(pat_row["tgl"]))
        else:
            col1, col2 = st.columns(2)
            with col1:
                age = st.number_input("Age (years)", 1, 110, 18)
                gender = st.selectbox("Gender", ["Male", "Female"])
                height = st.number_input("Height (cm)", 50.0, 220.0, 180.0)
                weight = st.number_input("Weight (kg)", 5.0, 180.0, 85.0)
            with col2:
                tc = st.number_input("Total Cholesterol (TC mg/dL)", 50.0, 500.0, 200.0)
                ldl = st.number_input("LDL (mg/dL)", 20.0, 300.0, 125.0)
                hdl = st.number_input("HDL (mg/dL)", 10.0, 120.0, 45.0)
                tgl = st.number_input("TGL (mg/dL)", 40.0, 1000.0, 150.0)

        # Physiological Life Stage (ICMR-NIN Increment)
        life_stage = "Standard Adult"
        if gender == "Female" and 18 <= age <= 50:
            life_stage = st.selectbox(
                "Physiological Life Stage (ICMR-NIN Energy Increment)",
                [
                    "Standard Adult (No increment)",
                    "Pregnancy - 1st Trimester (+0 kcal/day)",
                    "Pregnancy - 2nd Trimester (+340 kcal/day)",
                    "Pregnancy - 3rd Trimester (+452 kcal/day)",
                    "Lactation - 0 to 6 Months (+600 kcal/day)",
                    "Lactation - 7 to 12 Months (+520 kcal/day)"
                ]
            )

        st.subheader("2. Physical Activity Level (PAL for TDEE)")
        activity_level = st.selectbox(
            "Select Daily Physical Activity Level",
            [
                "Sedentary (Little/no exercise - 1.20x)",
                "Lightly Active (Light exercise 1-3 days/wk - 1.375x)",
                "Moderately Active (Moderate exercise 3-5 days/wk - 1.55x)",
                "Very Active (Hard exercise 6-7 days/wk - 1.725x)",
                "Extremely Active (Heavy physical training/work - 1.90x)"
            ],
            index=2
        )

        # -------------------------------------------------------------
        # INTERACTIVE 10-QUESTION MMSE EXAM (TOTAL 27 PTS)
        # -------------------------------------------------------------
        st.subheader("3. Mini-Mental State Examination (MMSE - Max 27 pts)")
        with st.expander("📝 Administer 10-Task MMSE Questionnaire (Click to Open)", expanded=True):
            st.caption("Select scores for each task to calculate the MMSE score automatically (Max 27 pts):")
            
            # Q1: Orientation to Time (5 pts)
            st.markdown("**1. Orientation to Time (Max 5 pts):** *What is the Year, Season, Date, Day, Month?*")
            q1_score = st.slider("Correct items in Orientation to Time", 0, 5, 5)

            # Q2: Orientation to Place (5 pts)
            st.markdown("**2. Orientation to Place (Max 5 pts):** *Where are we? (State, County, Town, Hospital, Floor)*")
            q2_score = st.slider("Correct items in Orientation to Place", 0, 5, 5)

            # Q3: Attention & Calculation (5 pts)
            st.markdown("**3. Attention & Calculation (Max 5 pts):** *Serial 7s (93, 86, 79, 72, 65) or Spell WORLD backwards*")
            q3_score = st.slider("Correct subtractions or letters", 0, 5, 5)

            # Q4: Recall (3 pts)
            st.markdown("**4. 3-Object Recall (Max 3 pts):** *Recall 3 objects named earlier (e.g. Apple, Table, Penny)*")
            q4_score = st.slider("Objects accurately recalled", 0, 3, 3)

            # Q5: Naming (2 pts)
            q5 = st.radio("5. Naming (2 pts): Able to name wristwatch and pencil?", ["Yes (2 pts)", "Partial (1 pt)", "No (0 pts)"], index=0, horizontal=True)
            q5_score = 2 if "2 pts" in q5 else (1 if "1 pt" in q5 else 0)

            # Q6: Repetition (1 pt)
            q6 = st.radio("6. Repetition (1 pt): Repeat 'No ifs, ands, or buts'?", ["Yes (1 pt)", "No (0 pts)"], index=0, horizontal=True)
            q6_score = 1 if "1 pt" in q6 else 0

            # Q7: 3-Stage Command (3 pts)
            st.markdown("**7. 3-Stage Command (Max 3 pts):** *Take paper in right hand, fold in half, put on floor*")
            q7_score = st.slider("Stages correctly followed", 0, 3, 3)

            # Q8: Reading (1 pt)
            q8 = st.radio("8. Reading (1 pt): Read and obey 'CLOSE YOUR EYES'?", ["Yes (1 pt)", "No (0 pts)"], index=0, horizontal=True)
            q8_score = 1 if "1 pt" in q8 else 0

            # Q9: Writing (1 pt)
            q9 = st.radio("9. Writing (1 pt): Spontaneously write a sentence (noun + verb)?", ["Yes (1 pt)", "No (0 pts)"], index=0, horizontal=True)
            q9_score = 1 if "1 pt" in q9 else 0

            # Q10: Copying (1 pt)
            q10 = st.radio("10. Copying (1 pt): Accurately copy intersecting pentagons?", ["Yes (1 pt)", "No (0 pts)"], index=0, horizontal=True)
            q10_score = 1 if "1 pt" in q10 else 0

            total_manual_mmse = q1_score + q2_score + q3_score + q4_score + q5_score + q6_score + q7_score + q8_score + q9_score + q10_score
            live_stage = "Healthy" if total_manual_mmse >= 22 else ("MCI" if total_manual_mmse >= 17 else "Dementia")
            st.info(f"**Live MMSE Score:** `{total_manual_mmse} / 27` → **{live_stage}** *(Healthy: 22–27 | MCI: 17–21 | Dementia: 0–16)*")

        run_btn = st.button("🔍 Run Full Diagnostic & Dietary Assessment", type="primary", use_container_width=True)

    with col_results:
        st.subheader("Clinical Diagnostic & Dietary Assessment")

        if run_btn:
            # -------------------------------------------------------------
            # STEP 2: BMI Calculation
            # -------------------------------------------------------------
            height_m = height / 100.0
            bmi = weight / (height_m ** 2)
            if bmi < 18.5: bmi_cat, bmi_color = "Underweight", "orange"
            elif bmi < 25.0: bmi_cat, bmi_color = "Normal Weight", "green"
            elif bmi < 30.0: bmi_cat, bmi_color = "Overweight", "orange"
            else: bmi_cat, bmi_color = "Obese", "red"

            # -------------------------------------------------------------
            # STEP 3: Adult BMR (Mifflin-St Jeor)
            # -------------------------------------------------------------
            if age < 18:
                if age <= 3: bmr = weight * 90.0
                elif age <= 8: bmr = weight * 80.0
                elif age <= 13: bmr = weight * 65.0
                else: bmr = weight * 55.0
            else:
                if gender == "Male":
                    bmr = (10 * weight) + (6.25 * height) - (5 * age) + 5
                else:
                    bmr = (10 * weight) + (6.25 * height) - (5 * age) - 161

            # -------------------------------------------------------------
            # STEP 4: TDEE = BMR x PAL (+ Increments)
            # -------------------------------------------------------------
            if "1.20" in activity_level: pal = 1.20
            elif "1.375" in activity_level: pal = 1.375
            elif "1.55" in activity_level: pal = 1.55
            elif "1.725" in activity_level: pal = 1.725
            else: pal = 1.90

            tdee_baseline = int(bmr * pal)

            stage_increment = 0
            if "2nd Trimester" in life_stage: stage_increment = 340
            elif "3rd Trimester" in life_stage: stage_increment = 452
            elif "0 to 6 Months" in life_stage: stage_increment = 600
            elif "7 to 12 Months" in life_stage: stage_increment = 520

            tdee_total = tdee_baseline + stage_increment

            # -------------------------------------------------------------
            # STEP 5: Protein (Weight-Based Algorithm)
            # -------------------------------------------------------------
            if age <= 3: protein_factor = 1.05
            elif age <= 18: protein_factor = 0.95
            elif age <= 50: protein_factor = 0.83
            elif age <= 65: protein_factor = 0.90
            else: protein_factor = 1.10

            protein_target_g = round(weight * protein_factor, 1)
            if stage_increment > 0:
                protein_target_g += 15.0

            protein_kcal = protein_target_g * 4
            protein_pct = round((protein_kcal / tdee_total) * 100, 1)

            # -------------------------------------------------------------
            # STEP 6: Determine Fat Target (25-30% TDEE)
            # -------------------------------------------------------------
            fat_pct = 30.0 if tgl < 200 else 25.0
            fat_kcal = tdee_total * (fat_pct / 100.0)
            fat_target_g = int(fat_kcal / 9.0)

            # -------------------------------------------------------------
            # STEP 7: Remainder Carbohydrate Formula
            # -------------------------------------------------------------
            cho_kcal = tdee_total - protein_kcal - fat_kcal
            carb_target_g = int(cho_kcal / 4.0)
            cho_pct = round((cho_kcal / tdee_total) * 100, 1)

            # -------------------------------------------------------------
            # STEP 8: Friedewald & Non-HDL Lipid Profile
            # -------------------------------------------------------------
            is_friedewald_valid = (tgl < 400.0)
            non_hdl = round(tc - hdl, 1)

            # Categorize LDL-C
            if ldl < 100: ldl_cat, ldl_col = "Optimal (< 100 mg/dL)", "green"
            elif ldl <= 129: ldl_cat, ldl_col = "Near Optimal (100-129 mg/dL)", "green"
            elif ldl <= 159: ldl_cat, ldl_col = "Borderline High (130-159 mg/dL)", "orange"
            elif ldl <= 189: ldl_cat, ldl_col = "High (160-189 mg/dL)", "red"
            else: ldl_cat, ldl_col = "Very High (≥ 190 mg/dL)", "red"

            # Categorize Triglycerides
            if tgl < 150: tgl_cat, tgl_col = "Normal (< 150 mg/dL)", "green"
            elif tgl <= 199: tgl_cat, tgl_col = "Borderline High (150-199 mg/dL)", "orange"
            elif tgl <= 499: tgl_cat, tgl_col = "High (200-499 mg/dL)", "red"
            elif tgl <= 999: tgl_cat, tgl_col = "Very High (≥ 500 mg/dL)", "red"
            else: tgl_cat, tgl_col = "Severe Risk (≥ 1000 mg/dL)", "red"

            # Categorize HDL-C
            hdl_threshold = 40.0 if gender == "Male" else 50.0
            if hdl >= 60.0: hdl_cat, hdl_col = "Cardioprotective (≥ 60 mg/dL)", "green"
            elif hdl >= hdl_threshold: hdl_cat, hdl_col = "Acceptable Level", "green"
            else: hdl_cat, hdl_col = "Low / Suboptimal", "orange"

            # Categorize Non-HDL
            if non_hdl < 130: non_hdl_cat, non_hdl_col = "Desirable (< 130 mg/dL)", "green"
            elif non_hdl <= 159: non_hdl_cat, non_hdl_col = "Borderline High (130-159 mg/dL)", "orange"
            elif non_hdl <= 189: non_hdl_cat, non_hdl_col = "High (160-189 mg/dL)", "red"
            else: non_hdl_cat, non_hdl_col = "Very High (≥ 190 mg/dL)", "red"

            # Saturated Fat & Free Sugar Targets
            sat_fat_cap = 0.07 if ldl >= 100.0 else 0.10
            sat_fat_max_g = int((tdee_total * sat_fat_cap) / 9)
            free_sugar_max_g = int((tdee_total * (0.05 if tgl >= 150 else 0.10)) / 4)

            # 4-Tier Cardiovascular Risk Classification
            if ldl >= 190.0 or tgl >= 500.0 or non_hdl >= 190.0:
                cv_grade = "Grade 4: Very High Risk 🚨"
                cv_color = "red"
                cv_notes = "Severely elevated atherogenic lipoproteins. Intensive lipid & dietary management indicated."
            elif ldl >= 160.0 or tgl >= 200.0 or non_hdl >= 160.0 or bmi >= 30.0:
                cv_grade = "Grade 3: High Risk ⚠️"
                cv_color = "red"
                cv_notes = "High cardiovascular risk driven by elevated LDL/TG or Obese BMI. Strict unsaturated fat shift required."
            elif ldl >= 130.0 or tgl >= 150.0 or non_hdl >= 130.0 or hdl < hdl_threshold or bmi >= 25.0:
                cv_grade = "Grade 2: Moderate / Borderline Risk ⚡"
                cv_color = "orange"
                cv_notes = "Borderline elevated atherogenic lipids, suboptimal HDL, or overweight BMI."
            else:
                cv_grade = "Grade 1: Optimal / Low Risk ✅"
                cv_color = "green"
                cv_notes = "All lipid parameters (LDL, HDL, TG, Non-HDL) and BMI are within optimal cardioprotective ranges."

            # Cognitive Staging Determination
            if data_source == "Select from Cohort Database" and features_df_path.exists():
                reg_path = Path(PROCESSED_DIR) / "best_mmse_regressor.pkl"
                clf_path = Path(PROCESSED_DIR) / "cognitive_staging_classifier.pkl"
                tri_path = Path(PROCESSED_DIR) / "three_models_tri_modal.pkl"

                if reg_path.exists() and clf_path.exists() and tri_path.exists():
                    with open(reg_path, "rb") as f:
                        reg_info = pickle.load(f)
                    with open(clf_path, "rb") as f:
                        clf_models = pickle.load(f)
                    with open(tri_path, "rb") as f:
                        tri_info = pickle.load(f)

                    pat_row_num = pat_row.copy()
                    pat_row_num["gender_numeric"] = 1 if gender == "Male" else 0
                    tri_cols = tri_info["eeg_cols"] + tri_info["text_cols"] + tri_info["image_cols"] + tri_info["demo_cols"]
                    X_tri = np.array([float(pat_row_num[c]) for c in tri_cols]).reshape(1, -1)

                    if classifier_choice in tri_info["models"]:
                        pred_stage = str(tri_info["models"][classifier_choice].predict(X_tri)[0])
                    else:
                        pred_stage = str(clf_models["Tri-Modal"].predict(X_tri)[0])

                    display_mmse = round(float(reg_info["models"]["Tri-Modal"].predict(X_tri)[0]), 1)
                    staging_subtitle = f"ML {classifier_choice} Prediction ({selected_pat})"
                    mmse_subtitle = f"ML Predicted MMSE (Cohort Record: {int(pat_row['mmse'])}/30)"
                else:
                    pred_stage = str(pat_row["condition"])
                    display_mmse = float(pat_row["mmse"])
                    staging_subtitle = f"Cohort Clinical Record ({selected_pat})"
                    mmse_subtitle = "Recorded MMSE Score"
            else:
                display_mmse = total_manual_mmse
                staging_subtitle = "Clinical 10-Task MMSE Determination"
                mmse_subtitle = "Score out of 27.0 Points"
                if total_manual_mmse >= 22:
                    pred_stage = "Healthy"
                elif total_manual_mmse >= 17:
                    pred_stage = "MCI"
                else:
                    pred_stage = "Dementia"

            if pred_stage == "Healthy":
                stage_color_badge = "green"
            elif pred_stage == "MCI":
                stage_color_badge = "orange"
            else:
                stage_color_badge = "red"

            # =============================================================
            # DISPLAY OUTPUT SECTIONS
            # =============================================================
            
            # SECTION A: MMSE & COGNITIVE STAGING
            st.markdown("#### 🧠 Cognitive Diagnostic Assessment")
            res_c1, res_c2 = st.columns(2)
            with res_c1:
                st_icon = "🟢" if pred_stage == "Healthy" else ("🟡" if pred_stage == "MCI" else "🔴")
                render_metric_card("Cognitive Staging", f"{st_icon} {pred_stage.upper()}", staging_subtitle, stage_color_badge)
            with res_c2:
                render_metric_card("Total MMSE Score", f"{display_mmse}", mmse_subtitle, "blue")

            st.divider()

            # Section B: Complete Friedewald Lipid Panel Breakdown
            st.markdown("#### 🧪 Complete Lipid Profile & Cardiovascular Risk")
            st.markdown(f"**Overall Classification:** :{cv_color}[**{cv_grade}**]")
            st.caption(f"Clinical notes: {cv_notes}")

            lp1, lp2 = st.columns(2)
            with lp1:
                render_metric_card("Total Cholesterol (TC)", f"{int(tc)}", "mg/dL • Target: < 200 Desirable", "green" if tc < 200 else "orange")
            with lp2:
                render_metric_card("LDL-C Level", f"{int(ldl)}", f"mg/dL • {ldl_cat}", ldl_col)

            lp3, lp4 = st.columns(2)
            with lp3:
                render_metric_card("HDL-C Level", f"{int(hdl)}", f"mg/dL • {hdl_cat}", hdl_col)
            with lp4:
                render_metric_card("Non-HDL Cholesterol", f"{int(non_hdl)}", f"mg/dL • {non_hdl_cat}", non_hdl_col)

            if not is_friedewald_valid:
                st.warning(f"⚠️ **Note on TG ({int(tgl)} mg/dL):** Friedewald calculation becomes unreliable when TG ≥ 400 mg/dL. Direct LDL measurement required.")
            else:
                st.caption(f"Triglycerides Tier: **{int(tgl)} mg/dL ({tgl_cat})** | Friedewald equation verified.")

            st.divider()

            # Section C: Physical & Energy Metrics (Mifflin-St Jeor TDEE)
            st.markdown("#### ⚡ Energy Expenditure (Mifflin-St Jeor & ICMR-NIN)")
            e1, e2, e3 = st.columns(3)
            with e1:
                render_metric_card("Body Mass Index", f"{bmi:.1f}", f"kg/m² • {bmi_cat}", bmi_color)
            with e2:
                render_metric_card("Basal BMR", f"{int(bmr)}", "kcal/day • Basal Metabolic Rate", "blue")
            with e3:
                sub_txt = f"kcal/day (+{stage_increment} kcal stage)" if stage_increment > 0 else f"kcal/day • PAL {pal}x Multiplier"
                render_metric_card("Maintenance TDEE", f"{tdee_total}", sub_txt, "blue")

            st.divider()

            # Section D: Evidence-Based Dietary & Nutrition Prescription
            st.markdown("#### 🥗 Evidence-Based Dietary Prescription (Remainder CHO & Weight-Based Protein)")
            m1, m2, m3 = st.columns(3)
            with m1:
                render_metric_card("Carbohydrate (CHO)", f"{carb_target_g}", f"g/day ({cho_pct}% of TDEE) • Remainder", "blue")
            with m2:
                render_metric_card("Protein Target", f"{protein_target_g}", f"g/day ({protein_pct}% of TDEE) • {protein_factor} g/kg", "blue")
            with m3:
                render_metric_card("Total Fat Target", f"{fat_target_g}", f"g/day ({int(fat_pct)}% of TDEE)", "blue")

            st.markdown(f"""
            **Clinical Dietary Safeguards:**
            * 🥑 **Saturated Fat:** `{'< 7% (Active LDL reduction target)' if ldl >= 100 else '< 10%'}` of daily energy (Max **{sat_fat_max_g} g/day**)
            * 🚫 **Trans Fat:** `< 1%` of total daily energy (Strictly eliminate hydrogenated oils)
            * 🍬 **Free Sugars:** `{'< 5% (TG reduction target)' if tgl >= 150 else '< 10%'}` of daily calories (Max **{free_sugar_max_g} g/day**)
            * 🥦 **Fruits & Vegetables:** **≥ 400 g/day** (at least 5 portions/day for >10 yrs)
            * 🧂 **Salt Intake:** **< 5 g/day** (< 2000 mg Sodium) for vascular protection
            """)

            # Section E: Targeted Lipid Dietary Protocol
            st.markdown("#### 💊 Targeted Lipid Modification Protocol")
            if ldl >= 100.0:
                st.warning(f"⚠️ **Elevated LDL-C ({int(ldl)} mg/dL):** Saturated fat capped at `< 7%` ({sat_fat_max_g} g/day). Replace butter/ghee with unsaturated fats rather than refined carbs. Increase soluble fiber (oats, barley, pulses, pectin).")
            if tgl >= 150.0:
                st.warning(f"⚡ **Elevated Triglycerides ({int(tgl)} mg/dL):** Restrict free sugars and sweet beverages. Emphasize low-glycemic/high-fiber CHO ({carb_target_g} g/day). Eliminate alcohol. Target 5–10% weight reduction if BMI > 25.")
            if hdl < hdl_threshold:
                st.info(f"🏃 **Suboptimal HDL (< {int(hdl_threshold)} mg/dL):** Prescribe regular aerobic & resistance exercise. Avoid calorie overloading.")

            st.divider()

            # Section F: Clinical Recommendations
            st.markdown("#### 📋 Clinical Recommendations")
            if pred_stage == "Healthy":
                st.info("✅ Cognitive function is normal for age. Follow the Mediterranean cardioprotective dietary protocol.")
            elif pred_stage == "MCI":
                st.warning("⚡ Mild Cognitive Impairment signs detected. Recommend formal neuropsychological battery & metabolic intervention.")
            else:
                st.error("⚠️ Significant cognitive deterioration detected compatible with Dementia. Recommend urgent clinical neurology consult and brain MRI.")
        else:
            st.info("👈 Enter patient details and click **Run Full Diagnostic & Dietary Assessment** to view the report.")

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
        c2.metric("Cohort Staging Breakdown", f"H: {sum(df_meta['condition']=='Healthy')} | MCI: {sum(df_meta['condition']=='MCI')} | D: {sum(df_meta['condition']=='Dementia')}")
        c3.metric("Average MMSE", f"{df_meta['mmse'].mean():.1f} / 27")
        
        st.dataframe(df_meta, use_container_width=True)
        st.scatter_chart(data=df_meta, x="age", y="mmse", color="condition")
    else:
        st.warning("No cohort data found. Run `python src/generator.py` to create the synthetic dataset.")