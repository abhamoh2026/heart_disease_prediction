# -*- coding: utf-8 -*-
import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st

# ============================================================
# إعداد الصفحة
# ============================================================
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="centered"
)

# ============================================================
# الأنماط (CSS)
# ============================================================
CSS_STYLE = """
<style>
html, body, [class*="css"] {
    direction: rtl;
    text-align: right;
}

.stApp {
    background: #ffffff !important;
}

.stNumberInput label,
.stNumberInput input,
.stSelectbox label,
.stSelectbox div {
    direction: rtl !important;
    text-align: right !important;
}

.stAlert,
.stButton > button {
    direction: rtl;
}

.stMarkdown, p, h1, h2, h3, h4, h5 {
    direction: rtl;
    text-align: right;
}

@keyframes pulse {
    0%%, 100%% {
        transform: scale(1);
        filter: drop-shadow(0 0 5px #dc2626);
    }
    50%% {
        transform: scale(1.2);
        filter: drop-shadow(0 0 25px #b91c1c);
    }
}

@keyframes heartbeat {
    0%%, 100%% {
        transform: scaleX(1);
        opacity: 0.7;
    }
    50%% {
        transform: scaleX(1.05);
        opacity: 1;
    }
}

@keyframes glow {
    0%%, 100%% {
        box-shadow: 0 0 8px #dc2626, 0 0 15px #ef4444;
    }
    50%% {
        box-shadow: 0 0 25px #b91c1c, 0 0 45px #ef4444;
    }
}

.heart-icon {
    display: block;
    text-align: center;
    font-size: 75px;
    animation: pulse 1s infinite;
    color: #dc2626;
}

.main-title {
    text-align: center;
    color: #991b1b;
    font-weight: 900;
    font-size: 2.2em;
    text-shadow: 0 0 10px rgba(220, 38, 38, 0.2);
}

.hb-line {
    height: 6px;
    background: linear-gradient(90deg, #dc2626, #f87171, #dc2626, #f87171, #dc2626);
    background-size: 200% 100%;
    border-radius: 10px;
    animation: heartbeat 1.5s ease-in-out infinite;
    margin: 20px 0;
    box-shadow: 0 0 15px rgba(220, 38, 38, 0.5);
}

.section-title {
    background: linear-gradient(90deg, #b91c1c, #ef4444);
    color: #ffffff;
    padding: 14px;
    border-radius: 12px;
    text-align: center;
    font-weight: bold;
    font-size: 1.2em;
    margin: 20px 0 15px 0;
    box-shadow: 0 4px 15px rgba(185, 28, 28, 0.4);
}

.stButton > button {
    background: linear-gradient(90deg, #b91c1c, #ef4444, #b91c1c) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 15px !important;
    font-weight: 900 !important;
    font-size: 1.2em !important;
    padding: 15px !important;
    animation: glow 2s infinite;
    width: 100%%;
}

.stButton > button:hover {
    transform: scale(1.05) !important;
}

.stMarkdown h5 {
    color: #1f2937 !important;
    font-weight: bold !important;
    font-size: 1.05em !important;
    margin-bottom: 5px !important;
}

.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {
    border-radius: 12px !important;
    border: 2px solid #fca5a5 !important;
    background: #ffffff !important;
    color: #1f2937 !important;
    font-weight: bold !important;
    font-size: 1.05em !important;
}

.info-card {
    background: #ffffff;
    padding: 20px;
    border-radius: 20px;
    border: 3px solid #fca5a5;
    box-shadow: 0 8px 25px rgba(220, 38, 38, 0.15);
    margin: 20px 0;
}

.info-card h3 {
    color: #991b1b;
    text-align: center;
    font-weight: 900;
}

.info-card p {
    color: #374151;
    font-size: 1.1em;
    line-height: 1.8;
    text-align: center;
    font-weight: 500;
}

.result-box {
    background: #ffffff;
    border: 2px solid #fca5a5;
    border-radius: 12px;
    padding: 15px;
    text-align: center;
    margin: 10px 0;
    box-shadow: 0 4px 15px rgba(220, 38, 38, 0.15);
}

.result-label {
    color: #991b1b;
    font-weight: bold;
    font-size: 1.1em;
    margin-bottom: 5px;
}

.result-value {
    color: #b91c1c;
    font-weight: 900;
    font-size: 1.5em;
}

.footer-text {
    text-align: center;
    color: #991b1b;
    font-weight: bold;
    font-size: 1.1em;
}
</style>
"""

st.markdown(CSS_STYLE, unsafe_allow_html=True)


# ============================================================
# تحميل النموذج والملفات المحفوظة
# ============================================================
MODEL_PATH = os.path.join("model", "heart_model.pkl")
SCALER_PATH = os.path.join("model", "scaler.pkl")
COLUMNS_PATH = os.path.join("model", "columns.pkl")


@st.cache_resource(show_spinner=False)
def load_artifacts():
    """تحميل النموذج والأدوات مع حماية كاملة ضد الأخطاء."""
    required = [MODEL_PATH, SCALER_PATH, COLUMNS_PATH]
    missing = [p for p in required if not os.path.exists(p)]
    if missing:
        return None, None, None, missing

    try:
        with open(MODEL_PATH, "rb") as f:
            loaded_model = pickle.load(f)
        with open(SCALER_PATH, "rb") as f:
            loaded_scaler = pickle.load(f)
        with open(COLUMNS_PATH, "rb") as f:
            loaded_columns = pickle.load(f)
        return loaded_model, loaded_scaler, list(loaded_columns), []
    except Exception as exc:
        return None, None, None, ["فشل تحميل الملفات: " + str(exc)]


model, scaler, columns, load_errors = load_artifacts()

if load_errors:
    st.error("خطأ في تحميل ملفات النموذج. تأكد من وجود مجلد model والملفات بداخله.")
    for err in load_errors:
        st.write("- " + str(err))
    st.stop()


# ============================================================
# رأس الصفحة
# ============================================================
st.markdown('<div class="heart-icon">&#10084;&#65039;</div>', unsafe_allow_html=True)
st.markdown('<div class="main-title">نظام التنبؤ بأمراض القلب الشامل</div>', unsafe_allow_html=True)
st.markdown('<div class="hb-line"></div>', unsafe_allow_html=True)

st.markdown(
    '<div class="info-card">'
    '<h3>إدخال البيانات الطبية الشاملة</h3>'
    '<p>قم بتعبئة كافة المؤشرات الحيوية والفئوية بدقة أدناه للحصول على تقييم تشخيصي دقيق.</p>'
    '</div>',
    unsafe_allow_html=True
)

st.markdown('<div class="section-title">لوحة إدخال المؤشرات الطبية</div>', unsafe_allow_html=True)


# ============================================================
# حقول الإدخال (عمودان)
# ============================================================
col1, col2 = st.columns(2)

with col1:
    st.markdown("##### العمر (Age)")
    age = st.number_input("Age", 1, 120, 50, label_visibility="collapsed")

    st.markdown("##### ضغط الدم أثناء الراحة (RestingBP)")
    resting_bp = st.number_input("RestingBP", 50, 250, 120, label_visibility="collapsed")

    st.markdown("##### مستوى الكوليسترول (Cholesterol)")
    cholesterol = st.number_input("Cholesterol", 0, 700, 200, label_visibility="collapsed")

    st.markdown("##### أقصى معدل لضربات القلب (MaxHR)")
    max_hr = st.number_input("MaxHR", 50, 250, 150, label_visibility="collapsed")

    st.markdown("##### مؤشر انخفاض ST (Oldpeak)")
    oldpeak = st.number_input(
        "Oldpeak", -3.0, 7.0, 1.0,
        step=0.1, format="%.2f",
        label_visibility="collapsed"
    )

with col2:
    st.markdown("##### الجنس (Sex)")
    sex = st.selectbox("Sex", ["Male", "Female"], label_visibility="collapsed")

    st.markdown("##### نوع ألم الصدر (ChestPainType)")
    chest_pain = st.selectbox(
        "ChestPainType", ["ATA", "NAP", "ASY", "TA"],
        label_visibility="collapsed"
    )

    st.markdown("##### سكر الدم صائماً > 120 (FastingBS)")
    fasting_bs = st.selectbox("FastingBS", [0, 1], label_visibility="collapsed")

    st.markdown("##### تخطيط القلب أثناء الراحة (RestingECG)")
    resting_ecg = st.selectbox(
        "RestingECG", ["Normal", "ST", "LVH"],
        label_visibility="collapsed"
    )

    st.markdown("##### ذبحة صدرية ناجمة عن التمارين (ExerciseAngina)")
    exercise_angina = st.selectbox(
        "ExerciseAngina", ["N", "Y"],
        label_visibility="collapsed"
    )

st.markdown("##### ميل قطعة ST (ST_Slope)")
st_slope = st.selectbox(
    "ST_Slope", ["Up", "Flat", "Down"],
    label_visibility="collapsed"
)

st.markdown('<div class="hb-line"></div>', unsafe_allow_html=True)


# ============================================================
# زر التنبؤ
# ============================================================
if st.button("اعرف المريض الآن", use_container_width=True):
    with st.spinner("جاري تحليل كافة المؤشرات الطبية..."):

        # 1) بناء القاموس بقيم افتراضية
        input_data = {}
        for col in columns:
            input_data[col] = 0

        # 2) تعبئة القيم العددية
        if "Age" in input_data:
            input_data["Age"] = age
        if "RestingBP" in input_data:
            input_data["RestingBP"] = resting_bp
        if "Cholesterol" in input_data:
            input_data["Cholesterol"] = cholesterol
        if "MaxHR" in input_data:
            input_data["MaxHR"] = max_hr
        if "Oldpeak" in input_data:
            input_data["Oldpeak"] = oldpeak
        if "FastingBS" in input_data:
            input_data["FastingBS"] = fasting_bs

        # 3) تعبئة القيم الفئوية (One-Hot Encoding)
        if sex == "Male" and "Sex_M" in input_data:
            input_data["Sex_M"] = 1

        cp_column = "ChestPainType_" + chest_pain
        if cp_column in input_data:
            input_data[cp_column] = 1

        ecg_column = "RestingECG_" + resting_ecg
        if ecg_column in input_data:
            input_data[ecg_column] = 1

        if exercise_angina == "Y" and "ExerciseAngina_Y" in input_data:
            input_data["ExerciseAngina_Y"] = 1

        slope_column = "ST_Slope_" + st_slope
        if slope_column in input_data:
            input_data[slope_column] = 1

        # 4) تحويل إلى DataFrame بنفس ترتيب columns
        try:
            input_df = pd.DataFrame([input_data], columns=columns)
        except Exception as exc:
            st.error("خطأ في تجهيز بيانات الإدخال: " + str(exc))
            st.stop()

        # 5) التوحيد (StandardScaler)
        try:
            df_scaled = scaler.transform(input_df)
        except Exception as exc:
            st.error("خطأ في تحجيم البيانات: " + str(exc))
            st.stop()

        # 6) التنبؤ
        try:
            prediction = model.predict(df_scaled)
            proba = None
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(df_scaled)
        except Exception as exc:
            st.error("خطأ أثناء التنبؤ: " + str(exc))
            st.stop()

        pred_value = int(np.ravel(prediction)[0])

        # 7) عرض النتيجة
        st.markdown('<div class="hb-line"></div>', unsafe_allow_html=True)
        st.markdown("<h3>تقرير نتيجة الفحص الشامل</h3>", unsafe_allow_html=True)

        if pred_value == 1:
            st.error("تحذير طبي: يُتوقع أن المريض مُصاب بمرض القلب.")

            if proba is not None and proba.shape[1] > 1:
                percent = proba[0][1] * 100
                percent_text = "{:.2f}%".format(percent)

                result_html = (
                    '<div class="result-box">'
                    '<div class="result-label">نسبة الإصابة المتوقعة</div>'
                    '<div class="result-value">' + percent_text + '</div>'
                    '</div>'
                )
                st.markdown(result_html, unsafe_allow_html=True)

            st.warning("توصية: يرجى مراجعة الطبيب المختص لإجراء الفحوصات اللازمة.")
        else:
            st.success("اطمئنان: يُتوقع أن المريض سليم.")

            if proba is not None and proba.shape[1] > 1:
                percent = proba[0][0] * 100
                percent_text = "{:.2f}%".format(percent)

                result_html = (
                    '<div class="result-box">'
                    '<div class="result-label">نسبة الثقة في السلامة</div>'
                    '<div class="result-value">' + percent_text + '</div>'
                    '</div>'
                )
                st.markdown(result_html, unsafe_allow_html=True)

            st.info("توصية: حافظ على نمط حياتك الصحي مع المتابعة الدورية.")


# ============================================================
# تذييل الصفحة
# ============================================================
st.markdown('<div class="hb-line"></div>', unsafe_allow_html=True)
st.markdown(
    '<p class="footer-text">نظام التنبؤ بأمراض القلب الشامل 2026</p>',
    unsafe_allow_html=True
)
