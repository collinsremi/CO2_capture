import json
import os
import re

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# ── Page configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CO₂ Capture Predictor (Izuchukwu's Project)",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Light theme styling ───────────────────────────────────────────────────────
st.markdown(
    """
    <style>
        .stApp {
            background: #F7F9FC;
            color: #0D2D52;
        }
        .banner {
            background: linear-gradient(135deg, #0F4C81 0%, #1A6DAD 55%, #90C3DD 100%);
            color: white;
            border-radius: 16px;
            padding: 26px 30px;
            margin-bottom: 24px;
        }
        .section-header {
            font-size: 1.05rem;
            font-weight: 700;
            color: #0D3B66;
            margin-bottom: 12px;
            padding-bottom: 6px;
            border-bottom: 2px solid #E6EFF9;
        }
        .stSidebar {
            background-color: #FFFFFF;
        }
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E6EFF9;
        }
        section[data-testid="stSidebar"] .stSlider label,
        section[data-testid="stSidebar"] .stMarkdown {
            color: #0D3B66 !important;
        }
        .stButton>button {
            border-radius: 10px;
        }
        .stMetric,
        .stMetricValue,
        .stMetricDelta,
        .stDataFrame,
        .stDataFrame td,
        .stDataFrame th,
        .stMarkdown,
        .stText,
        .stAlert,
        .streamlit-expanderHeader,
        .stTextArea textarea,
        .block-container *,
        .stMetric *,
        .stDataFrame *,
        .stAlert *,
        .stMarkdown *,
        .stText *,
        .streamlit-expanderHeader * {
            color: #0D2D52 !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best_model.pkl")
INFO_PATH = os.path.join(BASE_DIR, "best_model_info.pkl")
RESULTS_PATH = os.path.join(BASE_DIR, "results_summary.csv")
MODEL_PLOT_PATH = os.path.join(BASE_DIR, "model_comparison.png")
PARITY_PLOT_PATH = os.path.join(BASE_DIR, "parity_plots.png")
SHAP_PATH = os.path.join(BASE_DIR, "feature_importance.png")
OPT_PATH = os.path.join(BASE_DIR, "optimisation_results.csv")
GA_PATH = os.path.join(BASE_DIR, "ga_convergence.png")

FEATURE_FIELDS = ["flue_gas_flow", "inlet_co2", "absorber_temp", "mea_conc", "lg_ratio"]
FEATURE_LABELS = [
    "Flue gas flow (kmol/hr)",
    "Inlet CO₂ (mol%)",
    "Absorber temperature (°C)",
    "MEA concentration (wt%)",
    "L/G ratio (kg/kg)",
]
FEATURE_ALIASES = {
    "flue_gas_flow": {
        "flue gas flow",
        "flue gas flow rate",
        "flue gas",
        "flow rate",
        "flow",
        "fluegasflow",
    },
    "inlet_co2": {
        "inlet co2",
        "inlet co2 concentration",
        "co2 concentration",
        "inlet co2 mol",
        "co2",
        "inletco2",
    },
    "absorber_temp": {
        "absorber temperature",
        "temperature",
        "absorber temp",
        "temp",
    },
    "mea_conc": {
        "mea concentration",
        "mea conc",
        "mea",
        "solvent concentration",
    },
    "lg_ratio": {
        "l g ratio",
        "lg ratio",
        "liquid to gas ratio",
        "liquid gas ratio",
        "lg",
    },
}


def normalize_name(value):
    return re.sub(r"[^a-z0-9]+", " ", str(value).strip().lower()).strip()


def canonical_feature_name(name):
    norm = normalize_name(name)
    for feature, aliases in FEATURE_ALIASES.items():
        if norm in aliases:
            return feature

    if norm.startswith("flue gas flow") or norm.startswith("flow rate"):
        return "flue_gas_flow"
    if norm.startswith("inlet co2") or norm.startswith("co2"):
        return "inlet_co2"
    if norm.startswith("absorber temperature") or norm.startswith("absorber temp") or norm.startswith("temperature"):
        return "absorber_temp"
    if norm.startswith("mea") or norm.startswith("solvent concentration"):
        return "mea_conc"
    if norm.startswith("l g ratio") or norm.startswith("lg ratio") or norm.startswith("liquid"):
        return "lg_ratio"

    return None


def prepare_feature_frame(df):
    if df is None or df.empty:
        return None

    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)

    matched = {}
    for col in df.columns:
        feature = canonical_feature_name(col)
        if feature:
            matched[feature] = df[col]

    if len(matched) != len(FEATURE_FIELDS):
        numeric_columns = [col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])]
        if len(numeric_columns) >= len(FEATURE_FIELDS):
            for idx, feature in enumerate(FEATURE_FIELDS):
                matched[feature] = df[numeric_columns[idx]]
        else:
            return None

    prepared_df = pd.DataFrame({feature: matched[feature] for feature in FEATURE_FIELDS})
    prepared_df = prepared_df.apply(pd.to_numeric, errors="coerce")
    if prepared_df.isna().any().any():
        return None

    return prepared_df


def load_uploaded_input(uploaded_file):
    if uploaded_file is None:
        return None

    filename = (uploaded_file.name or "").lower()
    uploaded_file.seek(0)

    try:
        if filename.endswith(".csv"):
            return prepare_feature_frame(pd.read_csv(uploaded_file))

        if filename.endswith((".json", ".txt")):
            parsed = json.loads(uploaded_file.read().decode("utf-8"))
            if isinstance(parsed, dict):
                if isinstance(parsed.get("data"), list):
                    parsed = parsed["data"]
                else:
                    parsed = [parsed]

            if isinstance(parsed, list):
                if all(isinstance(item, dict) for item in parsed):
                    return prepare_feature_frame(pd.DataFrame(parsed))
                if all(isinstance(item, (int, float)) for item in parsed):
                    return prepare_feature_frame(pd.DataFrame([parsed]))
            return None

        if filename.endswith((".xlsx", ".xls")):
            return prepare_feature_frame(pd.read_excel(uploaded_file))
    except Exception:
        return None

    return None


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    info = joblib.load(INFO_PATH)
    return model, info["name"]

try:
    model, model_name = load_artifacts()
    model_loaded = True
except Exception as e:
    model_loaded = False
    model_name = "N/A"
    st.error(f"Model not found. Please run train_models.py first. Error: {e}")

uploaded_file = None
uploaded_df = None
use_uploaded_input = False

with st.sidebar:
    st.markdown("## Process inputs")
    st.markdown("Set operating conditions manually or upload CSV/JSON data for stream-style use.")
    st.markdown("---")

    uploaded_file = st.file_uploader(
        "Upload input file",
        type=["csv", "json", "txt", "xlsx", "xls"],
        help="CSV columns or JSON keys can use names like flow, inlet_co2, temperature, mea, lg_ratio.",
    )
    if uploaded_file is not None:
        uploaded_df = load_uploaded_input(uploaded_file)
        if uploaded_df is not None:
            st.success(f"Loaded {len(uploaded_df)} record(s).")
            st.dataframe(uploaded_df.head(8), use_container_width=True, hide_index=True)
        else:
            st.error("The file could not be parsed. Please check the format and column names.")

    use_uploaded_input = st.checkbox(
        "Use uploaded file instead of sidebar sliders",
        value=False,
        disabled=uploaded_file is None,
    )

    if not use_uploaded_input:
        st.markdown("### Manual inputs")
        flue_gas_flow = st.slider(
            "Flue gas flow rate (kmol/hr)", min_value=500, max_value=2000, value=1000, step=50
        )
        inlet_co2 = st.slider(
            "Inlet CO₂ concentration (mol%)", min_value=10.0, max_value=20.0, value=13.0, step=0.5
        )
        absorber_temp = st.slider(
            "Absorber temperature (°C)", min_value=30, max_value=60, value=40, step=1
        )
        mea_conc = st.slider(
            "MEA concentration (wt%)", min_value=20, max_value=40, value=30, step=1
        )
        lg_ratio = st.slider(
            "Liquid-to-gas ratio (kg/kg)", min_value=2.0, max_value=6.0, value=4.0, step=0.1
        )

    st.markdown("---")
    predict_btn = st.button("Predict performance")
    st.markdown(f"**Active model:** {model_name}")

st.markdown(
    """
    <div class="banner">
        <h1>MEA CO₂ Capture Predictor</h1>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="section-header">Model overview</div>', unsafe_allow_html=True)
row_left, row_right = st.columns([2.5, 1])
with row_left:
    st.write(
        "This app loads a trained pipeline model that scales inputs and predicts performance in one step. "
    )
with row_right:
    st.metric("Model loaded", "Yes" if model_loaded else "No")
    st.write(f"**Model:** {model_name}")
    st.write("**Inputs:** flow, inlet CO₂, temperature, MEA conc, L/G ratio")

FEATURE_LABELS = [
    "Flue gas flow (kmol/hr)",
    "Inlet CO₂ (mol%)",
    "Absorber temperature (°C)",
    "MEA concentration (wt%)",
    "L/G ratio (kg/kg)",
]

tab1, tab2, tab3, tab4 = st.tabs([
    "Prediction", "Performance", "Feature Importance", "Optimisation"
])

with tab1:
    st.markdown('<div class="section-header">Prediction</div>', unsafe_allow_html=True)
    if not model_loaded:
        st.warning("Model pipeline not available. Run train_models.py first.")
    elif predict_btn:
        if use_uploaded_input and uploaded_df is not None:
            input_df = uploaded_df
            st.info("Using uploaded file data for prediction.")
        else:
            input_df = pd.DataFrame([{
                "flue_gas_flow": flue_gas_flow,
                "inlet_co2": inlet_co2,
                "absorber_temp": absorber_temp,
                "mea_conc": mea_conc,
                "lg_ratio": lg_ratio,
            }])

        predictions = model.predict(input_df[FEATURE_FIELDS].to_numpy())
        records = []
        for index, row in input_df.iterrows():
            prediction = predictions[index]
            eta = np.clip(prediction[0], 0, 100)
            q = np.clip(prediction[1], 2.5, 5.5)
            eta_label = "Excellent" if eta >= 90 else "Good" if eta >= 75 else "Moderate" if eta >= 60 else "Poor"
            q_label = "Low" if q <= 3.5 else "Moderate" if q <= 4.2 else "High"
            co2_removed = row["flue_gas_flow"] * (row["inlet_co2"] / 100) * eta / 100 * 44
            records.append({
                "Record": index + 1,
                "CO₂ Capture Efficiency (%)": eta,
                "Reboiler Duty (MJ/kg CO₂)": q,
                "Estimated CO₂ Removed (kg/hr)": co2_removed,
                "Status": eta_label,
            })

        results_df = pd.DataFrame(records)
        st.dataframe(results_df, use_container_width=True, hide_index=True)

        if len(records) == 1:
            eta = results_df.iloc[0]["CO₂ Capture Efficiency (%)"]
            q = results_df.iloc[0]["Reboiler Duty (MJ/kg CO₂)"]
            co2_removed = results_df.iloc[0]["Estimated CO₂ Removed (kg/hr)"]

            col1, col2, col3 = st.columns(3)
            col1.metric("CO₂ Capture Efficiency", f"{eta:.1f}%", results_df.iloc[0]["Status"])
            col2.metric("Reboiler Duty", f"{q:.3f} MJ/kg CO₂", "Low" if q <= 3.5 else "Moderate" if q <= 4.2 else "High")
            col3.metric("Estimated CO₂ Removed", f"{co2_removed:,.0f} kg/hr")

            st.markdown('<div class="section-header">Prediction details</div>', unsafe_allow_html=True)
            left, right = st.columns([1.5, 1])
            with left:
                st.write("**Operating conditions**")
                st.dataframe(
                    pd.DataFrame({"Parameter": FEATURE_LABELS, "Value": [
                        input_df.iloc[0]["flue_gas_flow"],
                        input_df.iloc[0]["inlet_co2"],
                        input_df.iloc[0]["absorber_temp"],
                        input_df.iloc[0]["mea_conc"],
                        input_df.iloc[0]["lg_ratio"],
                    ]}),
                    use_container_width=True,
                    hide_index=True,
                )
            with right:
                st.write("**Engineering assessment**")
                st.write(f"- Capture efficiency is **{results_df.iloc[0]['Status']}**.")
                st.write(f"- Reboiler duty is **{'Low' if q <= 3.5 else 'Moderate' if q <= 4.2 else 'High'}**.")
                st.write(f"- Estimated CO₂ removed: **{co2_removed:,.0f} kg/hr**.")

            fig, axes = plt.subplots(1, 2, figsize=(10, 3))
            axes[0].barh(["Capture efficiency"], [eta], color="#0F4C81")
            axes[0].set_xlim(0, 100)
            axes[0].set_xlabel("%")
            axes[0].set_title("Capture efficiency")
            axes[0].axvline(90, color="#DAB907", linestyle="--", linewidth=1)

            axes[1].barh(["Reboiler duty"], [q], color="#107896")
            axes[1].set_xlim(2.5, 5.5)
            axes[1].set_xlabel("MJ/kg CO₂")
            axes[1].set_title("Reboiler duty")
            axes[1].axvline(3.8, color="#D32F2F", linestyle="--", linewidth=1)

            st.pyplot(fig)
            plt.close()
    else:
        st.info("Choose process conditions in the sidebar or upload a CSV/JSON file then click Predict performance.")

with tab2:
    st.markdown('<div class="section-header">Model performance</div>', unsafe_allow_html=True)
    if os.path.exists(RESULTS_PATH):
        performance_df = pd.read_csv(RESULTS_PATH)
        st.dataframe(performance_df, use_container_width=True)
    else:
        st.warning("Performance results not found. Run train_models.py to generate them.")

    if os.path.exists(MODEL_PLOT_PATH):
        st.image(MODEL_PLOT_PATH, caption="Model comparison metrics", use_column_width=True)
    if os.path.exists(PARITY_PLOT_PATH):
        st.image(PARITY_PLOT_PATH, caption="Actual vs predicted parity plots", use_column_width=True)

with tab3:
    st.markdown('<div class="section-header">Feature importance</div>', unsafe_allow_html=True)
    if os.path.exists(SHAP_PATH):
        st.image(SHAP_PATH, caption="SHAP feature importance", use_column_width=True)
    else:
        st.warning("SHAP results are not available. Run train_models.py to generate them.")

    st.markdown(
        """
        - **L/G ratio** and **MEA concentration** are generally the strongest drivers.
        - **Absorber temperature** tends to reduce capture efficiency.
        - SHAP helps explain which inputs the model relies on.
        """
    )

with tab4:
    st.markdown('<div class="section-header">Optimisation</div>', unsafe_allow_html=True)
    if os.path.exists(OPT_PATH):
        opt_df = pd.read_csv(OPT_PATH)
        st.dataframe(opt_df, use_container_width=True)
    else:
        st.warning("Optimisation results not found. Run train_models.py first.")

    if os.path.exists(GA_PATH):
        st.image(GA_PATH, caption="Genetic algorithm convergence", use_column_width=True)
    else:
        st.info("GA convergence chart is unavailable until the training script is run.")

st.markdown("---")
st.markdown(
    """
    <div style='text-align:center; color:#6B7280; font-size:0.85rem; padding:10px 0'>
        MEA-based CO₂ capture predictor
    </div>
    """,
    unsafe_allow_html=True,
)
