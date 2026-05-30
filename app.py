"""
app.py -- MuleDetect: Intelligent Mule Account Alert System
===========================================================
Streamlit dashboard for bank staff to flag potential mule accounts.

Features:
 - 16 numeric inputs + 2 dropdown selectors (F3889, F3891)
 - XGBoost prediction with SHAP explainability
 - Green / red verdict banner + probability gauge

Prerequisites:
    python train_model.py   (generates the four .pkl artifacts)
    python -m streamlit run app.py
"""

from __future__ import annotations

import warnings
import matplotlib
matplotlib.use("Agg")   # headless backend -- must come before pyplot import
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import streamlit as st
import joblib

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# CANONICAL LISTS -- must match train_model.py exactly
# ──────────────────────────────────────────────────────────────────────────────
FEATURE_NAMES: list[str] = [
    "F115",  "F321",  "F527",  "F531",  "F670",  "F1692",
    "F2082", "F2122", "F2582", "F2678", "F2737", "F2956",
    "F3043", "F3836", "F3887", "F3889", "F3891", "F3894",
]
NUMERIC_FEATURES: list[str] = [f for f in FEATURE_NAMES if f not in ("F3889", "F3891")]
CAT_FEATURES: list[str] = ["F3889", "F3891"]
CAT_OPTIONS: dict[str, list[str]] = {
    "F3889": ["G365D", "L365D", "L180D", "L90D", "L31D", "L14D", "L7D"],
    "F3891": ["selfemployed", "student", "salaried", "agriculture",
               "housewife", "retired", "others"],
}

# ──────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MuleDetect -- AI Fraud Alert System",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.header-banner {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
    border-radius: 12px; padding: 28px 36px; margin-bottom: 24px; color: white;
}
.header-banner h1 { margin: 0; font-size: 2rem; font-weight: 700; }
.header-banner p  { margin: 6px 0 0; opacity: 0.75; font-size: 0.95rem; }

.verdict-legit {
    background: linear-gradient(135deg, #1a472a, #2d6a4f);
    border-left: 6px solid #52b788; border-radius: 10px;
    padding: 22px 28px; color: white; font-size: 1.35rem;
    font-weight: 600; margin-bottom: 20px;
}
.verdict-fraud {
    background: linear-gradient(135deg, #6b1a1a, #9b2335);
    border-left: 6px solid #ff6b6b; border-radius: 10px;
    padding: 22px 28px; color: white; font-size: 1.35rem;
    font-weight: 600; margin-bottom: 20px;
}
hr.custom { border: none; border-top: 1px solid #2e3d52; margin: 24px 0; }
.shap-header { font-size: 1.05rem; font-weight: 600; color: #c8d8e8; margin-bottom: 8px; }
section[data-testid="stSidebar"] { background-color: #0d1b2a; }
section[data-testid="stSidebar"] label { color: #a8c0d6 !important; }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# ARTIFACT LOADER
# ──────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    """Load all .pkl artifacts once per session. Stops gracefully on failure."""
    try:
        model         = joblib.load("model.pkl")
        imputer       = joblib.load("imputer.pkl")
        scaler        = joblib.load("scaler.pkl")
        encoder       = joblib.load("encoder.pkl")
        feature_names = joblib.load("feature_names.pkl")
        return model, imputer, scaler, encoder, feature_names
    except FileNotFoundError:
        st.error(
            "**Model artifacts not found.**\n\n"
            "Run `python train_model.py` first to generate the `.pkl` files."
        )
        st.stop()
    except Exception:
        st.error("**Failed to load model artifacts.** Check that all `.pkl` files are present.")
        st.stop()


# ──────────────────────────────────────────────────────────────────────────────
# INFERENCE
# ──────────────────────────────────────────────────────────────────────────────
def run_inference(model, imputer, scaler, encoder, input_values: dict) -> tuple:
    """
    Full preprocessing + prediction for a single account.

    Steps:
        1. Encode F3889, F3891 with OrdinalEncoder
        2. Assemble into canonical FEATURE_NAMES order
        3. Impute -> Scale
        4. predict / predict_proba

    Returns (prediction: int, fraud_prob: float, X_scaled: ndarray shape (1,18))
    """
    # Build a one-row DataFrame in FEATURE_NAMES order
    row_df = pd.DataFrame([input_values], columns=FEATURE_NAMES)

    # Encode categorical columns
    cat_encoded = encoder.transform(row_df[CAT_FEATURES])  # shape (1, 2)

    # Assemble all 18 features in canonical order
    X_raw = np.empty((1, len(FEATURE_NAMES)), dtype=float)
    cat_idx = 0
    for i, col in enumerate(FEATURE_NAMES):
        if col in CAT_FEATURES:
            X_raw[0, i] = cat_encoded[0, cat_idx]
            cat_idx += 1
        else:
            X_raw[0, i] = float(input_values[col])

    X_imp    = imputer.transform(X_raw)
    X_scaled = scaler.transform(X_imp)

    pred       = int(model.predict(X_scaled)[0])
    fraud_prob = float(model.predict_proba(X_scaled)[0, 1])
    return pred, fraud_prob, X_scaled


# ──────────────────────────────────────────────────────────────────────────────
# SHAP EXPLAINABILITY
# ──────────────────────────────────────────────────────────────────────────────
def get_shap_values(model, X_scaled: np.ndarray) -> np.ndarray | None:
    """Compute SHAP values for one sample. Returns None on failure."""
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        vals = explainer.shap_values(X_scaled)
        if isinstance(vals, list):
            return np.array(vals[1]).flatten()
        return np.array(vals).flatten()
    except Exception:
        return None


def plot_top5(shap_vals, feature_names, model, fraud_prob) -> tuple:
    """
    Horizontal bar chart of Top-5 features.
    Falls back to global feature_importances_ when SHAP is unavailable.
    Returns (fig, caption_string).
    """
    fig, ax = plt.subplots(figsize=(7, 3.4))
    fig.patch.set_facecolor("#111e2d")
    ax.set_facecolor("#111e2d")

    use_shap = shap_vals is not None
    imps     = shap_vals if use_shap else model.feature_importances_
    label    = "SHAP Values (Impact on Fraud Score)" if use_shap else "Feature Importances (Global)"

    abs_imp  = np.abs(imps)
    top5_idx = np.argsort(abs_imp)[::-1][:5][::-1]
    top5_v   = imps[top5_idx]
    top5_f   = [feature_names[i] for i in top5_idx]

    colours  = (["#ff6b6b" if v > 0 else "#52b788" for v in top5_v]
                if use_shap else ["#4dabf7"] * 5)
    bars = ax.barh(top5_f, top5_v, color=colours, edgecolor="none", height=0.55)

    scale = max(abs(top5_v)) if max(abs(top5_v)) > 0 else 1
    for bar, val in zip(bars, top5_v):
        ax.text(
            val + (scale * 0.02 if val >= 0 else -scale * 0.02),
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.4f}" if use_shap else f"{val:.4f}",
            va="center", ha="left" if val >= 0 else "right",
            color="white", fontsize=8, fontfamily="monospace",
        )

    ax.axvline(0, color="#445566", linewidth=0.8)
    ax.set_title(label, color="#a8c0d6", fontsize=9, pad=8)
    ax.tick_params(colors="#a8c0d6", labelsize=8)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.spines["left"].set_color("#2e3d52")
    if use_shap:
        ax.set_xlabel("Lowers fraud risk  |  Raises fraud risk", color="#667788", fontsize=7.5)
        ax.legend(
            handles=[
                mpatches.Patch(color="#ff6b6b", label="Pushes toward fraud"),
                mpatches.Patch(color="#52b788", label="Pushes toward legitimate"),
            ],
            fontsize=7.5, facecolor="#1e2a38", edgecolor="#2e3d52",
            labelcolor="white", loc="lower right",
        )
    plt.tight_layout()

    top_feat  = top5_f[-1]
    direction = "increasing" if top5_v[-1] > 0 else "decreasing"
    verdict   = "flagged as suspicious" if fraud_prob >= 0.5 else "classified as legitimate"
    caption   = (
        f"**{top_feat}** had the strongest influence -- "
        f"{direction} the fraud score. "
        f"Account was {verdict} with {fraud_prob:.1%} fraud probability."
    )
    return fig, caption


# ──────────────────────────────────────────────────────────────────────────────
# MAIN APP
# ──────────────────────────────────────────────────────────────────────────────
def main() -> None:
    model, imputer, scaler, encoder, feature_names = load_artifacts()

    # ── Header ───────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="header-banner">
        <h1>🏦 MuleDetect -- AI Fraud Alert System</h1>
        <p>XGBoost + SHAP · Real-time Mule Account Detection</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Sidebar inputs ────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("## 📋 Account Features")
        st.caption("Enter the 18 transaction-behaviour metrics for the account.")
        st.markdown("---")

        input_values: dict = {}

        for feat in feature_names:
            if feat in CAT_FEATURES:
                # Categorical: show a dropdown
                input_values[feat] = st.selectbox(
                    label=feat,
                    options=CAT_OPTIONS[feat],
                    key=f"input_{feat}",
                    help=f"Category field: {feat}",
                )
            else:
                # Numeric: number input
                input_values[feat] = st.number_input(
                    label=feat,
                    value=0.0,
                    format="%.4f",
                    step=0.01,
                    key=f"input_{feat}",
                    help=f"Numeric field: {feat}",
                )

        st.markdown("---")
        analyse = st.button(
            "🔍  Run Fraud Analysis",
            type="primary",
            use_container_width=True,
        )

    # ── Welcome state ─────────────────────────────────────────────────────────
    if not analyse:
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.info(
                "👈 **Enter account values in the sidebar** and click "
                "**'Run Fraud Analysis'** to get the AI risk assessment.",
                icon="ℹ️",
            )
            st.markdown("""
**How it works:**
1. Enter the 18 feature values for the account under review
2. The model applies encoding → imputation → scaling automatically
3. XGBoost classifies: **Legitimate** or **Potential Mule Account**
4. SHAP explains *which features* drove the decision

> *Trained on 9,082 real accounts with `scale_pos_weight=110` to handle 0.89% fraud rate.*
            """)
        return

    # ── Inference ─────────────────────────────────────────────────────────────
    with st.spinner("Analysing account..."):
        try:
            pred, fraud_prob, X_scaled = run_inference(
                model, imputer, scaler, encoder, input_values
            )
        except Exception as exc:
            st.error(f"Inference failed: {exc}")
            return

    # ── Verdict banner ────────────────────────────────────────────────────────
    if pred == 0:
        st.markdown(
            '<div class="verdict-legit">✅ &nbsp; Status: <strong>Legitimate Account</strong></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="verdict-fraud">🚨 &nbsp; Status: <strong>Suspicious — Potential Mule Account</strong></div>',
            unsafe_allow_html=True,
        )

    # ── Metrics ───────────────────────────────────────────────────────────────
    c1, c2, c3 = st.columns(3)
    c1.metric("Fraud Probability", f"{fraud_prob:.2%}",
              delta="HIGH RISK" if fraud_prob >= 0.5 else "LOW RISK",
              delta_color="inverse")
    c2.metric("Prediction", "🚨 Mule" if pred == 1 else "✅ Legitimate")
    c3.metric("Decision Threshold", "50%",
              help="Accounts >= 50% fraud probability are flagged.")

    risk_label = "HIGH" if fraud_prob >= 0.75 else "MEDIUM" if fraud_prob >= 0.5 else "LOW"
    st.markdown(f"**Fraud Probability:** `{fraud_prob:.2%}`")
    st.progress(min(int(fraud_prob * 100), 100), text=f"Risk Level: {risk_label}")

    # ── SHAP ─────────────────────────────────────────────────────────────────
    st.markdown('<hr class="custom">', unsafe_allow_html=True)
    st.markdown('<div class="shap-header">🔬 Top 5 Feature Contributions</div>',
                unsafe_allow_html=True)

    with st.spinner("Computing SHAP values..."):
        shap_vals = get_shap_values(model, X_scaled)

    fig, caption = plot_top5(shap_vals, feature_names, model, fraud_prob)

    col_chart, col_explain = st.columns([3, 2])
    with col_chart:
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    with col_explain:
        st.markdown("#### 💡 Why this result?")
        st.markdown(caption)
        if shap_vals is None:
            st.warning("SHAP unavailable -- showing global importances.", icon="⚠️")
        st.markdown("---")
        risk_str = ("🔴 **HIGH**"   if fraud_prob >= 0.75 else
                    "🟠 **MEDIUM**" if fraud_prob >= 0.50 else
                    "🟡 **ELEVATED**" if fraud_prob >= 0.25 else
                    "🟢 **LOW**")
        st.markdown(f"**Risk Level:** {risk_str}")
        action = ("Escalate to fraud team immediately." if fraud_prob >= 0.75 else
                  "Flag for manual review." if fraud_prob >= 0.50 else
                  "Monitor -- no immediate action." if fraud_prob >= 0.25 else
                  "No action required.")
        st.markdown(f"**Recommended Action:** {action}")

    # ── Raw values (collapsible) ──────────────────────────────────────────────
    with st.expander("🔍 View submitted input values"):
        st.dataframe(
            pd.DataFrame([input_values], columns=feature_names).T.rename(columns={0: "Value"}),
            use_container_width=True,
        )

    st.markdown(
        '<div style="margin-top:40px;text-align:center;color:#445566;font-size:0.8rem;">'
        'MuleDetect · XGBoost + SHAP · IIT Hyderabad Hackathon · RANDOM_STATE=42'
        '</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
