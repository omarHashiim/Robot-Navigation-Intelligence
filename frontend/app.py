from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="Robot Navigation Intelligence",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
ASSETS_DIR = ROOT_DIR / "assets"

# =========================================================
# WHITE & PURPLE DESIGN SYSTEM
# =========================================================
st.markdown(
    """
    <style>
    :root {
        --purple: #7651C9;
        --purple-dark: #5735A5;
        --purple-light: #A98BEA;
        --lavender: #F1ECFB;
        --lavender-2: #F8F5FE;
        --ink: #29243A;
        --muted: #77718A;
        --border: #E8E1F4;
        --white: #FFFFFF;
    }

    .stApp {
        background: linear-gradient(135deg, #FCFBFF 0%, #F7F4FD 55%, #FFFFFF 100%);
        color: var(--ink);
    }

    [data-testid="stHeader"] {
        background: rgba(255,255,255,0.82);
    }

    [data-testid="stSidebar"] {
    background: linear-gradient(180deg, #FFFFFF 0%, #F3EEFC 100%);
    border-right: 1px solid #E8E1F4;
}

section[data-testid="stSidebar"] {
    display: block !important;
    visibility: visible !important;
    width: 280px !important;
    min-width: 280px !important;
    transform: translateX(0) !important;
}

    [data-testid="stSidebar"] * {
        color: #34294C;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        border-radius: 10px;
        padding: 5px 8px;
    }

    h1, h2, h3 {
        color: #39265F !important;
        letter-spacing: -0.45px;
    }

    p, label, span, div {
        font-family: Inter, "Segoe UI", sans-serif;
    }

    .hero {
        background: linear-gradient(115deg, #6540B5 0%, #8B68D2 58%, #B69AEF 100%);
        padding: 30px 34px;
        border-radius: 22px;
        color: white;
        margin: 4px 0 24px 0;
        box-shadow: 0 12px 30px rgba(105, 72, 174, 0.18);
    }

    .hero h1 {
        color: white !important;
        font-size: 2.05rem;
        margin: 0 0 8px 0;
    }

    .hero p {
        color: #F3ECFF;
        font-size: 1.02rem;
        margin: 0;
    }

    .section-label {
        color: #7651C9;
        font-size: 0.78rem;
        font-weight: 800;
        letter-spacing: 1.7px;
        text-transform: uppercase;
        margin-bottom: 5px;
    }

    .metric-card {
        background: rgba(255,255,255,0.96);
        border: 1px solid #E9E2F5;
        border-radius: 17px;
        padding: 18px 20px;
        min-height: 116px;
        box-shadow: 0 5px 18px rgba(75, 51, 119, 0.055);
    }

    .metric-title {
        color: #817991;
        font-size: 0.82rem;
        font-weight: 650;
        margin-bottom: 9px;
    }

    .metric-value {
        color: #5F3EAA;
        font-size: 1.85rem;
        font-weight: 800;
        line-height: 1.15;
    }

    .metric-note {
        color: #9A91A8;
        font-size: 0.75rem;
        margin-top: 7px;
    }

    .panel {
        background: #FFFFFF;
        border: 1px solid #EAE4F4;
        border-radius: 18px;
        padding: 20px 22px;
        box-shadow: 0 5px 18px rgba(75, 51, 119, 0.045);
        margin-bottom: 16px;
    }

    .pill {
        display: inline-block;
        padding: 6px 12px;
        border-radius: 30px;
        background: #F0EAFB;
        color: #6847B2;
        font-size: 0.78rem;
        font-weight: 750;
        margin: 3px 5px 3px 0;
    }

    .prediction-box {
        background: linear-gradient(135deg, #F5F0FF, #FFFFFF);
        border: 1px solid #DCCEF5;
        border-left: 5px solid #7651C9;
        border-radius: 16px;
        padding: 22px;
        margin: 12px 0;
    }

    .prediction-label {
        color: #837895;
        font-size: 0.82rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .prediction-value {
        color: #5B38A5;
        font-size: 1.65rem;
        font-weight: 850;
        margin-top: 5px;
    }

    div.stButton > button {
        background: linear-gradient(110deg, #6C46BC, #9270D6);
        color: white;
        border: 0;
        border-radius: 11px;
        padding: 0.62rem 1.2rem;
        font-weight: 750;
        box-shadow: 0 5px 13px rgba(105, 72, 174, 0.18);
        transition: 0.2s ease;
    }

    div.stButton > button:hover {
        background: linear-gradient(110deg, #5735A5, #7D5BC5);
        color: white;
        border: 0;
        transform: translateY(-1px);
    }

    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E9E2F5;
        border-radius: 15px;
        padding: 15px 17px;
        box-shadow: 0 4px 14px rgba(75, 51, 119, 0.04);
    }

    [data-testid="stMetricLabel"] {
        color: #817991;
    }

    [data-testid="stMetricValue"] {
        color: #6342AC;
    }

    [data-testid="stProgressBar"] > div > div {
        background: linear-gradient(90deg, #7651C9, #B69AEF);
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #E9E2F5;
        border-radius: 12px;
        overflow: hidden;
    }

    hr {
        border-color: #E9E2F5;
    }

    .footer {
        color: #948BA2;
        text-align: center;
        font-size: 0.78rem;
        padding: 22px 0 8px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# DATA / MODEL HELPERS
# =========================================================
@st.cache_data
def get_dataset():
    from src.data_loader import load_dataset
    return load_dataset()


@st.cache_resource
def get_temporal_model():
    model_path = MODELS_DIR / "gradient_boosting_temporal.joblib"
    scaler_path = MODELS_DIR / "scaler_temporal.joblib"

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path.name}")
    if not scaler_path.exists():
        raise FileNotFoundError(f"Scaler file not found: {scaler_path.name}")

    return joblib.load(model_path), joblib.load(scaler_path)


def metric_card(title, value, note=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">{title}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def hero(title, subtitle, eyebrow="ROBOTICS • MACHINE LEARNING"):
    st.markdown(
        f"""
        <div class="hero">
            <div style="font-size:0.75rem;font-weight:800;letter-spacing:2px;
                        color:#E7DAFF;margin-bottom:10px;">{eyebrow}</div>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_heading(title, subtitle=None):
    st.markdown(f'<div class="section-label">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.caption(subtitle)


def draw_sensor_radar(sensor_values):
    values = np.asarray(sensor_values, dtype=float)
    angles = np.linspace(0, 2 * np.pi, len(values), endpoint=False)
    closed_angles = np.append(angles, angles[0])
    closed_values = np.append(values, values[0])

    fig, ax = plt.subplots(figsize=(6.2, 5.2), subplot_kw={"projection": "polar"})
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FCFAFF")
    ax.plot(closed_angles, closed_values, color="#7651C9", linewidth=2.2)
    ax.fill(closed_angles, closed_values, color="#A98BEA", alpha=0.22)
    ax.scatter(angles, values, color="#7651C9", s=22, zorder=3)
    ax.set_xticks(angles)
    ax.set_xticklabels([f"US{i}" for i in range(1, 25)], fontsize=7, color="#594B72")
    ax.tick_params(axis="y", labelsize=7, colors="#9388A5")
    ax.grid(color="#E8E1F4", linewidth=0.8)
    ax.spines["polar"].set_color("#E8E1F4")
    ax.set_title("24 Ultrasonic Sensor Readings", color="#4E347E", pad=20, fontsize=12, weight="bold")
    plt.tight_layout()
    return fig


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================
with st.sidebar:
    st.markdown(
        """
        <div style="padding:12px 8px 20px 8px;">
            <div style="font-size:2rem;">🤖</div>
            <div style="font-size:1.12rem;font-weight:850;color:#51358D;">
                ROBOT INTELLIGENCE
            </div>
            <div style="font-size:0.72rem;color:#9388A5;letter-spacing:1px;">
                NAVIGATION CONTROL CENTER
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    page = st.radio(
        "WORKSPACE",
        [
            "Overview",
            "Robot Control",
            "Model Comparison",
            "Performance Analytics",
            "Sensor Analysis",
            "About Project",
        ],
        label_visibility="visible",
    )

    st.markdown("---")
    st.markdown(
        """
        <div style="background:#FFFFFF;border:1px solid #E9E2F5;
                    border-radius:13px;padding:13px;">
            <div style="color:#7651C9;font-weight:800;font-size:0.8rem;">
                SYSTEM STATUS
            </div>
            <div style="color:#32845F;font-weight:750;margin-top:7px;">
                ● READY
            </div>
            <div style="color:#9388A5;font-size:0.72rem;margin-top:5px;">
                Temporal model selected
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Robot Navigation Intelligence • 2026")


# =========================================================
# OVERVIEW
# =========================================================
if page == "Overview":
    hero(
        "Robot Navigation Intelligence",
        "Intelligent movement prediction powered by 24 ultrasonic sensors.",
    )

    section_heading("SYSTEM OVERVIEW", "A machine-learning control center for robot movement classification.")
    cols = st.columns(4)
    cards = [
        ("Dataset Samples", "5,456", "UCI sensor observations"),
        ("Ultrasonic Sensors", "24", "Distance input channels"),
        ("Movement Classes", "4", "Navigation commands"),
        ("Best Accuracy", "99.45%", "Chronological test set"),
    ]
    for col, (title, value, note) in zip(cols, cards):
        with col:
            metric_card(title, value, note)

    st.write("")
    left, right = st.columns([1.25, 0.75], gap="large")

    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        section_heading("PROJECT OVERVIEW")
        st.markdown(
            """
            This system analyzes readings from **24 ultrasonic sensors** and
            predicts the robot's next movement using a trained machine-learning
            classifier.

            The prediction task is a **four-class classification problem**.
            The selected model is **Gradient Boosting**, evaluated using a
            chronological 80/20 train-test split.
            """
        )
        st.markdown(
            """
            <span class="pill">24 Sensor Inputs</span>
            <span class="pill">8 Algorithms Evaluated</span>
            <span class="pill">Temporal Evaluation</span>
            <span class="pill">Gradient Boosting</span>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        section_heading("MOVEMENT COMMANDS")
        movement_items = [
            ("↑", "Move Forward"),
            ("↗", "Slight Right Turn"),
            ("→", "Sharp Right Turn"),
            ("↖", "Slight Left Turn"),
        ]
        for symbol, label in movement_items:
            st.markdown(
                f"""
                <div style="display:flex;align-items:center;gap:12px;
                            padding:9px 0;border-bottom:1px solid #F0EBF7;">
                    <div style="width:35px;height:35px;border-radius:10px;
                                background:#F0EAFB;color:#704DBB;
                                display:flex;align-items:center;justify-content:center;
                                font-size:1.25rem;font-weight:800;">{symbol}</div>
                    <div style="font-weight:700;color:#4B3A68;">{label}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="footer">INTELLIGENT ROBOTICS • MACHINE LEARNING • 2026</div>', unsafe_allow_html=True)


# =========================================================
# ROBOT CONTROL
# =========================================================
elif page == "Robot Control":
    hero(
        "Robot Control Center",
        "Choose a real sensor sample and predict the robot's movement.",
        "LIVE SENSOR SAMPLE • AI PREDICTION",
    )

    try:
        data = get_dataset()
        sample_index = st.slider(
            "Select dataset sample",
            min_value=0,
            max_value=len(data) - 1,
            value=0,
        )
        sample = data.iloc[sample_index]
        sensor_values = sample.drop(labels=["target"])

        top1, top2, top3 = st.columns(3)
        with top1:
            metric_card("Selected Sample", f"#{sample_index}", "Dataset row")
        with top2:
            metric_card("Sensor Channels", "24", "Ultrasonic readings")
        with top3:
            metric_card("Actual Label", str(sample["target"]), "Dataset ground truth")

        st.write("")
        sensor_col, radar_col = st.columns([1.05, 0.95], gap="large")

        with sensor_col:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            section_heading("SENSOR DISTANCES", "Individual readings from US1 to US24.")
            sensor_df = pd.DataFrame(
                {"Distance": sensor_values.values},
                index=sensor_values.index,
            )
            st.bar_chart(sensor_df, color="#8B68D2", height=340)
            st.markdown("</div>", unsafe_allow_html=True)

        with radar_col:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            section_heading("SENSOR RADAR", "A polar view of the sensor readings.")
            fig = draw_sensor_radar(sensor_values.values)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
            st.markdown("</div>", unsafe_allow_html=True)

        if st.button("RUN MOVEMENT PREDICTION", use_container_width=True):
            try:
                model, scaler = get_temporal_model()
                input_data = pd.DataFrame(
                    [sensor_values.values],
                    columns=sensor_values.index,
                )
                scaled_input = scaler.transform(input_data)
                prediction = model.predict(scaled_input)[0]
                probabilities = model.predict_proba(scaled_input)[0]
                confidence = float(np.max(probabilities) * 100)
                actual = sample["target"]

                st.markdown("---")
                section_heading("AI PREDICTION RESULT")
                result_col, confidence_col = st.columns([1.15, 0.85], gap="large")

                with result_col:
                    st.markdown(
                        f"""
                        <div class="prediction-box">
                            <div class="prediction-label">Predicted movement</div>
                            <div class="prediction-value">{prediction}</div>
                            <div style="color:#8A8098;font-size:0.82rem;margin-top:8px;">
                                Gradient Boosting • Temporal Model
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                with confidence_col:
                    st.markdown('<div class="panel">', unsafe_allow_html=True)
                    st.metric("Prediction Confidence", f"{confidence:.2f}%")
                    st.progress(min(max(confidence / 100, 0.0), 1.0))
                    st.caption("Model-predicted probability for the selected class; not a guarantee of correctness.")
                    st.markdown("</div>", unsafe_allow_html=True)

                if prediction == actual:
                    st.success(f"Correct prediction — actual dataset label: {actual}")
                else:
                    st.error(f"Prediction differs from dataset label. Actual label: {actual}")

                probability_df = pd.DataFrame(
                    {"Predicted probability (%)": probabilities * 100},
                    index=model.classes_,
                )
                st.markdown("#### Class probability breakdown")
                st.bar_chart(probability_df, color="#A98BEA")
            except Exception as error:
                st.error(f"Prediction could not be completed: {error}")

    except Exception as error:
        st.error(f"Could not load sensor data: {error}")


# =========================================================
# MODEL COMPARISON
# =========================================================
elif page == "Model Comparison":
    hero(
        "Model Comparison",
        "Compare the eight evaluated algorithms using the chronological test set.",
        "MODEL BENCHMARKING",
    )

    file_path = RESULTS_DIR / "temporal_model_comparison.csv"
    if file_path.exists():
        results = pd.read_csv(file_path)
        if "Accuracy" in results.columns:
            results["Accuracy (%)"] = results["Accuracy"] * 100
        if "Macro F1" in results.columns:
            results["Macro F1 (%)"] = results["Macro F1"] * 100

        best = pd.read_csv(file_path).iloc[0]
        c1, c2, c3 = st.columns(3)
        with c1:
            metric_card("Top Algorithm", str(best["Model"]), "Highest-ranked model")
        with c2:
            metric_card("Test Accuracy", f'{best["Accuracy"] * 100:.2f}%', "Chronological holdout")
        with c3:
            metric_card("Macro F1", f'{best["Macro F1"] * 100:.2f}%', "Balanced class performance")

        st.write("")
        section_heading("FULL MODEL RESULTS")
        display_columns = [
            "Model", "Accuracy", "Weighted Precision", "Weighted Recall",
            "Weighted F1", "Macro F1", "Training Time", "Prediction Time"
        ]
        available_columns = [c for c in display_columns if c in results.columns]
        st.dataframe(
            results[available_columns].style.format(
                {c: "{:.4f}" for c in available_columns if c != "Model"}
            ),
            use_container_width=True,
            hide_index=True,
        )

        chart1, chart2 = st.columns(2, gap="large")
        with chart1:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            section_heading("ACCURACY")
            st.bar_chart(results.set_index("Model")["Accuracy"], color="#7651C9")
            st.markdown("</div>", unsafe_allow_html=True)
        with chart2:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            section_heading("MACRO F1")
            st.bar_chart(results.set_index("Model")["Macro F1"], color="#A98BEA")
            st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.warning("Temporal comparison results are not available.")


# =========================================================
# PERFORMANCE ANALYTICS
# =========================================================
elif page == "Performance Analytics":
    hero(
        "Performance Analytics",
        "Visual analysis of model quality, runtime, and dataset distribution.",
        "MODEL PERFORMANCE INSIGHTS",
    )

    charts = [
        ("Accuracy Comparison", "accuracy_comparison.png"),
        ("Macro F1 Comparison", "macro_f1_comparison.png"),
        ("Training Time", "training_time_comparison.png"),
        ("Prediction Time", "prediction_time_comparison.png"),
        ("Movement Distribution", "movement_distribution.png"),
    ]

    for start in range(0, len(charts), 2):
        cols = st.columns(2, gap="large")
        for col, (title, filename) in zip(cols, charts[start:start + 2]):
            with col:
                st.markdown('<div class="panel">', unsafe_allow_html=True)
                section_heading(title.upper())
                image_path = ASSETS_DIR / filename
                if image_path.exists():
                    st.image(str(image_path), use_container_width=True)
                else:
                    st.warning(f"{filename} not found.")
                st.markdown("</div>", unsafe_allow_html=True)


# =========================================================
# SENSOR ANALYSIS
# =========================================================
elif page == "Sensor Analysis":
    hero(
        "Sensor Analytics",
        "Explore the statistical behavior of the robot's 24 ultrasonic sensors.",
        "ULTRASONIC DATA EXPLORER",
    )

    try:
        data = get_dataset()
        sensor_data = data.drop(columns=["target"])
        stats = sensor_data.describe().T.round(2)

        c1, c2, c3 = st.columns(3)
        with c1:
            metric_card("Sensors Analyzed", "24", "US1 to US24")
        with c2:
            metric_card("Total Samples", f"{len(data):,}", "Recorded observations")
        with c3:
            metric_card("Missing Sensor Values", str(int(sensor_data.isna().sum().sum())), "Data quality check")

        st.write("")
        left, right = st.columns([0.85, 1.15], gap="large")

        with left:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            section_heading("SENSOR STATISTICS")
            st.dataframe(stats, use_container_width=True, height=470)
            st.markdown("</div>", unsafe_allow_html=True)

        with right:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            selected_sensor = st.selectbox(
                "Choose a sensor",
                [f"US{i}" for i in range(1, 25)],
            )
            section_heading(f"{selected_sensor} DISTRIBUTION")
            st.line_chart(sensor_data[selected_sensor], color="#7651C9", height=400)
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="panel">', unsafe_allow_html=True)
        section_heading("MOVEMENT CLASS DISTRIBUTION")
        movement_counts = data["target"].value_counts()
        st.bar_chart(movement_counts, color="#A98BEA")
        st.markdown("</div>", unsafe_allow_html=True)

    except Exception as error:
        st.error(f"Sensor analysis could not be loaded: {error}")


# =========================================================
# ABOUT PROJECT
# =========================================================
elif page == "About Project":
    hero(
        "About the Project",
        "An AI and Robotics project for intelligent wall-following robot navigation.",
        "PROJECT INFORMATION",
    )

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        section_heading("PROJECT SPECIFICATION")
        details = [
            ("Project", "Robot Navigation Intelligence System"),
            ("Field", "Artificial Intelligence and Robotics"),
            ("Task", "Multi-class Classification"),
            ("Dataset", "UCI Wall-Following Robot Navigation Data"),
            ("Input", "24 Ultrasonic Sensor Readings"),
            ("Output", "One of Four Movement Commands"),
            ("Best Model", "Gradient Boosting"),
            ("Evaluation", "Chronological 80/20 Train-Test Split"),
        ]
        for key, value in details:
            st.markdown(
                f"""
                <div style="padding:10px 0;border-bottom:1px solid #F0EBF7;">
                    <div style="font-size:0.75rem;color:#9288A1;font-weight:700;">{key}</div>
                    <div style="color:#493767;font-weight:700;margin-top:3px;">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        section_heading("EVALUATED ALGORITHMS")
        algorithms = [
            "Logistic Regression",
            "K-Nearest Neighbors",
            "Support Vector Machine",
            "Decision Tree",
            "Random Forest",
            "Extra Trees",
            "Gradient Boosting",
            "Multi-Layer Perceptron",
        ]
        for number, algorithm in enumerate(algorithms, start=1):
            st.markdown(
                f"""
                <div style="display:flex;align-items:center;gap:12px;
                            padding:9px 0;border-bottom:1px solid #F0EBF7;">
                    <div style="color:#9A83CE;font-weight:850;width:25px;">{number:02d}</div>
                    <div style="color:#493767;font-weight:650;">{algorithm}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    st.success("Developed as an Artificial Intelligence and Robotics machine-learning project.")
    st.info(
        "Evaluation note: the chronological test segment comes from the same dataset recording. "
        "It should not be interpreted as independent validation on a different robot or environment."
    )


st.markdown(
    '<div class="footer">ROBOT NAVIGATION INTELLIGENCE SYSTEM • WHITE & PURPLE EDITION • 2026</div>',
    unsafe_allow_html=True,
)
