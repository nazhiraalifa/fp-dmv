import json
import re
from collections import Counter

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ==========================================
# 1. PAGE CONFIG & CUSTOM CSS
# ==========================================
st.set_page_config(
    page_title="ShieldMail AI | Email Threat Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

CUSTOM_CSS = """
<style>
    /* Global Typography & Background */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .stApp {
        background: radial-gradient(circle at top right, #13203d 0%, #0b1120 45%, #070b14 100%);
        color: #E2E8F0;
    }

    /* Hero Header */
    .hero-box {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.9) 0%, rgba(30, 58, 138, 0.45) 100%);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 16px;
        padding: 1.8rem 2rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(56, 189, 248, 0.15);
        color: #38BDF8;
        border: 1px solid rgba(56, 189, 248, 0.4);
        border-radius: 999px;
        padding: 0.25rem 0.75rem;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 0.6rem;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        margin: 0;
        background: linear-gradient(90deg, #F8FAFC 0%, #38BDF8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-sub {
        color: #94A3B8;
        font-size: 0.95rem;
        margin-top: 0.4rem;
        margin-bottom: 0;
    }

    /* Glassmorphism Cards */
    .glass-card {
        background: rgba(15, 23, 42, 0.65);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 14px;
        padding: 1.25rem;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .glass-card:hover {
        border-color: rgba(56, 189, 248, 0.35);
        transform: translateY(-2px);
    }

    /* Status Cards */
    .status-spam {
        background: linear-gradient(135deg, rgba(127, 29, 29, 0.55) 0%, rgba(239, 68, 68, 0.18) 100%);
        border: 1px solid rgba(239, 68, 68, 0.55);
        border-radius: 14px;
        padding: 1.2rem 1.4rem;
        margin-bottom: 1rem;
    }
    .status-safe {
        background: linear-gradient(135deg, rgba(6, 78, 59, 0.55) 0%, rgba(16, 185, 129, 0.18) 100%);
        border: 1px solid rgba(16, 185, 129, 0.55);
        border-radius: 14px;
        padding: 1.2rem 1.4rem;
        margin-bottom: 1rem;
    }
    .status-title {
        font-size: 1.25rem;
        font-weight: 800;
        margin: 0 0 0.25rem 0;
    }

    /* KPI Cards */
    .kpi-card {
        background: rgba(15, 23, 42, 0.75);
        border: 1px solid rgba(56, 189, 248, 0.2);
        border-radius: 12px;
        padding: 1rem 1.1rem;
        text-align: center;
        transition: all 0.2s ease;
    }
    .kpi-card:hover {
        border-color: #38BDF8;
        transform: translateY(-2px);
    }
    .kpi-label {
        font-size: 0.78rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        font-weight: 600;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 800;
        color: #F8FAFC;
        margin-top: 0.25rem;
    }

    /* Keyword Pills */
    .pill-container {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 0.6rem;
    }
    .kw-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.35);
        color: #E0F2FE;
        padding: 0.3rem 0.7rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 500;
    }
    .kw-count {
        background: rgba(56, 189, 248, 0.3);
        color: #FFFFFF;
        border-radius: 999px;
        padding: 0.05rem 0.45rem;
        font-size: 0.72rem;
        font-weight: 700;
    }

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: rgba(15, 23, 42, 0.6);
        padding: 6px;
        border-radius: 12px;
        border: 1px solid rgba(148, 163, 184, 0.15);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 18px;
        font-weight: 600;
        color: #94A3B8;
    }
    .stTabs [aria-selected="true"] {
        background-color: rgba(56, 189, 248, 0.2) !important;
        color: #38BDF8 !important;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ==========================================
# 2. LOAD ARTIFACTS (CACHED)
# ==========================================
@st.cache_resource
def load_model_and_features():
    model = joblib.load("best_spam_model.pkl")
    feature_names = joblib.load("feature_names.pkl")
    return model, feature_names

@st.cache_data
def load_metrics_and_eda():
    df_comp = pd.read_csv("model_comparison.csv")
    with open("eda_summary.json", "r") as f:
        eda = json.load(f)
    return df_comp, eda

try:
    model, feature_names = load_model_and_features()
    df_comp, eda_data = load_metrics_and_eda()
    feature_set = set(feature_names)
    best_row = df_comp.iloc[0]
except Exception as e:
    st.error(f"Gagal memuat artefak model/data. Pastikan semua file (.pkl, .csv, .json) berada di root folder.\n\nDetail: {e}")
    st.stop()

# ==========================================
# 3. HELPER FUNCTIONS & DEMO DATA
# ==========================================
DEMO_EMAILS = {
    "💊 Spam Farmasi": (
        "Subject: Cheap meds online! Save up to 80% today\n\n"
        "Get discount prescription pills, viagra, cialis, and pain relief medication "
        "delivered fast and discreetly to your door. No doctor visit required. "
        "Click our special online pharmacy link now to claim your free bonus offer!"
    ),
    "🎣 Spam Software / Phishing": (
        "Subject: URGENT: Free software upgrade & account verification\n\n"
        "Dear user, your account has been selected for a free download of Windows XP "
        "and Adobe software worth $500. Click the link below immediately to verify "
        "your password and claim your prize before your account is suspended."
    ),
    "✅ Email Normal (Ham)": (
        "Subject: Weekly project meeting and Q3 report update\n\n"
        "Hi team,\n\n"
        "Please find attached the updated schedule for Thursday's meeting at 10 AM. "
        "Let me know if you have any feedback on the quarterly data analysis report "
        "before we send the final version to the manager. Thanks!"
    )
}

def vectorize_email(text: str, vocab_list: list):
    tokens = re.findall(r"\b[a-zA-Z]+\b", text.lower())
    counts = Counter(tokens)
    matched = {w: counts[w] for w in counts if w in feature_set}
    vector = np.array([[counts.get(w, 0) for w in vocab_list]], dtype=np.float64)
    return pd.DataFrame(vector, columns=vocab_list), matched, len(tokens)

def create_gauge_chart(prob_pct: float, threshold_pct: float):
    bar_color = "#EF4444" if prob_pct >= threshold_pct else "#10B981"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob_pct,
        number={"suffix": "%", "font": {"size": 40, "color": "#F8FAFC", "family": "Inter"}},
        title={"text": "Spam Risk Score", "font": {"size": 15, "color": "#94A3B8"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#475569"},
            "bar": {"color": bar_color, "thickness": 0.75},
            "bgcolor": "rgba(15, 23, 42, 0.8)",
            "borderwidth": 1,
            "bordercolor": "rgba(148, 163, 184, 0.25)",
            "steps": [
                {"range": [0, threshold_pct], "color": "rgba(16, 185, 129, 0.12)"},
                {"range": [threshold_pct, 100], "color": "rgba(239, 68, 68, 0.15)"}
            ],
            "threshold": {
                "line": {"color": "#38BDF8", "width": 3},
                "thickness": 0.85,
                "value": threshold_pct
            }
        }
    ))
    fig.update_layout(
        height=260,
        margin=dict(l=20, r=20, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#E2E8F0"}
    )
    return fig

# Init Session State
if "email_input" not in st.session_state:
    st.session_state.email_input = ""
if "auto_scan" not in st.session_state:
    st.session_state.auto_scan = False

# ==========================================
# 4. SIDEBAR
# ==========================================
with st.sidebar:
    st.markdown("### 🛡️ ShieldMail Control")
    st.caption("Email Threat Intelligence & Spam Classifier")
    st.divider()

    st.markdown("#### ⚙️ Sensitivitas Deteksi")
    threshold = st.slider(
        "Spam Probability Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Semakin rendah threshold, semakin ketat filter dalam menandai email sebagai SPAM."
    )
    st.caption(f"Email dengan skor **≥ {int(threshold * 100)}%** ditandai sebagai **SPAM**.")
    st.divider()

    st.markdown("#### ⚡ Uji Cepat (Quick Demo)")
    for label, sample_text in DEMO_EMAILS.items():
        if st.button(label, use_container_width=True):
            st.session_state.email_input = sample_text
            st.session_state.auto_scan = True
            st.rerun()

    st.divider()
    st.markdown("#### 🧠 Model Aktif")
    st.markdown(
        f"""
        <div class="glass-card" style="padding: 0.9rem;">
            <div style="font-size: 0.78rem; color: #94A3B8;">Best Classifier</div>
            <div style="font-size: 1rem; font-weight: 700; color: #38BDF8; margin-bottom: 0.5rem;">
                {best_row['Model']}
            </div>
            <div style="font-size: 0.8rem; color: #CBD5E1;">
                • Pipeline: TF-IDF + Chi2 (2.500 fitur)<br>
                • F1-Score: <b>{best_row['F1-Score']*100:.2f}%</b><br>
                • ROC-AUC: <b>{best_row['ROC-AUC']*100:.2f}%</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

# ==========================================
# 5. HERO HEADER
# ==========================================
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-badge">Threat Intelligence Dashboard • DMV Final Project</div>
        <h1 class="hero-title">ShieldMail AI — Email Spam Detection</h1>
        <p class="hero-sub">
            Deteksi ancaman email spam berbasis <b>Bag-of-Words (3.000 fitur)</b>, <b>TF-IDF</b>, dan seleksi fitur <b>Chi-Square</b> secara real-time.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

# ==========================================
# 6. TABS NAVIGATION
# ==========================================
tab1, tab2, tab3 = st.tabs([
    "🔍 Live Email Scanner",
    "📊 Model Performance & Evaluation",
    "📈 Exploratory Data Analysis (EDA)"
])

# ------------------------------------------
# TAB 1: LIVE EMAIL SCANNER
# ------------------------------------------
with tab1:
    col_left, col_right = st.columns([1.15, 1], gap="large")

    with col_left:
        st.markdown("#### ✉️ Input Teks Email (Bahasa Inggris)")
        email_text = st.text_area(
            label="Paste isi atau subjek email di bawah ini:",
            value=st.session_state.email_input,
            height=290,
            placeholder="Contoh: Congratulations! Click here to claim your free discount offer...",
            label_visibility="collapsed"
        )
        st.session_state.email_input = email_text

        btn_col1, btn_col2 = st.columns([2, 1])
        with btn_col1:
            scan_clicked = st.button("🚀 Scan Email Sekarang", type="primary", use_container_width=True)
        with btn_col2:
            if st.button("🗑️ Clear", use_container_width=True):
                st.session_state.email_input = ""
                st.session_state.auto_scan = False
                st.rerun()

    with col_right:
        st.markdown("#### 🛡️ Hasil Analisis Real-Time")
        should_analyze = scan_clicked or st.session_state.auto_scan

        if should_analyze and email_text.strip():
            st.session_state.auto_scan = False
            X_input, matched_words, total_tokens = vectorize_email(email_text, feature_names)
            prob_spam = float(model.predict_proba(X_input)[0][1])
            prob_pct = round(prob_spam * 100, 2)
            threshold_pct = round(threshold * 100, 2)
            is_spam = prob_spam >= threshold

            # Peringatan jika kata bahasa Inggris yang dikenali terlalu sedikit
            if len(matched_words) < 3:
                st.warning(
                    f"⚠️ Hanya **{len(matched_words)} kata** yang cocok dengan kamus 3.000 fitur bahasa Inggris model. "
                    "Masukkan teks email berbahasa Inggris yang lebih lengkap untuk akurasi optimal."
                )

            # Status Card
            if is_spam:
                st.markdown(
                    f"""
                    <div class="status-spam">
                        <div class="status-title" style="color: #FCA5A5;">🚨 TERDETEKSI SPAM / BERISIKO</div>
                        <div style="font-size: 0.9rem; color: #FEE2E2;">
                            Probabilitas spam <b>{prob_pct}%</b> melebihi batas sensitivitas ({threshold_pct}%).
                            Hindari mengklik tautan atau membalas pengirim ini.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f"""
                    <div class="status-safe">
                        <div class="status-title" style="color: #6EE7B7;">✅ EMAIL AMAN (HAM / NON-SPAM)</div>
                        <div style="font-size: 0.9rem; color: #D1FAE5;">
                            Probabilitas spam <b>{prob_pct}%</b> berada di bawah batas sensitivitas ({threshold_pct}%).
                            Tidak ditemukan indikasi kuat spam.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            # Plotly Gauge Chart
            st.plotly_chart(
                create_gauge_chart(prob_pct, threshold_pct),
                use_container_width=True,
                config={"displayModeBar": False}
            )

            # Keyword Pills
            st.markdown(f"**Kata Dikenali Kamus Model ({len(matched_words)} unik dari {total_tokens} kata):**")
            if matched_words:
                sorted_kw = sorted(matched_words.items(), key=lambda x: x[1], reverse=True)[:20]
                pills_html = "".join(
                    f'<span class="kw-pill">{word} <span class="kw-count">{cnt}</span></span>'
                    for word, cnt in sorted_kw
                )
                st.markdown(f'<div class="pill-container">{pills_html}</div>', unsafe_allow_html=True)
            else:
                st.caption("Tidak ada kata yang cocok dengan kamus fitur model.")
        else:
            st.markdown(
                """
                <div class="glass-card" style="text-align: center; padding: 3rem 1.5rem; color: #94A3B8;">
                    <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">📡</div>
                    <div style="font-size: 1.05rem; font-weight: 600; color: #E2E8F0;">Menunggu Input Email</div>
                    <p style="font-size: 0.88rem; margin-top: 0.4rem;">
                        Tempel teks email di sebelah kiri lalu klik <b>Scan Email Sekarang</b>, atau pilih salah satu tombol <b>Uji Cepat</b> di sidebar.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

# ------------------------------------------
# TAB 2: MODEL PERFORMANCE & EVALUATION
# ------------------------------------------
with tab2:
    st.markdown(f"#### 🏆 Performa Model Terbaik: `{best_row['Model']}`")

    # KPI Cards
    kpi_cols = st.columns(5)
    metrics_list = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    for col, m in zip(kpi_cols, metrics_list):
        with col:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">{m}</div>
                    <div class="kpi-value">{best_row[m]*100:.2f}%</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # Tabel Perbandingan dengan Progress Bar
    st.markdown("#### 📋 Tabel Perbandingan Algoritma")
    st.dataframe(
        df_comp[["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]],
        use_container_width=True,
        hide_index=True,
        column_config={
            "Model": st.column_config.TextColumn("Algoritma", width="medium"),
            "Accuracy": st.column_config.ProgressColumn("Accuracy", min_value=0, max_value=1, format="%.4f"),
            "Precision": st.column_config.ProgressColumn("Precision", min_value=0, max_value=1, format="%.4f"),
            "Recall": st.column_config.ProgressColumn("Recall", min_value=0, max_value=1, format="%.4f"),
            "F1-Score": st.column_config.ProgressColumn("F1-Score", min_value=0, max_value=1, format="%.4f"),
            "ROC-AUC": st.column_config.ProgressColumn("ROC-AUC", min_value=0, max_value=1, format="%.4f"),
        }
    )

    st.markdown("<br>", unsafe_allow_html=True)
    chart_col1, chart_col2 = st.columns([1.3, 1], gap="large")

    # Plotly Grouped Bar Chart
    with chart_col1:
        st.markdown("#### 📊 Perbandingan Metrik Antar Model")
        df_melt = df_comp.melt(
            id_vars="Model",
            value_vars=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
            var_name="Metric",
            value_name="Score"
        )
        fig_bar = px.bar(
            df_melt,
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            color_discrete_sequence=["#38BDF8", "#818CF8", "#10B981", "#F59E0B", "#EC4899"],
            text_auto=".3f"
        )
        fig_bar.update_layout(
            yaxis=dict(range=[0.75, 1.02], title="Score"),
            xaxis_title="",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15, 23, 42, 0.4)",
            font=dict(color="#E2E8F0"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=10, r=10, t=40, b=10)
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # Plotly Confusion Matrix Heatmap
    with chart_col2:
        st.markdown("#### 🧩 Confusion Matrix")
        selected_model = st.selectbox("Pilih Model:", df_comp["Model"].tolist())
        row_sel = df_comp[df_comp["Model"] == selected_model].iloc[0]
        cm_matrix = [
            [int(row_sel["TN"]), int(row_sel["FP"])],
            [int(row_sel["FN"]), int(row_sel["TP"])]
        ]

        fig_cm = px.imshow(
            cm_matrix,
            text_auto=True,
            x=["Pred: Ham (0)", "Pred: Spam (1)"],
            y=["Actual: Ham (0)", "Actual: Spam (1)"],
            color_continuous_scale="Blues",
            aspect="auto"
        )
        fig_cm.update_traces(textfont_size=18)
        fig_cm.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E2E8F0"),
            coloraxis_showscale=False,
            margin=dict(l=10, r=10, t=20, b=10),
            height=340
        )
        st.plotly_chart(fig_cm, use_container_width=True)

# ------------------------------------------
# TAB 3: EXPLORATORY DATA ANALYSIS (EDA)
# ------------------------------------------
with tab3:
    # Summary KPI Row
    c1, c2, c3, c4 = st.columns(4)
    eda_kpis = [
        ("Total Email Bersih", f"{eda_data['total_emails']:,}"),
        ("Jumlah Fitur Kata", f"{eda_data['total_features']:,}"),
        ("Rata-rata Kata (Ham)", f"{eda_data['avg_word_count']['Ham (Non-Spam)']:.1f}"),
        ("Rata-rata Kata (Spam)", f"{eda_data['avg_word_count']['Spam']:.1f}")
    ]
    for col, (lbl, val) in zip([c1, c2, c3, c4], eda_kpis):
        with col:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">{lbl}</div>
                    <div class="kpi-value">{val}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown("<br>", unsafe_allow_html=True)
    eda_col1, eda_col2 = st.columns([1, 1.35], gap="large")

    # Donut Chart Proporsi Kelas
    with eda_col1:
        st.markdown("#### 🍩 Proporsi Email Ham vs Spam")
        dist = eda_data["class_distribution"]
        fig_donut = go.Figure(data=[go.Pie(
            labels=list(dist.keys()),
            values=list(dist.values()),
            hole=0.58,
            marker=dict(colors=["#10B981", "#EF4444"], line=dict(color="#0B1120", width=2)),
            textinfo="percent+label",
            textfont=dict(size=13, color="#F8FAFC")
        )])
        fig_donut.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E2E8F0"),
            showlegend=False,
            margin=dict(l=10, r=10, t=20, b=20),
            height=400
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    # Horizontal Bar Chart Top 15 Kata
    with eda_col2:
        st.markdown("#### 🔤 Top 15 Kata Dominan")
        word_view = st.radio(
            "Pilih Kategori Email:",
            ["Spam", "Ham (Non-Spam)"],
            horizontal=True,
            label_visibility="collapsed"
        )

        if word_view == "Spam":
            df_words = pd.DataFrame(eda_data["top_spam_words"][:15])
            bar_color = "#EF4444"
        else:
            df_words = pd.DataFrame(eda_data["top_ham_words"][:15])
            bar_color = "#10B981"

        df_words = df_words.sort_values(by="count", ascending=True)
        fig_words = px.bar(
            df_words,
            x="count",
            y="word",
            orientation="h",
            text_auto=True,
            color_discrete_sequence=[bar_color]
        )
        fig_words.update_layout(
            xaxis_title="Total Kemunculan",
            yaxis_title="",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15, 23, 42, 0.4)",
            font=dict(color="#E2E8F0"),
            margin=dict(l=10, r=20, t=10, b=10),
            height=380
        )
        st.plotly_chart(fig_words, use_container_width=True)
