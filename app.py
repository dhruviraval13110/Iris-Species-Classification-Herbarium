import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

# Page Config
st.set_page_config(page_title="The Iris Herbarium — Botanical Field Index", page_icon="🌿", layout="wide")

# Editorial Herbarium & Field Journal CSS (Warm Cream, Forest Green & Serif Typography)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,600;0,700;1,400&family=DM+Sans:wght@400;500;700&family=JetBrains+Mono:wght@400;600&display=swap');

    .stApp {
        background-color: #F6F3EB;
        color: #1E2421;
        font-family: 'DM Sans', sans-serif;
    }

    .block-container {
        padding-top: 2rem !important;
        padding-bottom: 2rem !important;
        max-width: 1280px;
    }

    h1, h2, h3, .serif-heading {
        font-family: 'Playfair Display', serif !important;
        color: #143627 !important;
        letter-spacing: -0.3px;
    }

    /* Sidebar - Archival Index Drawer */
    [data-testid="stSidebar"] {
        background-color: #EBE6D8;
        border-right: 1px solid #D4CCB8;
    }
    [data-testid="stSidebar"] * {
        color: #1E2421 !important;
    }

    /* Herbarium Specimen Sheet Card */
    .herbarium-card {
        background-color: #FCFBF7;
        border: 1px solid #D5CEBC;
        border-radius: 4px;
        padding: 24px;
        box-shadow: 4px 4px 0px #DFD8C8;
        height: 390px;
        position: relative;
    }

    .archival-tag {
        font-family: 'JetBrains Mono', monospace;
        font-size: 11px;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        color: #7A7262;
        border-bottom: 1px solid #E5DEC9;
        padding-bottom: 6px;
        margin-bottom: 14px;
        display: flex;
        justify-content: space-between;
    }

    .species-title {
        font-family: 'Playfair Display', serif;
        font-style: italic;
        font-size: 30px;
        font-weight: 700;
        color: #143627;
        margin: 4px 0 8px 0;
    }

    .field-note {
        background-color: #F2EFE6;
        border-left: 3px solid #C85A32;
        padding: 10px 14px;
        font-size: 13px;
        color: #3B423E;
        margin-top: 14px;
        line-height: 1.5;
    }

    .algo-row {
        border-bottom: 1px dashed #D5CEBC;
        padding: 11px 0;
    }
    .algo-row:last-child {
        border-bottom: none;
    }

    .pill-badge {
        font-family: 'JetBrains Mono', monospace;
        font-size: 11px;
        background-color: #143627;
        color: #F6F3EB !important;
        padding: 3px 9px;
        border-radius: 2px;
    }
</style>
""", unsafe_allow_html=True)

# Load & Train Models (50% Train / 100% Evaluation)
@st.cache_resource
def load_and_train():
    df = pd.read_csv("Iris.csv")
    le = LabelEncoder()
    df['Target'] = le.fit_transform(df['Species'])
    X = df.drop(['Id', 'Species', 'Target'], axis=1)
    y = df['Target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=42)
    
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000).fit(X_train, y_train),
        "K-Nearest Neighbours": KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train),
        "Naive Bayes": GaussianNB().fit(X_train, y_train)
    }
    return df, le, X, y, models

df, le, X, y, models = load_and_train()

# Sidebar Controls
st.sidebar.markdown("### 📐 Caliper Measurements")
st.sidebar.caption("Record physical specimen dimensions in centimeters (cm).")

sl = st.sidebar.slider("Sepal Length (cm)", 4.0, 8.0, 5.8, 0.1)
sw = st.sidebar.slider("Sepal Width (cm)", 2.0, 4.5, 3.0, 0.1)
pl = st.sidebar.slider("Petal Length (cm)", 1.0, 7.0, 4.3, 0.1)
pw = st.sidebar.slider("Petal Width (cm)", 0.1, 2.5, 1.3, 0.1)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🗂️ Herbarium Reference Samples")
preset = st.sidebar.radio(
    "Select a pressed specimen to inspect:",
    ["Custom Measurement", "Specimen #01 (Setosa)", "Specimen #58 (Versicolor)", "Specimen #119 (Virginica)"]
)

if preset == "Specimen #01 (Setosa)":
    sl, sw, pl, pw = 5.1, 3.5, 1.4, 0.2
elif preset == "Specimen #58 (Versicolor)":
    sl, sw, pl, pw = 5.9, 3.0, 4.2, 1.5
elif preset == "Specimen #119 (Virginica)":
    sl, sw, pl, pw = 7.7, 2.6, 6.9, 2.3

# Editorial Masthead Header
st.markdown("""
<div style="border-bottom: 2px solid #143627; padding-bottom: 12px; margin-bottom: 22px; display: flex; justify-content: space-between; align-items: flex-end;">
    <div>
        <span style="font-family: 'JetBrains Mono', monospace; font-size: 11px; color: #C85A32; letter-spacing: 2px;">BOTANICAL RESEARCH ARCHIVE • EST. 1936</span>
        <h1 style="margin: 2px 0 0 0; font-size: 34px;">The Iris Herbarium & Classification Index</h1>
    </div>
    <div style="text-align: right; font-family: 'JetBrains Mono', monospace; font-size: 11px; color: #5C635F;">
        SPLIT PROTOCOL: 50% TRAIN / 100% EVAL<br>
        DATASET: R.A. FISHER (N = 150)
    </div>
</div>
""", unsafe_allow_html=True)

# Inference
input_df = pd.DataFrame([[sl, sw, pl, pw]], columns=X.columns)
preds = {}
probs = {}
for name, model in models.items():
    p_idx = model.predict(input_df)[0]
    preds[name] = le.inverse_transform([p_idx])[0]
    probs[name] = np.max(model.predict_proba(input_df)) * 100

final_species = max(set(preds.values()), key=list(preds.values()).count)

# Botanical Metadata Dictionary
botanical_info = {
    "Iris-setosa": {
        "common": "Bristle-Pointed Iris",
        "accent": "#2B6CB0",
        "petal_fill": "#A3BFFA",
        "habitat": "Found across cool Arctic regions, Alaska, and northern coastal meadows. Characterized by diminutive petals and broad, sturdy sepals."
    },
    "Iris-versicolor": {
        "common": "Harlequin Blue Flag",
        "accent": "#805AD5",
        "petal_fill": "#D6BCFA",
        "habitat": "Native to eastern North American wetlands and sedge meadows. Displays balanced petal-to-sepal proportions with distinct veining."
    },
    "Iris-virginica": {
        "common": "Great Blue Flag",
        "accent": "#C85A32",
        "petal_fill": "#FBD38D",
        "habitat": "Thrives in southern coastal marshes and tidal swamps. Easily distinguished by its commanding height and elongated, wide petals."
    }
}
info = botanical_info[final_species]

# Compare user's petal length with species average
avg_pl = df[df['Species'] == final_species]['PetalLengthCm'].mean()
diff_pct = ((pl - avg_pl) / avg_pl) * 100
comparison_text = f"Petal length ({pl} cm) is {abs(diff_pct):.0f}% {'longer' if diff_pct >= 0 else 'shorter'} than the {final_species} archival mean ({avg_pl:.2f} cm)."

# Botanical Sketch Scaling
s_rx = sl * 8.5
s_ry = sw * 5.5
p_rx = pl * 9.5
p_ry = pw * 11.5

# TOP 3-COLUMN ARCHIVAL SHEET
c1, c2, c3 = st.columns([1, 1.15, 1.15])

with c1:
    sketch_html = (
        f'<div class="herbarium-card" style="text-align:center;">'
        f'<div class="archival-tag"><span>FIG 1. MORPHOLOGY</span><span>SCALE 1:1</span></div>'
        f'<svg width="215" height="235" viewBox="-120 -120 240 240">'
        f'<circle cx="0" cy="0" r="105" fill="none" stroke="#E5DEC9" stroke-dasharray="3,3"/>'
        f'<line x1="-110" y1="0" x2="110" y2="0" stroke="#EAE4D3" stroke-width="1"/>'
        f'<line x1="0" y1="-110" x2="0" y2="110" stroke="#EAE4D3" stroke-width="1"/>'
        f'<ellipse cx="0" cy="-{s_rx/2}" rx="{s_ry}" ry="{s_rx}" fill="#C6F6D5" fill-opacity="0.55" stroke="#276749" stroke-width="1.4" transform="rotate(0)"/>'
        f'<ellipse cx="0" cy="-{s_rx/2}" rx="{s_ry}" ry="{s_rx}" fill="#C6F6D5" fill-opacity="0.55" stroke="#276749" stroke-width="1.4" transform="rotate(120)"/>'
        f'<ellipse cx="0" cy="-{s_rx/2}" rx="{s_ry}" ry="{s_rx}" fill="#C6F6D5" fill-opacity="0.55" stroke="#276749" stroke-width="1.4" transform="rotate(240)"/>'
        f'<ellipse cx="0" cy="-{p_rx/2}" rx="{p_ry}" ry="{p_rx}" fill="{info["petal_fill"]}" fill-opacity="0.75" stroke="{info["accent"]}" stroke-width="1.6" transform="rotate(60)"/>'
        f'<ellipse cx="0" cy="-{p_rx/2}" rx="{p_ry}" ry="{p_rx}" fill="{info["petal_fill"]}" fill-opacity="0.75" stroke="{info["accent"]}" stroke-width="1.6" transform="rotate(180)"/>'
        f'<ellipse cx="0" cy="-{p_rx/2}" rx="{p_ry}" ry="{p_rx}" fill="{info["petal_fill"]}" fill-opacity="0.75" stroke="{info["accent"]}" stroke-width="1.6" transform="rotate(300)"/>'
        f'<circle cx="0" cy="0" r="7" fill="#143627"/>'
        f'</svg>'
        f'<p style="font-family:\'JetBrains Mono\', monospace; font-size:10.5px; color:#6B6559; margin-top:8px;">'
        f'OUTER: SEPALS ({sl}×{sw}) • INNER: PETALS ({pl}×{pw})</p>'
        f'</div>'
    )
    st.markdown(sketch_html, unsafe_allow_html=True)

with c2:
    tax_html = (
        f'<div class="herbarium-card">'
        f'<div class="archival-tag"><span>TAXONOMIC RECORD</span><span>VERIFIED</span></div>'
        f'<span class="pill-badge">{info["common"]}</span>'
        f'<div class="species-title">{final_species}</div>'
        f'<p style="font-size:13.5px; color:#3B423E; line-height:1.55; margin-bottom:10px;">{info["habitat"]}</p>'
        f'<div class="field-note"><b>Botanist Observation:</b> {comparison_text}</div>'
        f'<div style="display:flex; justify-content:space-between; margin-top:16px; font-family:\'JetBrains Mono\', monospace; font-size:11.5px; color:#5C635F;">'
        f'<span>SEPAL RATIO: <b>{sl/sw:.2f}</b></span>'
        f'<span>PETAL INDEX: <b>{pl*pw:.2f} cm²</b></span>'
        f'</div></div>'
    )
    st.markdown(tax_html, unsafe_allow_html=True)

with c3:
    rows_html = ""
    for name in models.keys():
        acc_100 = accuracy_score(y, models[name].predict(X)) * 100
        rows_html += (
            f'<div class="algo-row">'
            f'<div style="display:flex; justify-content:space-between; align-items:center;">'
            f'<span style="font-weight:700; font-size:14px; color:#143627;">{name}</span>'
            f'<span style="font-family:\'JetBrains Mono\', monospace; font-size:11px; color:#276749;">Eval Acc: {acc_100:.1f}%</span>'
            f'</div>'
            f'<div style="display:flex; justify-content:space-between; margin-top:4px; font-size:13px;">'
            f'<span style="font-style:italic; color:#C85A32; font-weight:600;">{preds[name]}</span>'
            f'<span style="font-family:\'JetBrains Mono\', monospace; font-size:12px; color:#5C635F;">Certainty: <b>{probs[name]:.1f}%</b></span>'
            f'</div></div>'
        )
    models_card = (
        f'<div class="herbarium-card">'
        f'<div class="archival-tag"><span>CLASSIFIER CONSENSUS</span><span>3 MODELS</span></div>'
        f'{rows_html}'
        f'<p style="font-size:11.5px; color:#7A7262; margin-top:12px; line-height:1.4;">'
        f'*Models trained strictly on a 50% random partition (75 samples) and benchmarked against all 150 specimens.</p>'
        f'</div>'
    )
    st.markdown(models_card, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# BOTTOM CHARTS IN ARCHIVAL PAPER STYLE
b1, b2 = st.columns([1, 1.35])

with b1:
    st.markdown("<h3 style='font-size:20px; margin-bottom:4px;'>Morphometric Proportion Profile</h3>", unsafe_allow_html=True)
    st.caption("Comparison of your specimen against the archival species average.")
    
    categories = ['Sepal Length', 'Sepal Width', 'Petal Length', 'Petal Width']
    species_avg = df[df['Species'] == final_species][X.columns].mean().values
    
    fig_radar = go.Figure()
    fig_radar.add_trace(go.Scatterpolar(
        r=[sl, sw, pl, pw], theta=categories, fill='toself',
        name='Current Specimen', line_color='#C85A32', fillcolor='rgba(200, 90, 50, 0.25)'
    ))
    fig_radar.add_trace(go.Scatterpolar(
        r=species_avg, theta=categories, fill='toself',
        name=f'{final_species} Mean', line_color='#143627', fillcolor='rgba(20, 54, 39, 0.15)'
    ))
    fig_radar.update_layout(
        polar=dict(
            bgcolor="#FCFBF7",
            radialaxis=dict(visible=True, range=[0, 8], gridcolor="#DFD8C8", tickfont=dict(size=10, color="#5C635F")),
            angularaxis=dict(gridcolor="#DFD8C8", tickfont=dict(size=11, color="#1E2421"))
        ),
        paper_bgcolor="#F6F3EB", font_color="#1E2421", height=360,
        margin=dict(l=45, r=45, t=25, b=30), legend=dict(orientation="h", y=-0.12)
    )
    st.plotly_chart(fig_radar, use_container_width=True)

with b2:
    st.markdown("<h3 style='font-size:20px; margin-bottom:4px;'>Three-Dimensional Taxonomic Distribution</h3>", unsafe_allow_html=True)
    st.caption("Spatial clustering of all 150 Iris records. Your specimen is marked as a dark diamond.")
    
    fig_3d = px.scatter_3d(
        df, x='SepalLengthCm', y='PetalLengthCm', z='PetalWidthCm',
        color='Species', color_discrete_sequence=['#2B6CB0', '#805AD5', '#C85A32'],
        opacity=0.8, height=360
    )
    fig_3d.add_trace(go.Scatter3d(
        x=[sl], y=[pl], z=[pw], mode='markers',
        marker=dict(size=9, color='#143627', symbol='diamond', line=dict(color='#FCFBF7', width=2)),
        name='Your Specimen'
    ))
    fig_3d.update_layout(
        paper_bgcolor="#F6F3EB", plot_bgcolor="#F6F3EB",
        font_color="#1E2421", margin=dict(l=0, r=0, t=10, b=0),
        scene=dict(
            xaxis=dict(backgroundcolor="#FCFBF7", gridcolor="#DFD8C8"),
            yaxis=dict(backgroundcolor="#FCFBF7", gridcolor="#DFD8C8"),
            zaxis=dict(backgroundcolor="#FCFBF7", gridcolor="#DFD8C8"),
        )
    )
    st.plotly_chart(fig_3d, use_container_width=True)