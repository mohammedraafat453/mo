import random
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Luna Health", page_icon="🌙", layout="centered")

cols = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
        "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]


@st.cache_resource
def train_model():
    data = pd.read_csv("diabetes.csv")
    zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    data[zero_cols] = data[zero_cols].replace(0, np.nan)
    model = make_pipeline(SimpleImputer(strategy="median"),
                          RandomForestClassifier(random_state=42))
    model.fit(data[cols], data["Outcome"])
    return model


model = train_model()

# ---------- stars ----------
rnd = random.Random(7)
stars = "".join(
    f'<i class="star" style="left:{rnd.randint(2,98)}%;top:{rnd.randint(4,92)}%;'
    f'animation-delay:{rnd.random()*4:.1f}s;width:{rnd.choice([2,2,3])}px;height:{rnd.choice([2,2,3])}px"></i>'
    for _ in range(38)
)

CSS = """
<style>
#MainMenu, footer {visibility:hidden;}
header[data-testid="stHeader"] {background:transparent;}
.stApp {
  background: radial-gradient(1200px 600px at 80% -10%, #3b1d8f55, transparent 60%),
              linear-gradient(180deg, #05031a 0%, #0a0630 55%, #05031a 100%);
  color:#e9e6ff;
}
.block-container {max-width: 720px; padding-top: 1.5rem;}
h1,h2,h3,p,label,span,div {color:#e9e6ff;}

.hero {position:relative; overflow:hidden; border-radius:28px; padding:28px 24px 30px;
  background: radial-gradient(500px 300px at 85% 30%, #6d3df255, transparent 70%), #0b0730;
  border:1px solid #8b5cf633; box-shadow:0 0 40px #6d3df222; display:flex; align-items:center;
  justify-content:space-between; gap:12px; margin-bottom:18px;}
.hero .txt {position:relative; z-index:2; flex:1;}
.brand {letter-spacing:.45em; font-size:13px; color:#c4b5fd; margin-bottom:14px;}
.hero h1 {font-family:Georgia,'Times New Roman',serif; font-weight:400; font-size:34px;
  line-height:1.15; margin:0 0 10px; color:#ece8ff;}
.hero p {color:#a9a2d6; font-size:14px; line-height:1.6; margin:0;}
.moon {position:relative; z-index:2; flex:0 0 130px; width:130px; height:130px; border-radius:50%;
  box-shadow: inset -26px 8px 0 0 #d8ccff, 0 0 50px 8px #8b5cf688, 0 0 110px 20px #6d3df255;
  animation: floaty 6s ease-in-out infinite;}
.star {position:absolute; background:#fff; border-radius:50%; opacity:.2; animation: twinkle 3.5s infinite;}
@keyframes twinkle {0%,100%{opacity:.15; transform:scale(.8);} 50%{opacity:1; transform:scale(1.3);}}
@keyframes floaty {0%,100%{transform:translateY(0);} 50%{transform:translateY(-10px);}}

.sec-title {font-size:18px; font-weight:600; margin:22px 0 10px; color:#ece8ff;}

.st-key-inputs {border-radius:24px; padding:18px 18px 6px;
  background: linear-gradient(145deg, #1a1450aa, #0c0833cc);
  border:1px solid #8b5cf644; box-shadow: 0 0 30px #6d3df222; backdrop-filter: blur(10px);}
.st-key-inputs label p {color:#c4b5fd !important; font-size:14px;}
.stSlider [role="slider"] {background:#a78bfa !important; box-shadow:0 0 12px #a78bfa;}

.stButton > button {width:100%; border:none; border-radius:999px; padding:14px 0; font-size:17px;
  font-weight:600; color:#fff; background:linear-gradient(90deg,#7c4dff,#b794f6);
  box-shadow:0 0 28px #8b5cf688; transition:.25s;}
.stButton > button:hover {transform:translateY(-2px); box-shadow:0 0 40px #a78bfacc; color:#fff;}
.stButton > button p {color:#fff !important;}

.result {display:flex; align-items:center; gap:22px; padding:22px; border-radius:26px;
  background:linear-gradient(145deg,#1a1450cc,#0c0833dd); border:1px solid var(--c); 
  box-shadow:0 0 36px var(--cg); animation: rise .7s ease both;}
@keyframes rise {from{opacity:0; transform:translateY(18px);} to{opacity:1; transform:none;}}
.ring {flex:0 0 130px; width:130px; height:130px; border-radius:50%; display:grid; place-items:center;
  background:conic-gradient(var(--c) calc(var(--p)*1%), #ffffff14 0); box-shadow:0 0 28px var(--cg);}
.ring-in {width:106px; height:106px; border-radius:50%; background:#0b0826; display:flex;
  flex-direction:column; align-items:center; justify-content:center;}
.ring-in .num {font-size:34px; font-weight:600; line-height:1;}
.ring-in .lbl {font-size:11px; color:#a9a2d6; margin-top:4px;}
.result h2 {margin:0 0 6px; font-size:24px; color:var(--c);}
.result p {margin:0; color:#a9a2d6; font-size:14px; line-height:1.6;}

.tiles {display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin-top:14px;}
.tile {border-radius:18px; padding:12px 8px; text-align:center; background:#140f45aa;
  border:1px solid #8b5cf633;}
.tile .ic {font-size:20px;} .tile .k {font-size:11px; color:#a9a2d6; margin-top:4px;}
.tile .v {font-size:16px; font-weight:600; margin-top:2px;}
.note {font-size:12px; color:#8d86b8; text-align:center; margin-top:22px;}
@media (max-width:520px){ .hero h1{font-size:27px;} .moon{flex-basis:90px; width:90px; height:90px;
  box-shadow: inset -18px 6px 0 0 #d8ccff, 0 0 40px 6px #8b5cf688;} .tiles{grid-template-columns:repeat(2,1fr);} }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

st.markdown(
    f'<div class="hero">{stars}<div class="txt"><div class="brand">LUNA &nbsp;·&nbsp; HEALTH CHECK</div>'
    '<h1>Better Health,<br>Brighter Days.</h1>'
    '<p>Enter your readings,<br>understand your risk,<br>create a healthier you.</p></div>'
    '<div class="moon"></div></div>',
    unsafe_allow_html=True,
)

st.markdown('<div class="sec-title">Your readings</div>', unsafe_allow_html=True)

with st.container(key="inputs"):
    c1, c2 = st.columns(2)
    with c1:
        pregnancies = st.slider("Pregnancies", 0, 20, 1)
        glucose = st.slider("Glucose", 40, 300, 120)
        bp = st.slider("Blood Pressure", 30, 130, 70)
        skin = st.slider("Skin Thickness", 0, 100, 20)
    with c2:
        insulin = st.slider("Insulin", 0, 900, 80)
        bmi = st.slider("BMI", 10.0, 70.0, 30.0, 0.1)
        dpf = st.slider("Pedigree Function", 0.0, 2.5, 0.5, 0.01)
        age = st.slider("Age", 18, 100, 30)

st.write("")
go = st.button("🌙  Check my risk")

if go:
    x = pd.DataFrame([[pregnancies, glucose, bp, skin, insulin, bmi, dpf, age]], columns=cols)
    prob = float(model.predict_proba(x)[0][1])
    pct = round(prob * 100)
    high = prob >= 0.5
    color, glow = ("#f472b6", "#f472b655") if high else ("#5eead4", "#5eead455")
    title = "Higher Risk" if high else "Low Risk"
    msg = ("The model sees a higher chance of diabetes based on these readings. "
           "Please consult a doctor for a proper checkup." if high else
           "The model sees a low chance of diabetes based on these readings. Keep up the healthy habits!")
    st.markdown(
        f'<div class="result" style="--c:{color};--cg:{glow};--p:{pct}">'
        f'<div class="ring"><div class="ring-in"><span class="num">{pct}%</span>'
        f'<span class="lbl">Risk score</span></div></div>'
        f'<div><h2>{title}</h2><p>{msg}</p></div></div>'
        '<div class="tiles">'
        f'<div class="tile"><div class="ic">🩸</div><div class="k">Glucose</div><div class="v">{glucose}</div></div>'
        f'<div class="tile"><div class="ic">⚖️</div><div class="k">BMI</div><div class="v">{bmi:.1f}</div></div>'
        f'<div class="tile"><div class="ic">❤️</div><div class="k">Blood Pressure</div><div class="v">{bp}</div></div>'
        f'<div class="tile"><div class="ic">🎂</div><div class="k">Age</div><div class="v">{age}</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )
    if not high:
        st.balloons()

st.markdown('<div class="note">Educational project · not a medical diagnosis</div>', unsafe_allow_html=True)
