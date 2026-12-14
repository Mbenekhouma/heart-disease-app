import json, joblib
from pathlib import Path
import numpy as np, pandas as pd
import plotly.express as px, plotly.graph_objects as go
import streamlit as st
from utils import CAT, TARGET, ZERO_COLS, zeros_to_nan

NAVY, CORAL, TEAL, INK = "#0F1B3D", "#E5484D", "#1AA6B7", "#14213D"
px.defaults.template = "plotly_white"
st.set_page_config(page_title="CardioScope", page_icon="🫀", layout="wide")

st.markdown(f"""<style>
[data-testid=stSidebar] *{{color:#fff}}
[data-testid=stSidebar] div[role=radiogroup]{{gap:6px}}
[data-testid=stSidebar] div[role=radiogroup] label{{padding:12px 14px;border-radius:12px;width:100%;cursor:pointer}}
[data-testid=stSidebar] div[role=radiogroup] label:hover{{background:#1B2B5E}}
[data-testid=stSidebar] div[role=radiogroup] label>div:first-child{{display:none}}
[data-testid=stSidebar] div[role=radiogroup] label:has(input:checked){{background:#fff}}
[data-testid=stSidebar] div[role=radiogroup] label:has(input:checked) *{{color:{NAVY}!important;font-weight:600}}
.model-card{{background:#1B2B5E;border-radius:14px;padding:14px 16px;font-size:13px;line-height:1.7;color:#fff}}
.model-card .h{{font-weight:700;font-size:14px;margin-bottom:4px}}
.model-card .s{{color:#B8C2DD;font-size:12px}}
.model-card .r{{display:flex;justify-content:space-between}}
.kpi{{background:#fff;border-radius:14px;padding:16px 18px;box-shadow:0 1px 3px #14213D14}}
.kpi i{{font-style:normal;font-size:12px;color:#4A5778}} .kpi div{{font-size:28px;font-weight:700;color:{INK}}}
h1,h2,h3{{color:{INK}}}
</style>""", unsafe_allow_html=True)

def kpi(col, label, value):
    col.markdown(f'<div class="kpi"><i>{label}</i><div>{value}</div></div>', unsafe_allow_html=True)

@st.cache_resource
def load_artifacts():
    d = Path("artifacts")
    if not (d / "model.joblib").exists(): return None
    return (joblib.load(d / "model.joblib"), joblib.load(d / "preprocessor.joblib"),
            json.load(open(d / "meta.json")))
art = load_artifacts()

# ---------- Barre latérale ----------
st.logo("assets/logo.svg", size="large")
PAGES = {"data": ":material/upload_file: Données", "prep": ":material/tune: Prétraitement",
         "explore": ":material/bar_chart: Exploration", "predict": ":material/monitor_heart: Prédiction",
         "perf": ":material/verified: Performance"}
choice = st.sidebar.radio("Navigation", list(PAGES.values()), label_visibility="collapsed")
page = next(k for k, v in PAGES.items() if v == choice)

st.sidebar.write("")
if art:
    m, _, meta = art; r = meta["test_report"]
    layers = " → ".join(str(u) for u in np.atleast_1d(m.hidden_layer_sizes))
    st.sidebar.markdown(f"""<div class="model-card">
      <div class="h">Modèle utilisé</div>
      <div>Réseau de neurones (MLP)</div><div class="s">scikit-learn · MLPClassifier</div>
      <hr style="border-color:#2E4080;margin:8px 0">
      <div class="r"><span>Couches</span><b>{layers}</b></div>
      <div class="r"><span>Activation</span><b>{m.activation}</b></div>
      <div class="r"><span>Optimiseur</span><b>{m.solver} · lr {m.learning_rate_init}</b></div>
      <hr style="border-color:#2E4080;margin:8px 0">
      <div class="r"><span>Accuracy (test)</span><b>{r['accuracy']:.1%}</b></div>
      <div class="r"><span>Rappel malades</span><b>{r['1']['recall']:.1%}</b></div>
    </div>""", unsafe_allow_html=True)
else:
    st.sidebar.warning("Aucun modèle. Lance `python train.py`.")
st.sidebar.caption("Outil éducatif, ne remplace pas un avis médical.")

df = st.session_state.get("df")
if page in ("prep", "explore") and df is None:
    st.title("Données manquantes")
    st.info("Charge d'abord les données à l'étape « Données »."); st.stop()

# ---------- Données ----------
if page == "data":
    st.title("Charger les données")
    c1, c2 = st.columns([3, 1])
    up = c1.file_uploader("Fichier CSV", type="csv")
    if up: st.session_state.df = pd.read_csv(up); st.rerun()
    c2.write(""); c2.write("")
    if c2.button("Utiliser data/heart.csv", use_container_width=True) and Path("data/heart.csv").exists():
        st.session_state.df = pd.read_csv("data/heart.csv"); st.rerun()
    if df is not None:
        c = st.columns(3)
        kpi(c[0], "Lignes", df.shape[0]); kpi(c[1], "Colonnes", df.shape[1]); kpi(c[2], "Doublons", int(df.duplicated().sum()))
        st.write("")
        st.subheader("Aperçu"); st.dataframe(df.head(10), use_container_width=True)
        st.subheader("Statistiques"); st.dataframe(df.describe().T, use_container_width=True)

# ---------- Prétraitement ----------
elif page == "prep":
    st.title("Prétraitement")
    zeros = {c: int((df[c] == 0).sum()) for c in ZERO_COLS if c in df}
    c = st.columns(4)
    kpi(c[0], "Valeurs manquantes (NaN)", int(df.isna().sum().sum()))
    kpi(c[1], "Cholestérol = 0", zeros.get("Cholesterol", 0))
    kpi(c[2], "Pression = 0", zeros.get("RestingBP", 0))
    kpi(c[3], "Variables catégorielles", len(CAT))
    st.write("")
    fix = st.toggle("Traiter les zéros impossibles (remplacés par la médiane)", value=True)
    show = zeros_to_nan(df) if fix else df.copy()
    if fix:
        for col in ZERO_COLS: show[col] = show[col].fillna(show[col].median())
    a, b = st.columns(2)
    a.plotly_chart(px.histogram(df, x="Cholesterol", title="Avant", color_discrete_sequence=[CORAL]), use_container_width=True)
    b.plotly_chart(px.histogram(show, x="Cholesterol", title="Après", color_discrete_sequence=[TEAL]), use_container_width=True)
    st.download_button("Télécharger les données nettoyées", show.to_csv(index=False).encode(), "heart_clean.csv", "text/csv")
    st.caption("À l'entraînement : médiane apprise sur le train, standardisation, one-hot, SMOTE sur le train uniquement.")

# ---------- Exploration ----------
elif page == "explore":
    st.title("Explorer les variables")
    d = zeros_to_nan(df)
    c = st.columns(4)
    kpi(c[0], "Patients", len(d)); kpi(c[1], "Cas de maladie", f"{d[TARGET].mean():.0%}")
    kpi(c[2], "Âge moyen", f"{d['Age'].mean():.1f} ans"); kpi(c[3], "Cholestérol manquant", int(d['Cholesterol'].isna().sum()))
    st.write("")
    cols = st.columns([2, 1])
    var = cols[0].selectbox("Variable", [x for x in d.columns if x != TARGET])
    kind = cols[1].radio("Graphique", ["Histogramme", "Boîte", "Nuage"], horizontal=True)
    d["Diagnostic"] = d[TARGET].map({0: "Sain", 1: "Malade"})
    cmap = {"Sain": TEAL, "Malade": CORAL}
    left, right = st.columns([3, 2])
    if var in CAT or kind == "Histogramme":
        fig = px.histogram(d, x=var, color="Diagnostic", barmode="group", color_discrete_map=cmap)
    elif kind == "Boîte":
        fig = px.box(d, x="Diagnostic", y=var, color="Diagnostic", color_discrete_map=cmap)
    else:
        other = st.selectbox("Contre", [x for x in d.select_dtypes("number").columns if x not in (var, TARGET)])
        fig = px.scatter(d, x=var, y=other, color="Diagnostic", color_discrete_map=cmap, opacity=.7)
    left.plotly_chart(fig, use_container_width=True)
    if var in CAT:
        rate = d.groupby(var)[TARGET].mean().sort_values().reset_index()
        right.plotly_chart(px.bar(rate, x=TARGET, y=var, orientation="h", title="Taux de maladie",
                                  color_discrete_sequence=[NAVY]), use_container_width=True)
    else:
        corr = d.select_dtypes("number").corr()[[TARGET]].drop(TARGET).sort_values(TARGET)
        right.plotly_chart(px.bar(corr, x=TARGET, y=corr.index, orientation="h",
                                  title="Corrélation avec la maladie", color_discrete_sequence=[NAVY]),
                           use_container_width=True)
    with st.expander("Matrice de corrélation (variables numériques)"):
        cm = d.select_dtypes("number").corr()
        st.plotly_chart(px.imshow(cm, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1),
                        use_container_width=True)

# ---------- Prédiction ----------
elif page == "predict":
    st.title("Prédire le risque")
    if not art: st.error("Modèle introuvable. Lance `python train.py`."); st.stop()
    model, prep, meta = art
    def proba(rows): return model.predict_proba(prep.transform(pd.DataFrame(rows)))[:, 1]
    t1, t2, t3 = st.tabs(["Patient", "Courbe de risque", "Lot de patients (CSV)"])

    with t1:
        form, res = st.columns([3, 2])
        with form.form("patient"):
            a, b = st.columns(2); inp = {}
            for col in meta["num_cols"]:
                lo, hi = meta["num_ranges"][col]
                if col in ZERO_COLS: lo = max(lo, 1.0)
                inp[col] = a.number_input(col, lo, hi, float(np.clip(meta["baseline"][col], lo, hi)))
            for col in meta["cat_cols"]:
                inp[col] = b.selectbox(col, meta["cat_options"][col])
            go_btn = st.form_submit_button("Diagnostiquer", type="primary", use_container_width=True)
        if go_btn:
            st.session_state.last_inp = inp
            p = float(proba([inp])[0])
            fig = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number={"suffix": " %"},
                gauge={"axis": {"range": [0, 100]}, "bar": {"color": CORAL if p > .5 else TEAL},
                       "steps": [{"range": [0, 30], "color": "#E8ECF7"}, {"range": [30, 70], "color": "#D5DBEF"},
                                 {"range": [70, 100], "color": "#C2CAE8"}]}))
            fig.update_layout(height=260, margin=dict(t=20, b=0))
            res.plotly_chart(fig, use_container_width=True)
            level = "faible" if p < .3 else "modéré" if p < .7 else "élevé"
            res.markdown(f"### Risque {level}")
            eff = {c: p - float(proba([{**inp, c: meta["baseline"][c]}])[0]) for c in inp}
            top = sorted(eff.items(), key=lambda t: -t[1])[:3]
            res.markdown("**Facteurs principaux**")
            for c, v in top:
                if v > 0: res.progress(min(v / max(top[0][1], 1e-6), 1.0), text=f"{c} (+{v:.0%})")

    with t2:
        st.caption("Probabilité de maladie quand une seule variable change, les autres restant fixes "
                   "(dernier patient saisi, sinon valeurs de référence).")
        base = st.session_state.get("last_inp", meta["baseline"])
        var = st.selectbox("Variable à faire varier", meta["num_cols"])
        lo, hi = meta["num_ranges"][var]
        xs = np.linspace(max(lo, 1.0) if var in ZERO_COLS else lo, hi, 60)
        ps = proba([{**base, var: x} for x in xs])
        fig = px.line(x=xs, y=ps, labels={"x": var, "y": "Probabilité"}, color_discrete_sequence=[CORAL])
        fig.add_hline(y=.5, line_dash="dash", line_color=NAVY, annotation_text="Seuil 0,5")
        fig.update_yaxes(range=[0, 1])
        st.plotly_chart(fig, use_container_width=True)

    with t3:
        need = meta["num_cols"] + meta["cat_cols"]
        st.caption("Colonnes attendues : " + ", ".join(need))
        up = st.file_uploader("CSV de patients", type="csv", key="batch")
        if up:
            b = pd.read_csv(up); missing = [c for c in need if c not in b]
            if missing: st.error(f"Colonnes manquantes : {missing}")
            else:
                p = model.predict_proba(prep.transform(zeros_to_nan(b[need])))[:, 1]
                out = b.assign(Probabilite=p.round(3),
                               Risque=pd.cut(p, [0, .3, .7, 1], labels=["Faible", "Modéré", "Élevé"], include_lowest=True))
                st.dataframe(out, use_container_width=True)
                st.download_button("Télécharger les prédictions", out.to_csv(index=False).encode(),
                                   "predictions.csv", "text/csv")

# ---------- Performance ----------
else:
    st.title("Performance du modèle")
    if not art: st.error("Modèle introuvable. Lance `python train.py`."); st.stop()
    m, _, meta = art; r = meta["test_report"]
    c = st.columns(4)
    kpi(c[0], "Accuracy", f"{r['accuracy']:.1%}"); kpi(c[1], "Précision (malades)", f"{r['1']['precision']:.1%}")
    kpi(c[2], "Rappel (malades)", f"{r['1']['recall']:.1%}"); kpi(c[3], "F1 (malades)", f"{r['1']['f1-score']:.1%}")
    st.write("")
    a, b = st.columns(2)
    cm = np.array(meta["confusion_matrix"])
    a.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                             x=["Prédit : sain", "Prédit : malade"], y=["Réel : sain", "Réel : malade"],
                             title="Matrice de confusion (jeu de test)"), use_container_width=True)
    with b:
        st.subheader("Fiche du modèle")
        st.table(pd.DataFrame({"Valeur": {
            "Type": "Réseau de neurones MLP", "Bibliothèque": "scikit-learn (MLPClassifier)",
            "Couches cachées": " → ".join(str(u) for u in np.atleast_1d(m.hidden_layer_sizes)),
            "Activation": m.activation, "Optimiseur": m.solver, "Taux d'apprentissage": m.learning_rate_init,
            "Itérations": m.n_iter_, "Rééquilibrage": "SMOTE (train)",
            "Découpage": "64 % train · 16 % validation · 20 % test"}}))
    st.caption("Le score est mesuré sur le jeu de test, utilisé une seule fois. "
               "Un faux négatif (malade prédit sain) est l'erreur la plus grave : surveille le rappel.")