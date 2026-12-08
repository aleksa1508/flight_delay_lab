import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import utils as utils

utils.page_header("🎯 Važnost atributa", "Koji atributi najviše utiču na procenu kašnjenja i da li se modeli slažu.")

mm = utils.model_meta()
if mm is None:
    utils.need(utils.MODEL_META_JSON, "python backend/train_final.py")
experiment = st.selectbox(
    "Eksperiment",
    list(utils.cfg.EXPERIMENTS),
    format_func=lambda key: "Osnovni (12 atributa)" if key == "base" else "Osnovni + TAIL (16 atributa)",
)
features = mm["features"][experiment]


def label(f):
    return utils.FEATURE_INFO.get(f, (f, "Ostalo"))[0]


def group(f):
    return utils.FEATURE_INFO.get(f, (f, "Ostalo"))[1]

# Normalizovana vaznost: stabla = impurity importance, logisticka regresija = |koeficijent| na standardizovanim atributima
def importance_frame(name: str, experiment: str):
    model = utils.load_model((experiment, name))
    if model is None:
        return None
    estimator = model[-1]
    if name == "Logistic Regression":
        coef = estimator.coef_[0]
        values, signed = np.abs(coef), coef
    else:
        values, signed = estimator.feature_importances_, estimator.feature_importances_
    df = pd.DataFrame({"feature": features, "value": values / values.sum(), "raw": signed})
    df["Atribut"], df["Grupa"] = df["feature"].map(label), df["feature"].map(group)
    return df.sort_values("value")


def bar(df: pd.DataFrame, title: str, key: str):
    fig = px.bar(df, x="value", y="Atribut", color="Grupa", orientation="h", color_discrete_map=utils.GROUP_COLORS,
                 text=df["value"].map(lambda v: f"{v:.1%}"), labels={"value": "Udeo ukupne važnosti"})
    fig.update_layout(title=title, height=460, xaxis_tickformat=".0%")
    fig.update_traces(textposition="outside")
    utils.show_plotly(fig, key=key)


tab_rf, tab_cmp = st.tabs(["Random Forest", "Poređenje modela"])

# --- Random Forest važnost atributa  ---
with tab_rf:
    df = importance_frame("Random Forest", experiment)
    if df is None:
        st.info("Random Forest model nije pronađen. Pokreni `python backend/train_final.py`.")
    else:
        with st.container(border=True):
            bar(df, "Važnost atributa (Random Forest, smanjenje nečistoće)", "rf_imp")
        with st.container(border=True):
            g = df.groupby("Grupa")["value"].sum().sort_values()
            fig = px.bar(g, x="value", y=g.index, orientation="h", color=g.index, color_discrete_map=utils.GROUP_COLORS, text=g.map(lambda v: f"{v:.0%}"))
            fig.update_layout(title="Važnost po grupama", showlegend=False, xaxis_title=None, yaxis_title=None, height=300, xaxis_tickformat=".0%")
            fig.update_traces(textposition="outside")
            utils.show_plotly(fig, key="rf_groups")
            top = df.sort_values("value", ascending=False).head(3)
            st.markdown("**Najvažniji atributi:**")
            for index, r in top.iterrows():
                st.markdown(f"- {r['Atribut']} — {r['value']:.1%}")

# --- Poredjenje modela ---
with tab_cmp:
    frames = []
    names = [name for name in utils.available_models(experiment) if name != "Dummy"]
    for name in names:
        d = importance_frame(name, experiment)
        if d is not None:
            frames.append(d.assign(Model=name))
    if not frames:
        st.info("Nema učitanih modela.")
    else:
        allf = pd.concat(frames)
        order = allf[allf["Model"] == "Random Forest"].sort_values("value")["Atribut"].tolist() or allf["Atribut"].unique().tolist()
        fig = px.bar(allf, x="value", y="Atribut", color="Model", barmode="group", orientation="h",
                     color_discrete_map=utils.MODEL_COLORS, category_orders={"Atribut": order}, labels={"value": "Normalizovana važnost"})
        fig.update_layout(title="Normalizovana važnost atributa po modelima", height=620, xaxis_tickformat=".0%")
        with st.container(border=True):
            utils.show_plotly(fig, key="cmp_imp")
        st.caption("Za stabla je to udeo smanjenja nečistoće, a za logističku regresiju apsolutna vrednost koeficijenta na standardizovanim atributima. "
                   "Skale nisu identične, pa treba porediti redosled atributa, a ne tačne procente.")
        if "Logistic Regression" in names:
            lr = importance_frame("Logistic Regression", experiment).sort_values("raw")
            with st.expander("Logistička regresija: smer uticaja (koeficijenti)"):
                fig = px.bar(lr, x="raw", y="Atribut", orientation="h", color=lr["raw"] > 0, color_discrete_map={True: "#F97316", False: "#2563EB"},
                             labels={"raw": "Koeficijent (po standardnoj devijaciji atributa)"})
                fig.update_layout(showlegend=False, height=420, title="Pozitivan koeficijent = veća verovatnoća kašnjenja")
                utils.show_plotly(fig, key="lr_coef")
