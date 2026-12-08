import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve
import utils as utils

utils.page_header("🧪 Treniranje i evaluacija",
    "Treniraj model na manjem uzorku, menjaj hiperparametre i odmah vidi rezultate. Evaluacija se radi na validacionom skupu (septembar).",
)

data = utils.get_train_val()
if data is None:
    st.error("Nedostaju pripremljeni podaci sa osnovnim i TAIL atributima. Pokreni `python backend/prepare_data.py --mode dev`.")
    st.stop()
train, val, source = data       # trening skup, validacioni skup i dev/final izvor odakle su uzeti podaci
if source == "final":
    st.warning("Razvojni skup (`processed_dev`) nije pronađen, pa se koristi konačni trening podeljen po mesecima "
               "(januar–avgust za trening, septembar za validaciju). Test skup se ne koristi.")

st.session_state.setdefault("runs", [])     # niz rezultata
left, right = st.columns([1, 2], gap="large")

def hyperparameter_controls(algoritham: str) -> dict:
    sizes = [1, 5, 20, 50, 100, 200, 500, 1000, 2000, 5000]
    if algoritham == "Dummy":
        return {}
    if algoritham == "Logistic Regression":
        C = st.select_slider("C (jačina regularizacije; manji = jača)", [0.001, 0.01, 0.1, 1, 10, 100], value=1)
        return {"C": C}
    if algoritham == "Decision Tree":
        return {"max_depth": st.slider("max_depth", 2, 30, 12),
                "min_samples_leaf": st.select_slider("min_samples_leaf", sizes, value=100)}
    return {"n_estimators": st.slider("n_estimators (broj stabala)", 10, 300, 100, step=10),
            "max_depth": st.slider("max_depth", 2, 30, 12),
            "min_samples_leaf": st.select_slider("min_samples_leaf", sizes, value=100),
            "max_features": st.selectbox("max_features", ["sqrt", "log2", 0.3, 0.5, 1.0])}


with left, st.container(border=True):
    st.subheader("Podešavanja")
    experiment = st.radio(
        "Eksperiment",
        list(utils.cfg.EXPERIMENTS),
        format_func=lambda key: "Osnovni (12)" if key == "base" else "Osnovni + TAIL (16)",
    )
    features = utils.cfg.EXPERIMENTS[experiment]
    algoritham = st.radio("Algoritam", ["Dummy", "Random Forest", "Decision Tree", "Logistic Regression"])
    options = sorted({min(o, len(train)) for o in (10_000, 25_000, 50_000, 100_000, 200_000, 500_000)})
    n_train = st.select_slider("Veličina trening uzorka", options, value=options[min(2, len(options) - 1)],
                               format_func=lambda v: f"{v:,}")
    params = hyperparameter_controls(algoritham)
    if algoritham == "Random Forest" and n_train * params["n_estimators"] > 25_000_000:
        st.caption("⏱️ Ova kombinacija može trajati nekoliko minuta.")
    run = st.button("Treniraj model", type="primary")
    st.caption(f"Trening skup: {len(train):,} redova.\n\nValidacija: {len(val):,} redova")

if run:
    with st.spinner(f"Treniram {algoritham} na {n_train:,} letova..."):
        result = utils.train_eval(algoritham, params, train, val, n_train, features)
    result["id"] = len(st.session_state["runs"]) + 1
    st.session_state["last_run"] = result
    st.session_state["runs"].append(result["summary"] | {"#": result["id"]})


#-------------  Rezultati (druga kolona)  -----------------------------------
with right:
    res = st.session_state.get("last_run")
    if res is None:
        with st.container(border=True):
            st.info("Izaberi algoritam i hiperparametre pa klikni **Treniraj model**. Svaki pokušaj se pamti u tabeli ispod, pa možeš da porediš uticaj parametara.")
        st.stop()

    s = res["summary"]
    gap = s["Razlika (overfitting)"]
    verdict = ("nema znakova overfittinga" if gap < 0.02 else "blag overfitting" if gap < 0.05 else "izražen overfitting")
    st.markdown(f"##### {res['name']} · {s['Parametri']} · pokušaj #{res['id']}")
    c = st.columns(4)
    utils.kpi(c[0], "ROC-AUC (validacija)", f"{res['auc_val']:.3f}", help="0,5 = nasumično pogađanje")
    utils.kpi(c[1], "ROC-AUC (trening)", f"{res['auc_train']:.3f}")
    utils.kpi(c[2], "Razlika", f"{gap:+.3f}", help="Trening − validacija. Velika razlika znači da je model upamtio trening podatke.")
    utils.kpi(c[3], "Trajanje", f"{res['fit_sec']:.1f} s")

    # --- Prag odluke (menja se uzivo) ---
    with st.container(border=True):
        st.markdown("**Prag odluke**")
        if res["thr_best"] is None:
            thr = 0.5
            st.caption("Dummy koristi podrazumevanu većinsku klasu; prag se ne podešava.")
        else:
            thr = st.slider("Let se označava kao rizičan ako je verovatnoća ≥ od praga odluke", 0.01, 0.99, float(round(res["thr_best"], 2)),
                            step=0.01, key=f"thr_{res['id']}", help=f"Predloženi prag (maksimum F1 na validaciji): {res['thr_best']:.2f}")
        m = (utils.threshold_metrics(res["y_val"], res["pred_val"], 0.5)
            if res["thr_best"] is None
            else utils.threshold_metrics(res["y_val"], res["p_val"], thr)
        )
        c = st.columns(5)
        c[0].metric("Precision", f"{m['precision']:.3f}", help="Od označenih letova, koliko stvarno kasni")
        c[1].metric("Recall", f"{m['recall']:.3f}", help="Od svih kašnjenja, koliko je uhvaćeno")
        c[2].metric("F1", f"{m['f1']:.3f}")
        c[3].metric("Accuracy", f"{m['accuracy']:.3f}", help="Može da zavara kod retkih kašnjenja")
        c[4].metric("Označeno letova", f"{m['flagged']:.1%}")

    tab_roc, tab_pr, tab_cm = st.tabs(["ROC kriva", "Precision–Recall", "Matrica konfuzije"])

    with tab_roc:
        fig = go.Figure()
        for label, y, p, color in (("Validacija", res["y_val"], res["p_val"], "#F97316"), ("Trening", res["y_tr"], res["p_tr"], "#2563EB")):
            fpr, tpr, _ = roc_curve(y, p)
            fpr, tpr = utils.downsample(fpr, tpr)
            fig.add_scatter(x=fpr, y=tpr, name=label, line=dict(color=color, width=3))
        fig.add_scatter(x=[0, 1], y=[0, 1], name="Nasumično", line=dict(dash="dot", color="white"))
        fig.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate", height=400)
        utils.show_plotly(fig, key="roc")
        st.caption("Što je razmak između krive treninga i validacije veći, to je overfitting izraženiji.")

    with tab_pr:
        prec, rec, _ = precision_recall_curve(res["y_val"], res["p_val"])
        rec, prec = utils.downsample(rec, prec)
        base = float(np.mean(res["y_val"]))
        fig = go.Figure(go.Scatter(x=rec, y=prec, name="Validacija", line=dict(color="#F97316", width=3)))
        fig.add_hline(y=base, line_dash="dot", annotation_text=f"nasumičan model ({base:.1%})", line_color="white", annotation_position="bottom right")
        fig.update_layout(xaxis_title="Recall", yaxis_title="Precision", yaxis_range=[0, min(1, max(prec) * 1.2)], height=400)
        utils.show_plotly(fig, key="pr")
        st.caption(f"PR-AUC = {s['PR-AUC']:.3f}. Donja granica je udeo kašnjenja ({base:.1%}), a ne 0,5.")
    with tab_cm:
        utils.show_plotly(utils.confusion_fig(m["tn"], m["fp"], m["fn"], m["tp"], f"Prag {thr:.2f}"), key="cm")

#-------------  Istorija pokušaja  -----------------------------------
st.subheader("Istorija pokušaja")
hist = pd.DataFrame(st.session_state["runs"])
utils.show_df(hist.set_index("#").reset_index() if "#" in hist else hist)
if st.button("Obriši istoriju"):
    st.session_state["runs"] = []
    st.session_state.pop("last_run", None)
    st.rerun()
