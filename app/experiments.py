import plotly.graph_objects as go
import streamlit as st

import utils

utils.page_header("📈 Eksperimenti", 
                  "Poređenje istih algoritama na 12 osnovnih atributa i na osnovnim atributima plus četiri TAIL atributa.")

tuning = utils.read_csv(utils.TUNING_CSV)
if tuning is None:
    st.info("Rezultati validacije još nisu napravljeni. Pokreni `python backend/tune_models.py`.")
    st.stop()

required = {"experiment", "model", "auc_val", "pr_auc", "f1", "threshold"}
if not required.issubset(tuning.columns):
    st.error("Rezultati tuninga nemaju novu strukturu. Pokreni `python backend/tune_models.py`.")
    st.stop()

if set(tuning["experiment"]) != set(utils.cfg.EXPERIMENTS):
    st.warning("Nedostaju rezultati za jedan od dva eksperimenta. Ponovo pokreni `python backend/tune_models.py`.")

# Poredjenje modela po ROC-AUC
with st.container(border=True):
    fig = go.Figure()
    for experiment, label, color in (
        ("base", "Osnovni (12)", "#2563EB"),
        ("base_tail", "Osnovni + TAIL (16)", "#EC4899"),
    ):
        frame = tuning[tuning["experiment"] == experiment]
        if not frame.empty:
            fig.add_bar(name=label, x=frame["model"], y=frame["auc_val"], marker_color=color, text=frame["auc_val"].round(3),
                        textposition="outside")
    fig.update_layout(title="ROC-AUC na validaciji po algoritmu", xaxis_title="Algoritam", yaxis_title="ROC-AUC", yaxis_range=[0, 1],
                    barmode="group", height=430)
    utils.show_plotly(fig, key="feature_experiments_auc")

st.caption("Oba skupa koriste iste vremenske podele i algoritme. Prag za F1 bira se na validacionom skupu; "
    "test skup se ne koristi za podešavanje.")

display = tuning.copy()
display["konfiguracija"] = display["experiment"].map({
    "base": "Osnovni (12 atributa)",
    "base_tail": "Osnovni + TAIL (16 atributa)",
})
param_cols = [col for col in ("C", "max_depth", "min_samples_leaf", "n_estimators", "max_features") if col in display]
columns = [
    "konfiguracija", "model", "n_features", *param_cols,
    "auc_val", "pr_auc", "precision", "recall", "f1", "threshold", "fit_duration_sec",
]
st.subheader("Rezultati na validaciji")
utils.show_df(display[[col for col in columns if col in display]].round(4))
