import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

import utils as utils

utils.page_header("⚖️ Poređenje algoritama", "Konačna evaluacija na test skupu (oktobar–decembar), koji nije korišćen za podešavanje.")

if not utils.dataset_has_features(utils.cfg.PROCESSED_FINAL, ("train", "test")):
    st.error("Nedostaju finalni Parquet fajlovi sa svih 16 atributa. Pokreni `python backend/prepare_data.py --mode final`.")
    st.stop()
utils.need(utils.COMPARISON_CSV, "python backend/train_final.py")
all_results = utils.read_csv(utils.COMPARISON_CSV)
experiment = st.selectbox(
    "Eksperiment",
    list(utils.cfg.EXPERIMENTS),
    format_func=lambda key: "Osnovni (12 atributa)" if key == "base" else "Osnovni + TAIL (16 atributa)",
)
comp = all_results[all_results["experiment"] == experiment].copy()
models = comp[comp["algorithm"] != "Dummy"]
short = lambda s: "Dummy Classifier" if s == "Dummy" else s

# --- Na osnovu tabele iz final_comparison.csv
if len(models):
    best_auc = models.loc[models["roc_auc"].idxmax()]
    best_f1 = models.loc[models["f1_score"].idxmax()]
    fastest = models.loc[models["training_time"].idxmin()]
    with st.container(border=True):
        c = st.columns(3)
        c[0].metric("Najbolji ROC-AUC", best_auc["algorithm"], f"{best_auc['roc_auc']:.3f}", delta_color="off")
        c[1].metric("Najbolji F1", best_f1["algorithm"], f"{best_f1['f1_score']:.3f}", delta_color="off")
        c[2].metric("Najbrže treniranje", fastest["algorithm"], f"{fastest['training_time']:.1f} s", delta_color="off")
    st.caption("Poređenje po **ROC-AUC i PR-AUC** je mjerodavno jer ne zavisi od praga. Precision, Recall i F1 zavise od izabranog praga, pa se njihov poredak lako promeni.")

tab_table, tab_curves, tab_cm = st.tabs(["Tabela i metrike", "ROC i PR krive", "Matrice konfuzije"])

# --------------------------------------------------------------------------
with tab_table:
    show_cols = [c for c in ["algorithm", "roc_auc", "pr_auc", "f1_score", "precision", "recall", "balanced_accuracy", "accuracy",
                             "training_time", "prediction_time", "threshold", "oob_auc"] if c in comp.columns]
    styler = (comp[show_cols].style.format({c: "{:.3f}" for c in show_cols if c != "algorithm"}, na_rep="—")
              .highlight_max(subset=[c for c in ("roc_auc", "pr_auc") if c in show_cols], color="#10B98159")
              .highlight_min(subset=["training_time"], color="#3B82F64D"))
    utils.show_df(styler)
    st.caption("Dummy Classifier je referentni baseline. Zeleno = najbolji AUC, plavo = najbrže treniranje.")

    c1, c2 = st.columns(2, gap="large")
    with c1, st.container(border=True):
        fig = go.Figure()
        for metric, name, color in (("precision", "Precision", "#F59E0B"), ("recall", "Recall", "#EF4444"), ("f1_score", "F1", "#8B5CF6")):
            fig.add_bar(name=name, x=models["algorithm"], y=models[metric], marker_color=color, text=models[metric].round(2), textposition="outside")
        fig.update_layout(title="Metrike pri izabranom pragu (zavise od praga!)", barmode="group", yaxis_range=[0, 1], height=390)
        utils.show_plotly(fig, key="cmp_thr")
    with c2, st.container(border=True):
        times = comp.melt(id_vars="algorithm", value_vars=["training_time", "prediction_time"], var_name="Faza", value_name="s")
        times["Faza"] = times["Faza"].map({"training_time": "Treniranje", "prediction_time": "Predikcija (test skup)"})
        fig = px.bar(times, x="algorithm", y="s", color="Faza", barmode="group", log_y=True, labels={"s": "sekunde (log skala)", "algorithm": ""})
        fig.update_layout(title="Brzina", height=390)
        utils.show_plotly(fig, key="cmp_time")


# Krive se racunaju na nasumicnom uzorku test skupa, istom za sve modele
avail = utils.available_models(experiment)
with tab_curves:
    if not avail:
        st.info("Sačuvani modeli nisu pronađeni (`models/`).")
    else:
        y, scores = utils.test_sample_scores(str(utils.cfg.PROCESSED_FINAL), 500000, experiment)
        base_rate = float(y.mean())

        c1, c2 = st.columns(2)
        fig_roc, fig_pr = go.Figure(), go.Figure()
        for name, p in scores.items():
            fpr, tpr, _ = roc_curve(y, p)
            prec, rec, _ = precision_recall_curve(y, p)
            roc_x, roc_y = utils.downsample(fpr, tpr)
            pr_x, pr_y = utils.downsample(rec, prec)
            fig_roc.add_scatter(x=roc_x, y=roc_y, name=name, line=dict(color=utils.MODEL_COLORS[name], width=3))
            fig_pr.add_scatter(x=pr_x, y=pr_y, name=name, line=dict(color=utils.MODEL_COLORS[name], width=3))
        fig_roc.add_scatter(x=[0, 1], y=[0, 1], name="Nasumično", line=dict(dash="dot", color="gray"))
        fig_roc.update_layout(title="ROC kriva", xaxis_title="False positive rate", yaxis_title="True positive rate", height=420)
        fig_pr.add_hline(y=base_rate, line_dash="dot", annotation_text=f"nasumičan model ({base_rate:.1%})")
        fig_pr.update_layout(title="Precision–Recall kriva", xaxis_title="Recall", yaxis_title="Precision", height=420)
        with c1, st.container(border=True):
            utils.show_plotly(fig_roc, key="roc_all")
        with c2, st.container(border=True):
            utils.show_plotly(fig_pr, key="pr_all")
        st.caption("Krive su vrlo blizu jedna drugoj: razlike između modela su male, a svi su jasno iznad nasumičnog pogađanja.")

# --------------------------------------------------------------------------
with tab_cm:
    if not {"tn", "fp", "fn", "tp"} <= set(comp.columns):
        st.info("U `feature_comparison.csv` nema kolona tn/fp/fn/tp. Pokreni `python backend/train_final.py`.")
    else:
        st.caption("Boja pokazuje udeo reda (npr. donji desni kvadrat = Recall). Prag je isti kao u tabeli; Dummy koristi običan predict().")
        rows = list(comp.iterrows())
        per_row = 2  # po dve matrice u redu, da budu krupnije i brojevi čitljiviji
        for start in range(0, len(rows), per_row):
            cols = st.columns(per_row, gap="large")
            for col, (_, r) in zip(cols, rows[start:start + per_row]):
                with col, st.container(border=True):
                    fig = utils.confusion_fig(int(r["tn"]), int(r["fp"]), int(r["fn"]), int(r["tp"]), short(r["algorithm"]))
                    fig.update_layout(height=420, margin=dict(l=20, r=20, t=60, b=20))
                    fig.update_traces(textfont_size=20, selector=dict(type="heatmap"))
                    fig.update_annotations(font_size=20)
                    utils.show_plotly(fig, key=f"cm_{r['algorithm']}")
