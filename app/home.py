import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import utils as utils

st.set_page_config(page_title="FlightDelay Lab", page_icon="✈️", layout="wide")
utils.apply_style()


def dashboard():
    utils.page_header("✈️ FlightDelay Lab",
        "Predikcija kašnjenja letova (≥ 15 min pri dolasku) Random Forest modelom na ~5,8 miliona letova u SAD (2015).")

    meta = utils.data_meta()
    comp = utils.read_csv(utils.COMPARISON_CSV)
    if comp is not None and "experiment" in comp:
        experiment = st.selectbox("Rezultati eksperimenta", list(utils.cfg.EXPERIMENTS),
            format_func=lambda key: "Osnovni (12 atributa)" if key == "base" else "Osnovni + TAIL (16 atributa)")
        comp = comp[comp["experiment"] == experiment]

    if meta is None:
        st.warning("Podaci još nisu pripremljeni sa osnovnim i TAIL atributima. Pokreni: `python backend/prepare_data.py --mode final`")
    else:
        # --- kartice ---
        models = comp[comp["algorithm"] != "Dummy"] if comp is not None else None
        best = models.sort_values("f1_score", ascending=False).iloc[0] if models is not None and len(models) else None
        c = st.columns(4, gap="small")
        utils.kpi(c[0], "Letova (trening)", f"{meta['n_rows']['train']:,}",
                  help="Broj letova korišćenih za treniranje modela.", delta="jan–sep", delta_color="off")
        utils.kpi(c[1], "Letova (test)", f"{meta['n_rows']['test']:,}",
                  help="Broj letova korišćenih samo za testiranje.", delta="okt–dec", delta_color="off")
        utils.kpi(c[2], "Udeo kašnjenja", f"{meta['delay_rate']['train']:.1%}", help="Udeo kašnjenja na trening skupu",
                  delta=f"test: {meta['delay_rate']['test']:.1%}", delta_color="off")
        if best is not None:
            utils.kpi(c[3], "Najbolji model (F1 score)", f"{best['f1_score']:.3f}", help=f"Najbolji algoritam na test skupu po F1 metrici",
                      delta=best["algorithm"],  delta_color="off")
        else:
            utils.kpi(c[3], "Najbolji model", "—", help="Pokreni backend/train_final.py",
                      delta="nema rezultata", delta_color="off")

    left, right = st.columns(2, gap="small")

    # --- Rezultati modela ---
    with left, st.container(border=True):
        st.subheader("Kvalitet modela na test skupu")
        if comp is None:
            st.info("Rezultati se pojavljuju nakon `python backend/train_final.py`.")
        else:
            base_pr = meta["delay_rate"]["test"] if meta else None
            algorithms = comp["algorithm"].replace({"Dummy": "Dummy Classifier"})
            fig = go.Figure()   # generisanje grafikona
            for metric, label in (("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC")):
                fig.add_bar(name=label, x=algorithms, y=comp[metric],
                            text=comp[metric].round(3), textposition="outside")
            fig.add_hline(y=0.5, line_dash="dash", line_color="#6B7280")
            fig.add_trace(go.Scatter(
                name="ROC-AUC nasumično (0,5)",
                x=[None], y=[None], mode="lines",
                line=dict(color="#6B7280", dash="dash"),
            ))
            if base_pr is not None:
                fig.add_hline(y=base_pr, line_dash="dot", line_color="red")
                fig.add_trace(go.Scatter(
                    name="PR-AUC osnovni model",
                    x=[None], y=[None], mode="lines",
                    line=dict(color="red", dash="dot"),
                ))
            fig.update_layout(barmode="group", yaxis_range=[0, 1], yaxis_title=None, height=421)
            utils.show_plotly(fig, key="home_models")

    # --- Kasnjenje po mesecima ---
    with right, st.container(border=True):
        st.subheader("Kašnjenje po mesecima")
        if meta is None:
            st.info("Potrebni su pripremljeni podaci.")
        else:
            base = str(utils.data_dir())
            frames = [utils.delay_rate_by("month", s, base) for s in ("train", "test")]
            monthly = pd.concat(frames).groupby("month")[["kasni", "letova"]].sum() # spajaju se podaci iz trening i test skupa
            monthly["udeo"] = monthly["kasni"] / monthly["letova"]
            fig = go.Figure(go.Scatter(x=monthly.index, y=monthly["udeo"], mode="lines+markers",
                                       line=dict(width=3, color="#F97316"), fill="tozeroy",
                                       fillcolor="rgba(249,115,22,0.12)"))
            fig.update_layout(yaxis_tickformat=".0%", xaxis=dict(dtick=1, title="Mesec"),
                              yaxis_title="Udeo letova sa kašnjenjem", height=360)
            utils.show_plotly(fig, key="home_months")
            st.caption("Udeo kašnjenja se menja tokom godine, pa se test skup (okt–dec) razlikuje od treninga (jan–sep).")

    # --- Navigacija na dnu ---
    st.subheader("Šta možeš da uradiš")
    cards = [
        ("show_data.py", "🗂️ Pregled podataka", "Uzorak, raspodele i udeo kašnjenja po mesecu, satu, kompaniji, aerodromu i ruti."),
        ("train_evaluate.py", "🧪 Treniranje i evaluacija", "Treniraj model na uzorku, menjaj hiperparametre i prag odluke."),
        ("experiments.py", "📈 Eksperimenti", "Poređenje osnovnih atributa i osnovnih atributa + TAIL."),
        ("feature_importance.py", "🎯 Važnost atributa", "Koji atributi najviše utiču na kašnjenje leta."),
        ("compare_models.py", "⚖️ Poređenje algoritama", "Četiri modela na test skupu za oba eksperimenta."),
        ("predictions.py", "🛫 Predikcija leta", "Unesi let i dobij procenu rizika od kašnjenja."),
    ]

    for row in (cards[:3], cards[3:]):
        cols = st.columns(3)
        for col, (page, label, text) in zip(cols, row):
            with col, st.container(border=True, height=110):
                st.page_link(page, label=label)
                st.caption(text)

    # --- About sekcija ---
    with st.expander("O projektu i ograničenjima"):
        st.markdown(
            """
    **Problem.** Putnici, aerodromi i avio-kompanije žele unapred da procene verovatnoću kašnjenja leta pri dolasku od najmanje 15 minuta.
    Problem je modelovan kao binarna klasifikacija (`is_delayed`), gde se na osnovu informacija dostupnih pre planiranog polaska 
    (datum leta, planirano vreme polaska i dolaska, kompanija, aerodromi, ruta i udaljenost) predviđa da li će let kasniti ili ne.

    **Podaci.** Korišćen je skup US DOT Flight Delays 2015, preuzet sa Kaggle platforme, koji sadrži oko 5,8 miliona letova.
    Podaci su vremenski podeljeni na trening skup koji obuhvata januar–septembar i test skup koji obuhvata oktobar–decembar 2015. godine.

    **Metodologija.** Razvijen je model Random Forest, koji je poređen sa logističkom regresijom i stablom odlučivanja radi procene i poređenja njihovih performansi. 
    Uključeni su i podaci o prethodnom letu istog aviona, kako bi se ispitalo koliko istorija prethodnog leta doprinosi predikciji. 
    Hiperparametri su podešeni na validacionom skupu, dok je test skup korišćen isključivo za konačnu evaluaciju. 
    Korišćena je i OOB procena za dodatnu evaluaciju Random Forest modela.

    **Ograničenja.** Podaci obuhvataju samo letove u SAD tokom 2015. godine, pa rezultati ne moraju biti reprezentativni za druge godine i regione.
    Nisu dostupni meteorološki podaci (kiša, magla, oluje), koji mogu značajno uticati na kašnjenja. Zbog toga model ne obuhvata sve faktore
    koji mogu uticati na kašnjenje i nije namenjen direktnoj produkcionoj upotrebi.
            """)

pages = {
    "Pregled": [
        st.Page(dashboard, title="Početna", icon="🏠", default=True),
    ],
    "Podaci i modeli": [
        st.Page("show_data.py", title="Pregled podataka", icon="🗂️"),
        st.Page("train_evaluate.py", title="Treniranje i evaluacija", icon="🧪"),
        st.Page("experiments.py", title="Eksperimenti", icon="📈"),
    ],
    "Rezultati": [
        st.Page("feature_importance.py", title="Važnost atributa", icon="🎯"),
        st.Page("compare_models.py", title="Poređenje algoritama", icon="⚖️"),
    ],
    "Primena": [
        st.Page("predictions.py", title="Predikcija leta", icon="🛫"),
    ],
}

pg = st.navigation(pages)
pg.run()
