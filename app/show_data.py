import pandas as pd
import plotly.express as px
import streamlit as st
import utils as utils

utils.page_header("🗂️ Pregled podataka", "Istraživanje pripremljenih skupova (Parquet): uzorak, raspodele i udeo kašnjenja po grupama.")

base = utils.data_dir()
utils.need(base / "train.parquet", "python backend/prepare_data.py --mode final")
if not utils.dataset_has_features(base, ("train", "val", "test") if base == utils.cfg.PROCESSED_DEV else ("train", "test")):
    st.error("Parquet fajlovi nemaju svih 16 aktivnih atributa. Regeneriši podatke komandom `python backend/prepare_data.py --mode final`.")
    st.stop()
meta = utils.data_meta()
utils.need(base / "meta.json", "python backend/prepare_data.py --mode final")

# --- Prikaz ---
splits = [s for s in ("train", "val", "test") if (base / f"{s}.parquet").exists()] # koji parquet fajlovi postoje
split = st.radio("Skup podataka", splits, format_func=utils.SPLIT_NAMES.get, horizontal=True)
path = str(base / f"{split}.parquet")
st.caption(f"Folder: `{base.name}` · režim pripreme: **{meta.get('mode')}**")
display_columns = tuple(dict.fromkeys(utils.FEATURES + [utils.TARGET, "airline", "origin", "dest", "route", "_arrival_delay"]))

# --- Kartice ---
c = st.columns(5)
utils.kpi(c[0], "Broj letova", f"{meta['n_rows'][split]:,}")
utils.kpi(c[1], "Udeo kašnjenja", f"{meta['delay_rate'][split]:.1%}", help="Kašnjenje pri dolasku ≥ 15 min")
utils.kpi(c[2], "Kompanija", len(meta["target_encoding"]["airline"]), help="Broj različitih avio-kompanija u trening podacima")
utils.kpi(c[3], "Polaznih aerodroma", len(meta["target_encoding"]["origin"]), help="Broj različitih polaznih aerodroma u trening podacima")
utils.kpi(c[4], "Ruta (u treningu)", f"{len(meta['target_encoding']['route']):,}")

# --- Tabovi ---
tab_sample, tab_group, tab_quality = st.tabs(["Uzorak", "Kašnjenje po grupama", "Kvalitet podataka"])

# --- Uzorak ---
with tab_sample:
    rows = st.slider("Broj prikazanih redova", 10, 500, 100, step=10)
    sample = utils.load_sample(path, display_columns, 5_000)
    utils.show_df(sample.head(rows))
    with st.expander("Rečnik kolona"):
        st.table(pd.DataFrame({"Kolona": list(utils.COLUMN_DESCRIPTIONS), "Opis": list(utils.COLUMN_DESCRIPTIONS.values())}).set_index("Kolona"))

# --- Kasnjenje po grupama ---
with tab_group:
    dims = {"Mesec": ("month", "ordered"), "Dan u nedelji": ("day_of_week", "ordered"), "Sat polaska": ("dep_hour", "ordered"),
            "Avio-kompanija": ("airline", "category"), "Polazni aerodrom": ("origin", "category"),
            "Odredišni aerodrom": ("dest", "category"), "Ruta": ("route", "category")}
    name = st.radio("Grupisanje po", list(dims), horizontal=True)
    column, kind = dims[name]
    df = utils.delay_rate_by(column, split, str(base))
    overall = meta["delay_rate"][split]

    if kind == "ordered":
        df = df.sort_values(column)
        x = df[column].map(utils.DAY_NAMES) if column == "day_of_week" else df[column]
        fig = px.bar(df, x=x, y="udeo_kasnjenja", hover_data={"letova": ":,"}, labels={"x": name, "udeo_kasnjenja": "Udeo kašnjenja"})
        fig.update_traces(marker_color="#F97316")
    else:
        c1, c2, c3 = st.columns(3)
        min_flights = c1.number_input("Minimalan broj letova", 1, 1_000_000, 1000 if column != "route" else 300, step=100,
                                      help="Grupe sa malo letova imaju nepouzdan udeo.")
        top_n = c2.slider("Broj prikazanih", 5, len(meta["target_encoding"]["airline"]) if column == "airline" else 100, 5)
        order = c3.radio("Prikaži", ["Najviše kašnjenja", "Najmanje kašnjenja"], horizontal=True)
        df = df[df["letova"] >= min_flights].sort_values("udeo_kasnjenja", ascending=(order == "Najmanje kašnjenja")).head(top_n)
        df = df.sort_values("udeo_kasnjenja", ascending=(order == "Najviše kašnjenja"))
        fig = px.bar(df, x="udeo_kasnjenja", y=df[column].astype(str), orientation="h", hover_data={"letova": ":,"},
                     labels={"udeo_kasnjenja": "Udeo kašnjenja", "y": name})
        fig.update_traces(marker_color="#F97316")
        fig.add_vline(x=overall, line_dash="dot", annotation_text="prosek", line_color="white")
    fig.update_layout(title=f"Udeo kašnjenja po: {name.lower()} ({utils.SPLIT_NAMES[split].lower()} skup)", height=480)
    (fig.update_yaxes if kind == "ordered" else fig.update_xaxes)(tickformat=".0%")
    if kind == "ordered":
        fig.add_hline(y=overall, line_dash="dot", annotation_text="prosek", line_color="white")
    utils.show_plotly(fig, key="group")

# --- Kvalitet ---
with tab_quality:
    sample = utils.load_sample(path, display_columns, 50_000)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Nedostajuće vrednosti (uzorak 50 000 redova)**")
        miss = sample.isna().sum().rename("nedostaje").to_frame()
        miss["tip"] = sample.dtypes.astype(str)
        st.dataframe(miss)
        st.caption("Posle čišćenja ne bi trebalo da ima praznina u kolonama koje ulaze u model.")
    with c2:
        st.markdown("**Meseci u ovom skupu**")
        months = sorted(utils.delay_rate_by("month", split, str(base))["month"].tolist())
        st.write(", ".join(map(str, months)))
        st.markdown("**Čišćenje podataka**")
        st.markdown("- izbačeni otkazani i preusmereni letovi\n- izbačeni redovi bez kašnjenja pri dolasku, trajanja ili udaljenosti\n"
                    "- numeričke šifre aerodroma pretvorene u IATA kodove (BTS tabela), redovi bez IATA kodova izbačeni\n"
                    "- atributi koji otkrivaju ishod (stvarno vreme polaska, trajanje leta i sl.) se ne koriste")
    st.markdown("**Statistika numeričkih atributa (uzorak)**")
    st.dataframe(sample[utils.FEATURES].describe().T.round(3))
