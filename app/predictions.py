import datetime as dt
import plotly.graph_objects as go
import streamlit as st
import utils

utils.page_header("🛫 Predikcija leta", "Unesi planirani let i dobij procenu verovatnoće da li će let kasniti 15 ili više minuta pri dolasku.")

mm = utils.model_meta()
final_dir = utils.cfg.PROCESSED_FINAL
meta = utils.read_json(final_dir / "meta.json") if utils.dataset_has_features(final_dir, ("train", "test")) else None
if mm is None or meta is None:
    st.error("Nedostaju završni modeli ili pripremljeni podaci sa 16 atributima. Pokreni pripremu, tuning i završni trening.")
    st.code(
        "python backend/prepare_data.py --mode final\n"
        "python backend/tune_models.py\n"
        "python backend/train_final.py",
        language="bash",
    )
    st.stop()
base = str(final_dir)
lk = utils.prediction_lookups(base)
prior = meta["prior"]

form, result = st.columns([2, 3], gap="large")

# Unos (obicni widget-i, zavisna polja se odmah osvjezavaju kad se promijeni ruta)
with form, st.container(border=True):
    st.subheader("Podaci o letu")
    experiment = st.radio(
        "Eksperiment",
        list(utils.cfg.EXPERIMENTS),
        format_func=lambda key: "Osnovni (12 atributa)" if key == "base" else "Osnovni + TAIL (16 atributa)",
    )
    features = mm["features"][experiment]
    available = utils.available_models(experiment)
    if not available:
        st.error("Modeli za ovaj eksperiment nisu pronađeni. Pokreni `python backend/train_final.py`.")
        st.stop()
    airline = st.selectbox("Avio-kompanija", lk["airlines"])
    c1, c2 = st.columns(2)
    origin = c1.selectbox("Polazni aerodrom", lk["origins"], index=lk["origins"].index("ATL") if "ATL" in lk["origins"] else 0)
    dests = [d for d in lk["dests"] if d != origin]
    dest = c2.selectbox("Odredišni aerodrom", dests, index=dests.index("LAX") if "LAX" in dests else 0)
    flight_date = st.date_input("Datum leta", dt.date(2015, 12, 23), min_value=dt.date(2015, 1, 1), max_value=dt.date(2015, 12, 31),
                                help="Model je treniran na podacima iz 2015. godine; koriste se samo mesec i dan u nedelji.")

    # Tipicne vrijednosti za izabranu rutu (medijane iz trening podataka)
    typical = lk["route"].get((origin, dest))
    dist0 = int(typical["distance"]) if typical else 800
    time0 = int(typical["scheduled_time"]) if typical else 150
    t1, t2 = st.columns(2)
    dep_time = t1.time_input("Planirani polazak (lokalno vreme)", dt.time(17, 30), step=900)
    default_arr = (dt.datetime.combine(flight_date, dep_time) + dt.timedelta(minutes=time0)).time()
    arr_time = t2.time_input("Planirani dolazak (lokalno vreme)", default_arr, step=900, key=f"arr_{origin}_{dest}_{dep_time}")
    d1, d2 = st.columns(2)
    distance = d1.number_input("Udaljenost (milje)", 30, 5000, dist0, key=f"dist_{origin}_{dest}")
    sched = d2.number_input("Planirano trajanje (min)", 20, 800, time0, key=f"time_{origin}_{dest}")
    fl0 = int(lk["flights"].get((origin, dep_time.hour), 10))
    flights_hour = st.number_input("Letova sa polazne lokacije u tom satu", 1, 500, max(fl0, 1), key=f"fl_{origin}_{dep_time.hour}",
                                   help="Gustina saobraćaja: koliko je polazaka planirano sa istog aerodroma u istom satu.")
    tail_values = {feature: float("nan") for feature in utils.cfg.FEATURES_TAIL}
    if experiment == "base_tail":
        no_previous = st.checkbox("Nema poznatog prethodnog leta istog aviona")
        if not no_previous:
            st.markdown("**Podaci o prethodnom letu istog aviona**")
            t1, t2 = st.columns(2)
            tail_values["tail_prev_arrival_delay"] = t1.number_input("Kašnjenje dolaska (min)", -120.0, 1000.0, 0.0)
            tail_values["tail_prev_departure_delay"] = t2.number_input("Kašnjenje polaska (min)", -120.0, 1000.0, 0.0)
            tail_values["tail_prev_was_delayed"] = float(st.checkbox("Prethodni let je kasnio ≥ 15 min"))
            tail_values["tail_hours_since_arrival"] = st.number_input("Sati od dolaska prethodnog leta", 0.0, 72.0, 2.0)
    if not typical:
        st.caption("ℹ️ Ova ruta nije viđena u trening podacima, pa su udaljenost i trajanje podrazumevane vrednosti.")

# Rezultat
row, rates, known = utils.build_flight_row(
    meta, features, airline=airline, origin=origin, dest=dest, flight_date=flight_date, dep_time=dep_time,
    arr_time=arr_time, scheduled_time=sched, distance=distance, flights_hour=flights_hour,
    tail_values=tail_values)

probs = {
    name: float(utils.load_model((experiment, name)).predict_proba(row)[0, 1])
    for name in utils.available_models(experiment)
}

with result:
    default = available.index("Random Forest") if "Random Forest" in available else 0
    chosen = st.radio("Model", available, index=default, horizontal=True)
    p = probs[chosen]
    model_key = utils.MODEL_FILES[experiment][chosen][1]
    thr = mm["thresholds"][experiment].get(model_key)
    ratio = p / prior

    with st.container(border=True):
        c = st.columns([2, 2, 3])
        c[0].metric("Verovatnoća kašnjenja", f"{p:.1%}", help="Procena modela da će let kasniti ≥ 15 min pri dolasku")
        c[1].metric("U odnosu na prosek", f"{ratio:.2f}×", delta=f"prosek: {prior:.1%}", delta_color="off")
        if thr is not None and p >= thr:
            c[2].error(f"🔴 **Povišen rizik**\n\nVerovatnoća je iznad praga odluke ({thr:.0%}).")
        elif ratio >= 0.9:
            c[2].warning("🟡 **Prosečan rizik**\n\nIspod praga odluke, blizu proseka.")
        else:
            c[2].success("🟢 **Ispod prosečan rizik**\n\nVerovatnoća je ispod proseka.")
        st.progress(p, text="Verovatnoća kašnjenja")

    with st.container(border=True,height=300):
        fig = go.Figure(go.Bar(x=list(probs.values()), y=list(probs), orientation="h",
                               marker_color=[utils.MODEL_COLORS[m] for m in probs], text=[f"{v:.1%}" for v in probs.values()], textposition="outside"))
        fig.add_vline(x=prior, line_dash="dot", annotation_text="prosek")
        fig.update_layout(title="Procena po modelima", xaxis_tickformat=".0%", xaxis_range=[0, max(0.6, max(probs.values()) * 1.25)], height=250)
        utils.show_plotly(fig, key="pred_models")

    with st.container(border=True):
        st.markdown("**Od čega zavisi procena** (istorijska stopa kašnjenja iz trening podataka)")
        rc = st.columns(4)
        for col, (name, key, ok) in zip(rc, (("Kompanija", "airline_delay_rate", True), ("Polazni aerodrom", "origin_delay_rate", known["origin"]),
                                             ("Odredišni aerodrom", "dest_delay_rate", known["dest"]), ("Ruta", "route_delay_rate", known["route"]))):
            col.metric(name, f"{rates[key]:.1%}", delta=None if ok else "nepoznato", delta_color="off")
        if not known["route"]:
            st.caption("Za rutu koja nije viđena u treningu koristi se prosečna stopa kašnjenja.")
        with st.expander("Atributi koji ulaze u model"):
            st.dataframe(row.T.rename(columns={0: "vrednost"}))

    acc = None
    comp = utils.read_csv(utils.COMPARISON_CSV)
    if comp is not None and ((comp["experiment"] == experiment) & (comp["algorithm"] == utils.MODEL_FILES[experiment][chosen][1])).any():
        acc = comp.loc[
            (comp["experiment"] == experiment)
            & (comp["algorithm"] == utils.MODEL_FILES[experiment][chosen][1]),
            "roc_auc",
        ].iloc[0]
    st.info(f"**Kako se čitaju rezultati:** {chosen} ima ROC-AUC {f'{acc:.2f}' if acc else '≈ 0,6'} na test skupu: razlikuje rizičnije letove od manje rizičnih, "
            "ali ne može pouzdano da kaže da će konkretan let kasniti. Nema vremenskih podataka (kiša, magla, oluje), pa je procena okvirna. "
            "Nije namenjeno produkcionoj upotrebi.")
