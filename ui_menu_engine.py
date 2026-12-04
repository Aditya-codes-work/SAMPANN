# Streamlit tabs for the brain's v3 side: overview, menu planner, synthetic-data check, Gemini menu benchmark.
# app.py imports this file and calls one function per tab. Everything here runs on the SYNTHETIC v3
# folders (brain/data/synthetic/SYNTHETIC_v3_seed*) except the real forecast and the real side of the
# validation charts, which read data/campus locally.
import json
from pathlib import Path

import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
BRAIN = HERE / "brain"

import feedback  # noqa: E402  (app.py puts brain/ on sys.path)
import menu_engine  # noqa: E402
from utils import OUT_ROOT  # noqa: E402

MEALS = ["breakfast", "lunch", "dinner"]
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # categorical slots 1-3 (fixed order)
SYN_BADGE = "SYNTHETIC (calibrated to the Apr-Sep 2026 campus export). Results here are 'in the simulator', not measured."
REAL_BADGE = "REAL campus data (Apr-Sep 2026 export)."


def badge(synthetic):
    (st.warning if synthetic else st.success)(SYN_BADGE if synthetic else REAL_BADGE)


def v3_folders():
    found = sorted(p.parent for p in (BRAIN / "data" / "synthetic").glob("SYNTHETIC_v3_seed*/meals.csv"))
    return [str(p.relative_to(BRAIN)) for p in found]


def pick_folder(key):
    folders = v3_folders()
    if not folders:
        st.error("No SYNTHETIC v3 data yet. Run: cd brain && python synth_generate.py")
        return None
    default = next((i for i, f in enumerate(folders) if f.endswith("seed7")), 0)
    return st.selectbox("Synthetic world (seed / scenario)", folders, index=default, key=key)


@st.cache_data(show_spinner=False)
def load_v3(folder, stamp):
    return menu_engine.load(folder)


def stamp(folder):
    return sum(p.stat().st_mtime for p in (BRAIN / folder).glob("*.csv"))


def read_csv(path):
    return pd.read_csv(path) if Path(path).exists() else None


# ------------------------------------------------------------------ overview
def show_overview():
    st.subheader("The loop")
    st.graphviz_chart("""
digraph {
  rankdir=LR; node [shape=box, style="rounded", fontname="Helvetica"];
  hist [label="Historical records\\n(real export Apr-Sep +\\nsynthetic layers)"];
  log [label="Log today\\n(registers, photos)"];
  fc [label="Forecast\\nheadcount, plate waste"];
  sc [label="Dish scores\\n(Bayesian, with bands)"];
  opt [label="Optimiser\\nweekly / monthly menu\\n+ cook kg per hall"];
  staff [label="Staff edits\\n(lock, swap, approve)"];
  hist -> fc; hist -> sc; log -> hist; fc -> opt; sc -> opt; opt -> staff; staff -> log [label=" served, logged"];
  staff -> sc [label=" rejections"];
}""")
    st.caption("Every Sunday: the week's records are logged, scores and forecast update, next week is re-planned.")
    c1, c2, c3 = st.columns(3)
    champ = BRAIN / "models" / "campus" / "waste_champion.json"
    if champ.exists():
        c = json.loads(champ.read_text())
        c1.metric("Real forecast: plate waste WAPE", f"{c['plate_waste_kg']['wape']:.3f}", help=c["plate_waste_kg"]["model"])
        c2.metric("Real forecast: leftover WAPE", f"{c['leftover_kg']['wape']:.3f}", help=c["leftover_kg"]["model"])
    else:
        c1.info("Real forecast not trained yet: cd brain && python waste_model.py")
    ev = read_csv(OUT_ROOT / "outputs" / "SYNTHETIC_v3_menu_eval" / "sim_by_seed.csv")
    if ev is not None:
        red = ev["reduction_vs_historical_pct"]
        c3.metric("Menu engine vs historical menu (in the simulator)", f"-{red.mean():.1f}% waste",
                  help=f"range {red.min():.1f}% to {red.max():.1f}% across {len(ev)} seeds")
    st.subheader("One timeline: real April to September, synthetic October to November")
    real = BRAIN / "data" / "campus" / "waste_meals.csv"
    folders = v3_folders()
    if real.exists() and folders:
        r = pd.read_csv(real).groupby("date")["plate_waste_kg"].sum().rename("Real (export)")
        s = pd.read_csv(BRAIN / folders[0] / "campus_meals.csv")
        s = s[s["date"] >= "2026-10-01"].groupby("date")["plate_waste_kg"].sum().rename("Synthetic (Oct-Nov)")
        both = pd.concat([r, s], axis=1)
        both.index = pd.to_datetime(both.index)
        st.line_chart(both, y_label="campus plate waste, kg per day", color=[BLUE, ORANGE])
        st.caption("October and November are synthetic until the caterer's export for them arrives.")
    else:
        st.info("Needs brain/data/campus/waste_meals.csv (local) and a v3 synthetic folder.")


# ------------------------------------------------------------------ menu planner
def show_menu_planner(cfg):
    st.subheader("Menu planner")
    folder = pick_folder("mp_folder")
    if not folder:
        return
    d = load_v3(folder, stamp(folder))
    badge(d["synthetic"])
    last = d["meals"]["date"].max()
    c1, c2, c3 = st.columns([1, 1, 2])
    mode = c1.radio("Plan", ["Week", "Month"], horizontal=True)
    nxt = (pd.Timestamp(last) + pd.Timedelta(days=1))
    if mode == "Week":
        start = c2.date_input("First day", nxt).strftime("%Y-%m-%d")
    else:
        month = c2.text_input("Month (YYYY-MM)", (nxt + pd.Timedelta(days=2)).strftime("%Y-%m"))
    c3.caption(f"Data in this world runs to {last}. A week is firm; a month is four or five weekly "
               "blocks where only the first is firm and the rest are re-planned every Sunday.")
    e = cfg["menu_engine"]
    with st.expander("Rules"):
        r1, r2, r3 = st.columns(3)
        window = r1.number_input("Repeat window (days, same meal)", 1, 14, e["repeat_window_days"])
        dw = r2.slider("Popularity weight (kg eaten vs kg wasted)", 0.0, 1.0, float(e["demand_weight"]), 0.05)
        cap = r3.number_input("Weekly cost cap, INR (0 = off)", 0, 10_000_000, 0, step=50_000)
        consec = r1.checkbox("No dish on two days in a row", e["no_consecutive_days"])
        protein = r2.checkbox("Protein dish at lunch and dinner", True)
    dishes = sorted(d["production"]["dish"].unique())
    l1, l2 = st.columns(2)
    bans = l1.multiselect("Never serve (ban)", dishes)
    lock_text = l2.text_area("Lock dishes, one per line: date, meal, dish", placeholder="2026-12-02, lunch, Rajma masala")
    locks = []
    for line in lock_text.splitlines():
        if line.strip():
            try:
                locks.append(menu_engine.parse_lock(line))
            except ValueError:
                st.error(f"Can't read lock line: {line}")
    overrides = {"repeat_window_days": int(window), "demand_weight": float(dw), "no_consecutive_days": consec,
                 "weekly_cost_cap_inr": float(cap) or None,
                 "protein_meals": e["protein_meals"] if protein else []}
    if st.button("Plan", type="primary"):
        with st.spinner("Scoring dishes and solving..."):
            try:
                if mode == "Week":
                    menu, rep = menu_engine.plan(folder, start, 7, d=d, locks=locks, bans=bans, overrides=overrides)
                    reps = [rep]
                else:
                    cfg2 = json.loads(json.dumps(cfg))
                    cfg2["menu_engine"].update(overrides)
                    menu, reps = menu_engine.plan_month(folder, month, d=d, cfg=cfg2, locks=locks, bans=bans)
                st.session_state["mp"] = {"menu": menu, "reps": reps, "folder": folder}
            except SystemExit as ex:
                st.error(str(ex))
    res = st.session_state.get("mp")
    if not res or res["folder"] != folder:
        return
    menu, reps = res["menu"], res["reps"]
    viol = {}
    for r in reps:
        for k, v in r["violations"].items():
            viol[k] = viol.get(k, 0) + v
    breaks = [b for r in reps for b in r["rule_breaks"]]
    a, b_, c = st.columns(3)
    a.metric("Rule violations in the final menu", sum(viol.values()))
    b_.metric("Rules the data forced a break on", len(breaks), help="; ".join(x["rule"] for x in breaks) or "none")
    c.metric("Expected waste (plate + pot), kg", f"{menu['expected_waste_kg'].sum():,.0f}")
    grid = menu.groupby(["date", "meal"])["dish"].apply(lambda s: ", ".join(s)).unstack().reindex(columns=MEALS)
    if "block" in menu.columns:
        grid.insert(0, "block", menu.groupby("date")["block"].first())
    st.dataframe(grid, use_container_width=True)
    with st.expander("Cook plan per dish (kg) and per hall"):
        cols = ["date", "meal", "dish", "category", "staple", "headcount_p50", "served_p50_kg", "served_p80_kg",
                "cook_kg", "expected_pot_leftover_kg", "expected_bin_kg", "waste_g_per_head", "waste_g_band90",
                "times_served_before"] + [x for x in menu.columns if x.startswith("cook_kg_")]
        st.dataframe(menu[[x for x in cols if x in menu.columns]], hide_index=True, use_container_width=True)
        st.download_button("Download plan (CSV)", menu.to_csv(index=False), "menu_plan.csv", "text/csv")
    with st.expander("Staff review: untick dishes to remove, then approve"):
        rev = menu[~menu["staple"]][["date", "meal", "dish"]].assign(keep=True)
        edited = st.data_editor(rev, hide_index=True, key="mp_editor", use_container_width=True)
        if st.button("Approve (removed dishes are remembered and penalised next time)"):
            gone = edited[~edited["keep"]]
            rows = [{"month": r.date[:7], "date": r.date, "meal": r.meal, "old_dish": r.dish, "new_dish": "",
                     "action": "remove", "reason": "staff review in app"} for r in gone.itertuples()]
            if rows:
                feedback.add_menu_edits(d["data_dir"], d["synthetic"], rows)
            st.success(f"Approved. {len(rows)} removal(s) saved as feedback.")
    show_log_and_replan(folder, d, menu)
    show_scores(menu, d, folder)
    show_eval(folder)


def show_log_and_replan(folder, d, menu):
    with st.expander("Close the loop: serve a day in the simulator, log it, re-plan"):
        st.caption("Writes the simulated register for that day into this SYNTHETIC folder (meals.csv, "
                   "production.csv), then plans the 7 days after it. Real registers go in the 'Log actuals' tab.")
        days = sorted(menu["date"].unique())
        day = st.selectbox("Day to serve and log", days, key="loop_day")
        if st.button("Serve, log and re-plan"):
            import numpy as np
            from menu_sim import realize
            from synth_generate import Simulator
            sim = Simulator.from_folder(folder)
            mr, pr = realize(sim, menu[menu["date"] == day][["date", "meal", "dish"]], np.random.default_rng())
            menu_engine.log_day(folder, mr, pr)
            load_v3.clear()
            d2 = menu_engine.load(folder)
            nxt = (pd.Timestamp(day) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            new, _ = menu_engine.plan(folder, nxt, 7, d=d2, write=False)
            old = menu[menu["date"] >= nxt]
            changed = (set(map(tuple, new[["date", "meal", "dish"]].values)) ^ set(map(tuple, old[["date", "meal", "dish"]].values)))
            st.success(f"Logged {day}: bin {sum(r['bin_kg'] for r in mr):.0f} kg, pot leftover "
                       f"{sum(r['leftover_kg'] for r in pr):.0f} kg. Re-planned from {nxt}: "
                       f"{len(changed) // 2 if changed else 0} dish slot(s) changed.")
            st.dataframe(new.groupby(["date", "meal"])["dish"].apply(", ".join).unstack().reindex(columns=MEALS),
                         use_container_width=True)


def show_scores(menu, d, folder):
    with st.expander("Dish scores (waste per diner, with 90% band)"):
        start = menu["date"].min()
        sc = menu_engine.dish_scores(d, start, menu_engine.load_config())
        sc = sc.assign(waste_g=(1000 * sc["waste_ph"]).round(2), served_g=(1000 * sc["served_ph"]).round(1))
        meal = st.selectbox("Meal", MEALS, index=1, key="sc_meal")
        show = sc[sc["meal"] == meal].sort_values(["category", "waste_g"])
        st.dataframe(show[["category", "dish", "times_served", "waste_g", "waste_g_lo90", "waste_g_hi90", "served_g",
                           "rejections"]].round(2), hide_index=True, use_container_width=True)
        st.caption("A dish served few times stays close to its category average (wide band); "
                   "one served often has a narrow band around its own record.")


def show_eval(folder):
    out = OUT_ROOT / "outputs"
    ev = read_csv(out / "SYNTHETIC_v3_menu_eval" / "sim_by_seed.csv")
    rp = read_csv(out / Path(folder).name / "menu_engine" / "replay_weekly.csv")
    with st.expander("How good is the engine? (in the simulator)", expanded=False):
        if ev is not None:
            st.write("**Optimised vs historical vs random valid menus, 8 weeks (5 Oct - 29 Nov), by seed**")
            st.dataframe(ev, hide_index=True, use_container_width=True)
            rep = out / "SYNTHETIC_v3_menu_eval" / "sim_report.md"
            if rep.exists():
                st.markdown(rep.read_text().split("## By seed")[0])
        else:
            st.info("Run: cd brain && python menu_sim.py evaluate")
        if rp is not None:
            st.write("**Loop replay: plan a week, serve it, log it, re-plan (expected waste per week, kg)**")
            ch = rp.set_index("week")[["engine_expected_waste_kg", "historical_expected_waste_kg"]]
            ch.columns = ["Engine (planned each Sunday)", "Historical menu"]
            st.bar_chart(ch, stack=False, color=[BLUE, ORANGE], y_label="kg per week")
            st.dataframe(rp, hide_index=True, use_container_width=True)


# ------------------------------------------------------------------ is the synthetic data honest?
def show_synth_check(cfg):
    st.subheader("Is the synthetic data honest?")
    badge(True)
    out = OUT_ROOT / "outputs" / "SYNTHETIC_v3_validation"
    rep = out / "validation_report.md"
    if not rep.exists():
        st.info("Run: cd brain && python synth_validate.py   (needs data/campus locally)")
        return
    st.caption("The generator was calibrated on real April-June only and tested on real July-September.")
    ser = read_csv(out / "series_daily.csv")
    if ser is not None:
        ser["date"] = pd.to_datetime(ser["date"])
        t = st.radio("Series", ["plate_waste_kg", "leftover_kg"], horizontal=True)
        show = ser.set_index("date")[[f"real_{t}", f"syn_{t}"]]
        show = show[show.index >= "2026-04-01"]
        show.columns = ["Real (export)", "Synthetic"]
        st.line_chart(show, color=[BLUE, ORANGE], y_label="kg per day, campus")
    a, b, c = st.columns(3)
    auc = read_csv(out / "classifier_auc.csv")
    ts = read_csv(out / "tstr.csv")
    dist = read_csv(out / "dist_checks.csv")
    if auc is not None:
        a.metric("Real-vs-synthetic classifier AUC", f"{auc['auc_mean'].mean():.2f}", help="0.5 = can't tell them apart")
    if ts is not None:
        x = ts[(ts["target"] == "plate_waste_kg") & (ts["model"] == "xgboost")].groupby("train_set")["wape_real_jul_sep"].mean()
        if len(x):
            b.metric("Plate waste WAPE on real Jul-Sep, trained on synthetic only", f"{x.get('train on synthetic only (TSTR)', float('nan')):.3f}",
                     delta=f"{x.get('train on synthetic only (TSTR)', 0) - x.get('train on real (Apr-Jun)', 0):+.3f} vs trained on real",
                     delta_color="inverse")
    if dist is not None:
        term = dist[dist["term"] == "term"]
        c.metric("Term-day means within 10% of real", f"{int(term['within_10pct'].sum())} of {len(term)}")
    st.markdown(rep.read_text())
    with st.expander("Assumptions (config.yaml synthetic_v3)"):
        st.json(cfg["synthetic_v3"], expanded=False)


# ------------------------------------------------------------------ Gemini menu benchmark
def show_gemini_menu(cfg):
    st.subheader("Compare menus with Gemini")
    folder = pick_folder("gm_folder")
    if not folder:
        return
    badge(True)
    st.caption("Same SYNTHETIC inputs for both (history summary, slots, rules, allowed dishes, forecast "
               "headcount); both scored by the same independent checks. Agreement with an LLM is not ground truth.")
    import gemini_menu
    d = load_v3(folder, stamp(folder))
    last = d["meals"]["date"].max()
    default = (pd.Timestamp(last) - pd.Timedelta(days=6)).strftime("%Y-%m-%d")
    start = st.text_input("Week to compare (needs synthetic actuals for the forecast score)", default)
    key = None
    try:
        key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        pass
    offline = st.toggle("Offline (cached answers only)", value=not bool(key or gemini_menu.get_api_key()))
    if st.button("Compare", type="primary"):
        with st.spinner("Planning and asking Gemini (cached after the first time)..."):
            try:
                table, det = gemini_menu.compare(folder, start, key=key, offline=offline, cfg=cfg)
                st.session_state["gm"] = (table, det)
            except gemini_menu.GeminiError as ex:
                st.error(str(ex))
    res = st.session_state.get("gm")
    if not res:
        return
    table, det = res
    st.caption(f"Gemini: {det['model_version']}{' (cached)' if det['cached'] else ''}")
    st.dataframe(table.set_index("method").T, use_container_width=True)
    c1, c2 = st.columns(2)
    for col, name, m in [(c1, "SAMPANN engine", det["our_menu"]), (c2, "Gemini", det["gemini_menu"])]:
        col.write(f"**{name}**")
        col.dataframe(m.groupby(["date", "meal"])["dish"].apply(", ".join).unstack().reindex(columns=MEALS),
                      use_container_width=True)
    f = det["actual"].merge(det["our_forecast"], on=["date", "meal"], suffixes=("", "_engine")).merge(
        det["gemini_forecast"], on=["date", "meal"], how="left", suffixes=("", "_gemini"))
    f = f.groupby("date")[["plate_waste_kg", "plate_waste_kg_engine", "plate_waste_kg_gemini"]].sum()
    f.columns = ["Synthetic actual", "SAMPANN forecast", "Gemini forecast"]
    f.index = pd.to_datetime(f.index)
    st.line_chart(f, color=["#666666", BLUE, ORANGE], y_label="plate waste, kg per day")
    with st.expander("Prompt sent to Gemini"):
        st.code(det["prompt"][:20000])
