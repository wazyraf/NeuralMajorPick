"""
CS2 Predictor V5 — Self-Growing Season Predictor, Veto Studio, Backtest Lab & HLTV Fantasy.
100% local execution. Zero API keys, zero external network calls, zero telemetry.
"""

from __future__ import annotations

import datetime as dt
import io
import os
import re

import numpy as np
import pandas as pd
import streamlit as st

from src.data_importer import (
    add_tournament_to_registry,
    append_matches_dedup,
    archive_fantasy_actuals,
    build_hltv_prompts,
    upsert_map_pools,
    upsert_team_snapshots,
)
from src.fantasy_optimizer import (
    fit_fantasy_model_from_past,
    load_fantasy_players,
    optimize_fantasy_lineups,
    score_fantasy_players,
    validate_fantasy_pool,
)
from src.model_v5 import (
    fit_v5_ensemble,
    predict_match_v5,
    run_event_backtest_v5,
    simulate_playoffs_v5,
    simulate_swiss_v5,
)
from src.tournament_registry import (
    get_event_by_id,
    get_stage_config,
    list_events,
    load_tournament_registry,
)
from src.v4_inference import (
    ACTIVE_MAPS,
    build_singapore_teams_df,
    load_map_pool,
    load_matches_clean,
    pick_10_slots,
)

st.set_page_config(
    page_title="CS2 Predictor V5 — Self-Growing Season Engine",
    page_icon="🎯",
    layout="wide",
)

# Subtle clean dark-card polish (pure local CSS, no external fonts/CDNs)
st.markdown(
    """
    <style>
    .v5-banner {
        padding: 0.9rem 1.2rem;
        border-radius: 10px;
        background: linear-gradient(90deg, rgba(245,158,11,0.14) 0%, rgba(30,41,59,0.45) 100%);
        border: 1px solid rgba(245,158,11,0.30);
        margin-bottom: 1rem;
    }
    .v5-pill {
        display: inline-block;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.80rem;
        font-weight: 600;
        background: rgba(245,158,11,0.18);
        color: #FBBF24;
        margin-right: 0.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _file_sig(path: str) -> tuple[str, float, int]:
    if not path or not os.path.exists(path):
        return (path or "", 0.0, 0)
    stt = os.stat(path)
    return (os.path.abspath(path), float(stt.st_mtime), int(stt.st_size))


def _dir_sig(data_dir: str = "data") -> tuple[tuple[str, float, int], ...]:
    if not os.path.isdir(data_dir):
        return ()
    sigs = []
    for fname in sorted(os.listdir(data_dir)):
        if fname.endswith(".csv"):
            sigs.append(_file_sig(os.path.join(data_dir, fname)))
    return tuple(sigs)


def _parse_pairs(raw_text: str, expected_count: int | None = None) -> tuple[tuple[str, str], ...] | None:
    pairs: list[tuple[str, str]] = []
    for line in raw_text.splitlines():
        if " vs " in line:
            a, b = line.split(" vs ", 1)
            if a.strip() and b.strip():
                pairs.append((a.strip(), b.strip()))
    if not pairs:
        return None
    if expected_count is not None and len(pairs) != expected_count:
        return None
    return tuple(pairs)


def update_map_pool_csv(
    csv_path: str,
    team_a: str,
    team_b: str,
    map_results: list[tuple[str, str]],
) -> None:
    if not map_results or not os.path.exists(csv_path):
        return
    mdf = pd.read_csv(csv_path)
    for map_name, map_winner in map_results:
        for team, won in [(team_a, map_winner == team_a), (team_b, map_winner == team_b)]:
            mask = (
                (mdf["team"].astype(str).str.strip().str.lower() == team.strip().lower())
                & (mdf["map"].astype(str).str.strip() == map_name)
            )
            if mask.any():
                idx = mdf[mask].index[-1]
                old_cnt = int(mdf.loc[idx, "maps_played"])
                old_wr = float(mdf.loc[idx, "map_winrate"])
                old_wins = round(old_cnt * old_wr)
                new_cnt = old_cnt + 1
                new_wins = old_wins + (1 if won else 0)
                mdf.loc[idx, "maps_played"] = new_cnt
                mdf.loc[idx, "map_winrate"] = round(new_wins / new_cnt, 4)
            else:
                new_row = {
                    "team": team,
                    "map": map_name,
                    "maps_played": 1,
                    "map_winrate": 1.0 if won else 0.0,
                }
                if "snapshot_date" in mdf.columns:
                    new_row["snapshot_date"] = str(dt.date.today())
                mdf = pd.concat([mdf, pd.DataFrame([new_row])], ignore_index=True)
    mdf.to_csv(csv_path, index=False)


@st.cache_data(show_spinner="Antrenare V5 Ensemble (Logistic + GBDT) și simulare turneu...")
def cached_v5_bundle(
    data_dir_sig: tuple[tuple[str, float, int], ...],
    matches_path: str,
    stats_path: str,
    map_pool_path: str,
    as_of_date: str,
    event_name: str,
    active_stage: str,
    stage_type: str,
    teams_tuple: tuple[str, ...],
    pairs_tuple: tuple[tuple[str, str], ...] | None,
    map_weight: float,
    n_sims: int,
    overqual_cap: float,
    overqual_mult: float,
    grand_final_format: str = "BO5",
):
    _ = data_dir_sig  # cache invalidation key
    matches_df = load_matches_clean(matches_path)
    train_df = matches_df[matches_df["date_dt"] < pd.to_datetime(as_of_date)].copy().reset_index(drop=True)

    # Train V5 Ensemble using unified snapshots directory (`data`) + dated map pools if present
    dated_mp = "data/map_pools.csv" if os.path.exists("data/map_pools.csv") else map_pool_path
    model = fit_v5_ensemble(train_df, stats_sources="data", map_pool_csv=dated_mp)

    # Prefer unified team_snapshots.csv merged with stats_path for team metadata
    effective_stats = stats_path if os.path.exists(stats_path) else "data/team_snapshots.csv"
    teams_df = build_singapore_teams_df(
        effective_stats,
        train_df,
        teams_list=list(teams_tuple),
        as_of_date=as_of_date,
    )
    effective_mp = map_pool_path if os.path.exists(map_pool_path) else "data/map_pools.csv"
    map_pool = load_map_pool(effective_mp, teams_df, as_of_date=as_of_date)

    pairings = list(pairs_tuple) if pairs_tuple else None
    if stage_type == "playoffs":
        sim_df, r1_df = simulate_playoffs_v5(
            model=model,
            teams_df=teams_df,
            stats_sources="data",
            as_of_date=as_of_date,
            map_pool=map_pool,
            map_weight=map_weight,
            n_sims=n_sims,
            qf_pairings=pairings,
            grand_final_format=grand_final_format,
            map_pool_csv=dated_mp,
        )
        picks = {}
    else:
        sim_df, r1_df = simulate_swiss_v5(
            model=model,
            teams_df=teams_df,
            stats_sources="data",
            as_of_date=as_of_date,
            map_pool=map_pool,
            map_weight=map_weight,
            n_sims=n_sims,
            overqual_cap=overqual_cap,
            overqual_mult=overqual_mult,
            stage=active_stage,
            r1_pairings=pairings,
            map_pool_csv=dated_mp,
        )
        picks = pick_10_slots(sim_df)

    ev_logged = matches_df[
        matches_df["event_name"].astype(str).str.contains(event_name.split()[0], case=False, na=False)
    ].drop(columns=["date_dt"], errors="ignore").reset_index(drop=True)

    return {
        "matches_df": matches_df,
        "model": model,
        "teams_df": teams_df,
        "map_pool": map_pool,
        "sim_df": sim_df,
        "r1_df": r1_df,
        "picks": picks,
        "ev_logged": ev_logged,
        "dated_mp": dated_mp,
    }


@st.cache_data(show_spinner="Calibrare model Fantasy și optimizare lineup-uri...")
def cached_fantasy_bundle(
    fantasy_sig: tuple[str, float, int],
    past_fantasy_sig: tuple[str, float, int],
    sim_df: pd.DataFrame,
    budget_val: int,
    qual_w: float,
    team_pull: float,
    min_qual_filter: float,
):
    fantasy_csv = fantasy_sig[0]
    past_csv = past_fantasy_sig[0]
    learned_weights, n_past_rows = fit_fantasy_model_from_past(past_csv)
    raw_players = load_fantasy_players(fantasy_csv) if os.path.exists(fantasy_csv) else pd.DataFrame()
    if raw_players.empty:
        return learned_weights, n_past_rows, pd.DataFrame(), {}, pd.DataFrame()

    sim_for_fantasy = sim_df.copy()
    if "Qual %" not in sim_for_fantasy.columns and "SF %" in sim_for_fantasy.columns:
        sim_for_fantasy["Qual %"] = sim_for_fantasy["SF %"]
        sim_for_fantasy["3-0 %"] = sim_for_fantasy["Champion %"]
        sim_for_fantasy["3-1/3-2 %"] = np.maximum(0.0, sim_for_fantasy["SF %"] - sim_for_fantasy["Champion %"])
        sim_for_fantasy["0-3 %"] = np.maximum(0.0, 100.0 - sim_for_fantasy["SF %"])

    scored_players = score_fantasy_players(
        raw_players,
        sim_for_fantasy,
        learned_weights=learned_weights,
        qual_bonus_weight=qual_w,
        team_pull_strength=team_pull,
    )
    filtered_players = scored_players[scored_players["Team Qual %"] >= min_qual_filter].reset_index(drop=True)
    lineups = optimize_fantasy_lineups(
        filtered_players,
        budget=int(budget_val),
        team_size=5,
        max_per_team=2,
        pool_top_n=24,
    )
    return learned_weights, n_past_rows, filtered_players, lineups, raw_players


# ======================== SIDEBAR (LEAN & CLEAN) ========================
registry = load_tournament_registry()
events = list_events(registry)
event_names = {ev["id"]: ev["name"] for ev in events}

with st.sidebar:
    st.markdown("### 🎯 CS2 Predictor V5")
    st.caption("100% Local • Zero API Keys • Zero Telemetrie")

    selected_event_id = st.selectbox(
        "Turneu activ",
        options=[ev["id"] for ev in events],
        format_func=lambda eid: event_names.get(eid, eid),
        index=0,
    )
    active_event = get_event_by_id(registry, selected_event_id)
    stage_names = list(active_event.get("stages", {}).keys())
    default_stage_idx = 1 if "Stage 2" in stage_names else 0
    active_stage = st.selectbox("Etapa (Stage)", stage_names, index=default_stage_idx)
    stage_cfg = get_stage_config(active_event, active_stage)
    stage_type = str(stage_cfg.get("type", "swiss")).lower()
    stage_key = f"{selected_event_id}__{active_stage}"

    as_of_date = st.text_input(
        "Data cutoff (strict < data)",
        stage_cfg.get("default_as_of_date", "2026-11-28"),
        key=f"cutoff_{stage_key}",
    )

    st.divider()
    st.markdown("#### Simulare & Veto")
    map_weight = st.slider("Pondere Map Pool / Veto", 0.0, 0.70, 0.25, 0.05)
    n_sims = st.select_slider("Simulări Monte Carlo", options=[2000, 5000, 10000, 20000], value=10000)

    overqual_cap = 85.0
    overqual_mult = 1.2
    gf_format = str(stage_cfg.get("grand_final_format", "BO5"))
    if stage_type == "playoffs":
        gf_format = st.selectbox("Format Grand Final", ["BO3", "BO5"], index=1 if gf_format == "BO5" else 0)
    else:
        with st.expander("Setări avansate Pick'Em"):
            overqual_cap = st.slider("Prag p_qual penalizare 3-0 (%)", 60.0, 95.0, 85.0, 1.0)
            overqual_mult = st.slider("Intensitate penalizare 3-0", 0.0, 3.0, 1.2, 0.1)

    with st.expander("Echipe, Pairings & Căi fișiere"):
        matches_path = st.text_input("Meciuri", active_event.get("matches_csv", "data/matches.csv"), key=f"m_{selected_event_id}")
        stats_path = st.text_input("Stats VRS / Snapshots", active_event.get("stats_csv", "data/vrs_team_stats_singapore.csv"), key=f"s_{selected_event_id}")
        map_pool_path = st.text_input("Map Pool", active_event.get("map_pool_csv", "data/map_pool_singapore.csv"), key=f"mp_{selected_event_id}")
        fantasy_path = st.text_input("Fantasy Jucători", active_event.get("fantasy_players_csv", "data/fantasy_players_singapore.csv"), key=f"fp_{selected_event_id}")
        past_fantasy_path = st.text_input("Fantasy Istoric", active_event.get("fantasy_past_csv", "data/fantasy_past_events.csv"), key=f"fpe_{selected_event_id}")

        default_seeds = stage_cfg.get("seeds", [])
        teams_text = st.text_area("Echipe (una pe linie)", value="\n".join(default_seeds), height=140, key=f"teams_{stage_key}")
        default_pairs = stage_cfg.get("qf_pairings" if stage_type == "playoffs" else "r1_pairings", [])
        pairs_text = st.text_area(
            "Pairings (Team A vs Team B)",
            value="\n".join(f"{a} vs {b}" for a, b in default_pairs),
            height=110,
            key=f"pairs_{stage_key}",
        )

    if st.button("🔄 Forțează Reantrenare", use_container_width=True):
        st.cache_data.clear()
        st.rerun()


# ======================== RUN V5 PIPELINE ========================
selected_teams = [ln.strip() for ln in teams_text.splitlines() if ln.strip()] or default_seeds
expected_pairs = len(selected_teams) // 2 if selected_teams else None
pairs_tuple = _parse_pairs(pairs_text, expected_count=expected_pairs)

try:
    bundle = cached_v5_bundle(
        data_dir_sig=_dir_sig("data"),
        matches_path=matches_path,
        stats_path=stats_path,
        map_pool_path=map_pool_path,
        as_of_date=as_of_date,
        event_name=active_event["name"],
        active_stage=active_stage,
        stage_type=stage_type,
        teams_tuple=tuple(selected_teams),
        pairs_tuple=pairs_tuple,
        map_weight=float(map_weight),
        n_sims=int(n_sims),
        overqual_cap=float(overqual_cap),
        overqual_mult=float(overqual_mult),
        grand_final_format=gf_format,
    )
except Exception as exc:
    st.error(f"Eroare la încărcare / antrenare V5: {exc}")
    st.stop()

model = bundle["model"]
matches_df = bundle["matches_df"]
teams_df = bundle["teams_df"]
map_pool = bundle["map_pool"]
sim_df = bundle["sim_df"]
r1_df = bundle["r1_df"]
picks = bundle["picks"]
ev_logged = bundle["ev_logged"]
dated_mp = bundle["dated_mp"]
team_names = teams_df["team"].tolist()

# Top status banner
st.markdown(
    f"""
    <div class="v5-banner">
      <div style="font-size:1.35rem; font-weight:700; margin-bottom:0.35rem;">
        {active_event['name']} — {active_stage}
      </div>
      <span class="v5-pill">V5 Ensemble</span>
      <span class="v5-pill">Train: {model.n_train} meciuri &lt; {as_of_date}</span>
      <span class="v5-pill">GBDT Weight: {model.gbdt_weight:.2f} (Rich Cov: {model.rich_coverage*100:.1f}%)</span>
      <span class="v5-pill">Map Weight: {map_weight:.2f}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# ======================== 6-TAB STANDALONE LAYOUT ========================
tab_hub, tab_h2h, tab_sim, tab_live, tab_bt, tab_fan = st.tabs([
    "🗂️ Tournament Hub & Import",
    "⚔️ Matchup & Veto Studio",
    "🏆 Pick'Em / Bracket",
    "📝 Live Match Logger",
    "📊 Backtest & Model Lab",
    "⭐ HLTV Fantasy Studio",
])

# ------------------------ TAB 1: TOURNAMENT HUB & DATA IMPORT ------------------------
with tab_hub:
    st.subheader("Import rapid de CSV-uri (înainte și după fiecare turneu)")
    st.info(
        "Flux recomandat: 1) Copiază prompt-ul HLTV Brain AI de mai jos → 2) Transformă tabelul în CSV cu Gemini → "
        "3) Încarcă CSV-ul aici (fără suprascriere a istoricului) → modelul V5 se reantrenează automat."
    )

    imp_c1, imp_c2 = st.columns(2)
    with imp_c1:
        st.markdown("#### 1. Team Snapshots (`data/team_snapshots.csv`)")
        up_snap = st.file_uploader("Încarcă CSV Team Snapshots (VRS, Pistol, CT/T, Top20, Last15)", type=["csv"], key="up_snap")
        snap_dt_default = st.text_input("Snapshot date implicit (dacă lipsește coloana)", value=as_of_date, key="snap_dt_in")
        if up_snap is not None:
            df_preview = pd.read_csv(up_snap)
            st.dataframe(df_preview.head(8), use_container_width=True, hide_index=True)
            if st.button("Importă Team Snapshots & Reantrenează", type="primary", key="btn_imp_snap"):
                try:
                    n_in, n_tot = upsert_team_snapshots(df_preview, "data/team_snapshots.csv", default_snapshot_date=snap_dt_default)
                    st.cache_data.clear()
                    st.success(f"Importat {n_in} rânduri în data/team_snapshots.csv (total istoric: {n_tot}).")
                    st.rerun()
                except Exception as e:
                    st.error(str(e))

        st.divider()
        st.markdown("#### 3. Rezultate Meciuri după Turneu (`data/matches.csv`)")
        st.caption("Poți sări peste Live Match Logger și să imporți aici toate meciurile la finalul turneului — deduplicare automată!")
        up_match = st.file_uploader("Încarcă CSV Meciuri finalizate", type=["csv"], key="up_match")
        if up_match is not None:
            df_m_prev = pd.read_csv(up_match)
            st.dataframe(df_m_prev.head(8), use_container_width=True, hide_index=True)
            if st.button("Append Meciuri (deduplicat) & Reantrenează", type="primary", key="btn_imp_match"):
                try:
                    n_added, n_tot = append_matches_dedup(df_m_prev, matches_path)
                    st.cache_data.clear()
                    st.success(f"Adăugat {n_added} meciuri noi în {matches_path} (total: {n_tot}).")
                    st.rerun()
                except Exception as e:
                    st.error(str(e))

    with imp_c2:
        st.markdown("#### 2. Map Pool cu dată (`data/map_pools.csv`)")
        up_mp = st.file_uploader("Încarcă CSV Map Pool (7 hărți / echipă)", type=["csv"], key="up_mp")
        mp_dt_default = st.text_input("Snapshot date Map Pool", value=as_of_date, key="mp_dt_in")
        if up_mp is not None:
            df_mp_prev = pd.read_csv(up_mp)
            st.dataframe(df_mp_prev.head(8), use_container_width=True, hide_index=True)
            if st.button("Importă Map Pool & Reantrenează", type="primary", key="btn_imp_mp"):
                try:
                    n_in, n_tot = upsert_map_pools(df_mp_prev, "data/map_pools.csv", default_snapshot_date=mp_dt_default)
                    st.cache_data.clear()
                    st.success(f"Importat {n_in} rânduri în data/map_pools.csv (total: {n_tot}).")
                    st.rerun()
                except Exception as e:
                    st.error(str(e))

        st.divider()
        st.markdown("#### 4. Creează Turneu / Etapă Nouă (Sezon 2027)")
        with st.form("create_event_form"):
            ne_name = st.text_input("Nume Turneu", placeholder="ex: IEM Katowice 2027")
            fc_a, fc_b, fc_c = st.columns(3)
            with fc_a:
                ne_tier = st.selectbox("Tier", ["S-Tier LAN", "Major", "A-Tier LAN", "Online"])
            with fc_b:
                ne_stage = st.text_input("Etapă", value="Groups")
            with fc_c:
                ne_type = st.selectbox("Format etapă", ["swiss", "playoffs"])
            ne_date = st.text_input("Data cutoff (YYYY-MM-DD)", value=str(dt.date.today()))
            ne_teams = st.text_area("Echipe (una pe linie)", height=100)
            if st.form_submit_button("Salvează Turneul în Registry"):
                t_list = [x.strip() for x in ne_teams.splitlines() if x.strip()]
                if not ne_name.strip() or len(t_list) < 4:
                    st.error("Introdu numele turneului și cel puțin 4 echipe.")
                else:
                    slug = re.sub(r"[^a-z0-9]+", "_", ne_name.lower()).strip("_")
                    add_tournament_to_registry(slug, ne_name.strip(), ne_tier, ne_stage.strip(), ne_type, ne_date.strip(), t_list)
                    st.success(f"Turneul '{ne_name}' a fost salvat în config/tournaments.json!")
                    st.rerun()

    st.divider()
    st.subheader("Prompt-uri gata de Copy-Paste (HLTV Brain AI & Gemini)")
    prompts = build_hltv_prompts(active_event["name"], as_of_date, selected_teams)
    for title, p_txt in prompts.items():
        with st.expander(title):
            st.code(p_txt, language="text")


# ------------------------ TAB 2: MATCHUP & VETO STUDIO ------------------------
with tab_h2h:
    st.subheader(
        f"{active_stage} Quarterfinals (BO3 + Veto)"
        if stage_type == "playoffs"
        else f"{active_stage} Opening Matchups (BO1 + Simulated Veto)"
    )
    st.dataframe(r1_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Simulator H2H, Veto & Scor Exact (BO1 / BO3 / BO5)")
    c1, c2, c3 = st.columns([2, 2, 1])
    with c1:
        ta = st.selectbox("Echipa A (Seed mai mare / Ban 1)", team_names, index=0, key=f"h2h_ta_{stage_key}")
    with c2:
        tb = st.selectbox("Echipa B", team_names, index=min(1, len(team_names) - 1), key=f"h2h_tb_{stage_key}")
    with c3:
        fmt = st.selectbox("Format", ["BO1", "BO3", "BO5"], index=1, key=f"h2h_fmt_{stage_key}")

    if ta == tb:
        st.warning("Alege două echipe diferite.")
    else:
        ra_row = teams_df[teams_df["team"] == ta].iloc[0]
        rb_row = teams_df[teams_df["team"] == tb].iloc[0]
        res = predict_match_v5(
            model=model,
            team_a=ta,
            team_b=tb,
            rank_a=int(ra_row["vrs_rank"]),
            rank_b=int(rb_row["vrs_rank"]),
            wr3_a=float(ra_row["map_winrate"]),
            wr3_b=float(rb_row["map_winrate"]),
            match_format=fmt,
            stats_sources="data",
            as_of_date=as_of_date,
            map_pool=map_pool,
            map_weight=map_weight,
            stage=active_stage,
            map_pool_csv=dated_mp,
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            f"Șansă Finală {ta} ({fmt})",
            f"{res['p_series'] * 100:.1f}%",
            f"{(res['p_series'] - res['p_base']) * 100:+.1f}% din Veto",
        )
        m2.metric(f"Șansă Finală {tb} ({fmt})", f"{(1.0 - res['p_series']) * 100:.1f}%")
        m3.metric("Scor Exact cel mai probabil", f"{res['most_likely_score']} ({ta} - {tb})")
        m4.metric("V5 Base (fără hărți)", f"{res['p_base'] * 100:.1f}% vs {(1.0 - res['p_base']) * 100:.1f}%")

        sc_col, mp_col = st.columns(2)
        with sc_col:
            st.markdown(f"**Distribuție Scor Exact ({fmt}: {ta} vs {tb})**")
            sc_df = pd.DataFrame([
                {"Scor": k, "Probabilitate %": round(v * 100.0, 1)}
                for k, v in res["score_dist"].items()
            ])
            st.bar_chart(sc_df.set_index("Scor"), height=220)
            st.dataframe(sc_df, use_container_width=True, hide_index=True)

        with mp_col:
            st.markdown("**Probabilități pe hărțile jucate & Ordinea Veto**")
            st.dataframe(pd.DataFrame(res["map_details"]), use_container_width=True, hide_index=True)
            with st.expander("Vezi pașii de Ban / Pick (Veto)"):
                st.dataframe(pd.DataFrame(res["veto_steps"]), use_container_width=True, hide_index=True)

        st.markdown("**Comparație Map Pool complet (7 hărți active, Eff WR %)**")
        cmp_rows = []
        for m in ACTIVE_MAPS:
            cmp_rows.append({
                "Map": m,
                ta: round(map_pool[ta][m]["eff_wr"] * 100.0, 1),
                tb: round(map_pool[tb][m]["eff_wr"] * 100.0, 1),
            })
        st.bar_chart(pd.DataFrame(cmp_rows).set_index("Map"), height=260)


# ------------------------ TAB 3: PICK'EM / PLAYOFFS BRACKET ------------------------
with tab_sim:
    if stage_type == "playoffs":
        st.subheader(f"Probabilități Playoffs Bracket (Grand Final {gf_format})")
        st.dataframe(sim_df, use_container_width=True, hide_index=True)
        st.bar_chart(sim_df.sort_values("Champion %", ascending=True).set_index("Team")[["Champion %"]], height=380)
    else:
        st.subheader("Recomandare Pick'Em (10 sloturi — V5 Ensemble + Veto)")
        k1, k2, k3 = st.columns(3)
        with k1:
            st.markdown("**3-0 (2 echipe)**")
            for t in picks.get("3-0", []):
                st.success(t)
        with k2:
            st.markdown("**3-1 / 3-2 (6 echipe)**")
            for t in picks.get("3-1 / 3-2", []):
                st.info(t)
        with k3:
            st.markdown("**0-3 (2 echipe)**")
            for t in picks.get("0-3", []):
                st.error(t)

        st.divider()
        st.subheader("Probabilități Monte Carlo Swiss")
        st.dataframe(sim_df, use_container_width=True, hide_index=True)
        st.bar_chart(sim_df.sort_values("Qual %", ascending=True).set_index("Team")[["Qual %"]], height=420)


# ------------------------ TAB 4: LIVE MATCH LOGGER (OPTIONAL) ------------------------
with tab_live:
    st.subheader("Live Match Logger (Opțional — pentru reantrenare între runde)")
    st.caption(
        "Poți loga meciurile live în timpul turneului SAUsă sari peste acest tab și să imporți tot turneul dintr-o dată "
        "la final din tab-ul 'Tournament Hub & Import' (deduplicare automată)."
    )
    default_m_date = dt.date.fromisoformat(stage_cfg.get("default_match_date", "2026-11-28"))

    col_d, col_s, col_f = st.columns(3)
    with col_d:
        m_date = st.date_input("Data meciului", value=default_m_date, key=f"live_date_{stage_key}")
    with col_s:
        m_stage = st.selectbox(
            "Etapa (Stage)",
            ["Stage 1", "Stage 2", "Stage 3", "Playoffs", "Groups"],
            index=stage_names.index(active_stage) if active_stage in ["Stage 1", "Stage 2", "Stage 3", "Playoffs", "Groups"] else 0,
            key=f"live_stage_{stage_key}",
        )
    with col_f:
        m_fmt = st.selectbox("Format", ["BO1", "BO3", "BO5"], index=0, key=f"live_fmt_{stage_key}")

    col_a, col_b, col_w = st.columns([2, 2, 2])
    with col_a:
        in_ta = st.selectbox("Team A", team_names, index=0, key=f"live_ta_{stage_key}")
    with col_b:
        in_tb = st.selectbox("Team B", team_names, index=min(1, len(team_names) - 1), key=f"live_tb_{stage_key}")
    with col_w:
        in_winner = st.radio("Câștigător serie", [in_ta, in_tb], horizontal=True, key=f"live_win_{stage_key}")

    if m_fmt == "BO1":
        n_maps_played = 1
    elif m_fmt == "BO3":
        n_maps_played = st.radio("Hărți jucate", [2, 3], horizontal=True, key=f"live_nm3_{stage_key}")
    else:
        n_maps_played = st.radio("Hărți jucate", [3, 4, 5], horizontal=True, key=f"live_nm5_{stage_key}")

    map_results: list[tuple[str, str]] = []
    for idx_m in range(n_maps_played):
        mc1, mc2 = st.columns([2, 3])
        with mc1:
            sel_map = st.selectbox(f"Harta {idx_m + 1}", ACTIVE_MAPS, index=idx_m % len(ACTIVE_MAPS), key=f"map_{idx_m}_{stage_key}")
        with mc2:
            sel_mw = st.radio(f"Câștigător Harta {idx_m + 1}", [in_ta, in_tb], horizontal=True, key=f"mw_{idx_m}_{stage_key}")
        map_results.append((sel_map, sel_mw))

    if st.button("Salvează meciul & Reantrenează", type="primary"):
        if in_ta == in_tb:
            st.error("Team A și Team B trebuie să fie diferite.")
        else:
            ra_r = teams_df[teams_df["team"] == in_ta].iloc[0]
            rb_r = teams_df[teams_df["team"] == in_tb].iloc[0]
            sa_cnt = sum(1 for _, w in map_results if w == in_ta)
            sb_cnt = sum(1 for _, w in map_results if w == in_tb)
            new_df = pd.DataFrame([{
                "date": str(m_date),
                "event_name": active_event["name"],
                "event_tier": active_event.get("event_tier", "Major"),
                "stage": m_stage,
                "format": m_fmt,
                "team_a": in_ta,
                "team_b": in_tb,
                "rank_a": int(ra_r["vrs_rank"]),
                "rank_b": int(rb_r["vrs_rank"]),
                "winrate_3m_a": float(ra_r["map_winrate"]),
                "winrate_3m_b": float(rb_r["map_winrate"]),
                "winner": 1 if in_winner == in_ta else 0,
                "score_a": sa_cnt,
                "score_b": sb_cnt,
            }])
            append_matches_dedup(new_df, matches_path)
            update_map_pool_csv(map_pool_path, in_ta, in_tb, map_results)
            st.cache_data.clear()
            st.success(f"Salvat: {in_ta} vs {in_tb} ({sa_cnt}-{sb_cnt}, câștigător {in_winner})!")
            st.rerun()

    st.divider()
    st.subheader(f"Meciuri înregistrate — {active_event['name']}")
    st.dataframe(ev_logged, use_container_width=True, hide_index=True)


# ------------------------ TAB 5: BACKTEST & MODEL LAB ------------------------
with tab_bt:
    st.subheader("Backtest Istoric cu Cutoff Date (Zero Data Leakage)")
    avail_events = (
        matches_df.groupby("event_name")["date"]
        .min()
        .sort_values(ascending=False)
        .to_dict()
    )
    ev_list = list(avail_events.keys())
    bc1, bc2 = st.columns([2, 1])
    with bc1:
        bt_event = st.selectbox("Alege turneul de verificat", ev_list, index=0)
    with bc2:
        default_bt_cut = str(avail_events[bt_event])
        bt_cutoff = st.text_input("Cutoff date (antrenat strict < data)", value=default_bt_cut, key=f"bt_cut_{bt_event}")

    if st.button("Rulează Backtest V5", type="primary"):
        with st.spinner("Antrenare strictă pe istoric și evaluare..."):
            bt_res = run_event_backtest_v5(matches_df, bt_event, bt_cutoff, stats_sources="data", map_pool_csv=dated_mp)
        if "error" in bt_res:
            st.warning(bt_res["error"])
        else:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Accuracy", f"{bt_res['accuracy']*100:.1f}%", f"{bt_res['n_eval']} meciuri")
            k2.metric("LogLoss", f"{bt_res['log_loss']:.4f}")
            k3.metric("Brier Score", f"{bt_res['brier']:.4f}")
            k4.metric("ROC-AUC", f"{bt_res['roc_auc']:.4f}" if pd.notna(bt_res["roc_auc"]) else "N/A")

            st.caption(
                f"Antrenat pe **{bt_res['n_train']}** meciuri strict < `{bt_cutoff}` | "
                f"GBDT Weight: **{bt_res['gbdt_weight']:.2f}** (Rich Coverage: {bt_res['rich_coverage']*100:.1f}%)"
            )

            col_st, col_cal = st.columns(2)
            with col_st:
                st.markdown("**Performanță pe etape (Stage)**")
                st.dataframe(bt_res["stage_df"], use_container_width=True, hide_index=True)
            with col_cal:
                st.markdown("**Calibrare (Predicted % vs Actual %)**")
                st.bar_chart(bt_res["cal_df"].set_index("Bucket")[["Predicted %", "Actual %"]], height=240)

            st.markdown("**Top 8 Cele mai mari surprize (Upsets)**")
            st.dataframe(bt_res["upsets_df"], use_container_width=True, hide_index=True)

    st.divider()
    with st.expander("Vezi coeficienții Core Logistic V5 (model activ)"):
        st.dataframe(
            pd.DataFrame([{"Feature": k, "Coef": round(v, 4)} for k, v in model.core_coefs.items()]),
            use_container_width=True,
            hide_index=True,
        )


# ------------------------ TAB 6: HLTV FANTASY STUDIO ------------------------
with tab_fan:
    st.subheader("HLTV Fantasy Studio (Buget $1,000,000 | 5 Jucători | Max 2 / Echipă)")

    up_f_c1, up_f_c2 = st.columns(2)
    with up_f_c1:
        up_fp = st.file_uploader("Încarcă CSV Jucători Fantasy (din screenshot-uri Gemini)", type=["csv"], key="up_fp_active")
        if up_fp is not None:
            df_fp_new = pd.read_csv(up_fp)
            if st.button("Salvează Pool Fantasy activ", type="primary", key="btn_save_fp"):
                os.makedirs(os.path.dirname(fantasy_path) or "data", exist_ok=True)
                df_fp_new.to_csv(fantasy_path, index=False)
                st.cache_data.clear()
                st.success(f"Salvat {len(df_fp_new)} jucători în {fantasy_path}!")
                st.rerun()
    with up_f_c2:
        up_fa = st.file_uploader("Arhivează `actual_points` după turneu (`fantasy_past_events.csv`)", type=["csv"], key="up_fa_past")
        if up_fa is not None:
            df_fa_new = pd.read_csv(up_fa)
            if st.button("Arhivează & Recalibrează Fantasy", type="primary", key="btn_arch_fa"):
                try:
                    n_in, n_tot = archive_fantasy_actuals(df_fa_new, past_fantasy_path)
                    st.cache_data.clear()
                    st.success(f"Arhivat {n_in} intrări în {past_fantasy_path} (total: {n_tot}).")
                    st.rerun()
                except Exception as e:
                    st.error(str(e))

    st.divider()
    fc1, fc2, fc3, fc4 = st.columns(4)
    with fc1:
        budget_val = st.number_input("Buget maxim ($)", min_value=500000, max_value=1500000, value=1000000, step=5000)
    with fc2:
        qual_w = st.slider("Bonus Qual %", 0.0, 1.50, 0.70, 0.05)
    with fc3:
        team_pull = st.slider("Temperare rating după Qual %", 0.0, 1.0, 0.55, 0.05)
    with fc4:
        min_qual_filter = st.slider("Filtru minim Team Qual %", 0.0, 75.0, 0.0, 5.0)

    try:
        learned_f_weights, n_past_rows, filtered_players, lineups, raw_players = cached_fantasy_bundle(
            fantasy_sig=_file_sig(fantasy_path),
            past_fantasy_sig=_file_sig(past_fantasy_path),
            sim_df=sim_df,
            budget_val=int(budget_val),
            qual_w=float(qual_w),
            team_pull=float(team_pull),
            min_qual_filter=float(min_qual_filter),
        )
    except Exception as exc:
        st.warning(f"Nu am putut încărca datele Fantasy: {exc}")
        learned_f_weights, n_past_rows, filtered_players, lineups, raw_players = {}, 0, pd.DataFrame(), {}, pd.DataFrame()

    for w_msg in validate_fantasy_pool(raw_players, expected_teams=team_names):
        st.warning(f"⚠️ {w_msg}")

    st.caption(f"Calibrat pe **{n_past_rows}** intrări istorice din `{past_fantasy_path}`.")

    if not filtered_players.empty:
        st.markdown("### Lineup-uri recomandate (3 Strategii)")
        l_tabs = st.tabs(list(lineups.keys()))
        for l_tab, (l_name, l_df) in zip(l_tabs, lineups.items()):
            with l_tab:
                if l_df.empty:
                    st.info("Nicio combinație validă pentru filtrul/bugetul ales.")
                else:
                    tot_cost = int(l_df["price"].sum())
                    tot_pts = round(float(l_df["Exp Pts"].sum()), 2)
                    avg_qual = round(float(l_df["Team Qual %"].mean()), 1)
                    rem_b = int(budget_val) - tot_cost
                    m_a, m_b, m_c, m_d = st.columns(4)
                    m_a.metric("Total Exp Pts", f"{tot_pts:.2f}")
                    m_b.metric("Cost Total", f"${tot_cost:,}")
                    m_c.metric("Buget Rămas", f"${rem_b:,}")
                    m_d.metric("Medie Team Qual %", f"{avg_qual:.1f}%")
                    st.dataframe(l_df, use_container_width=True, hide_index=True)

        st.divider()
        st.markdown("### Clasament complet jucători")
        team_filter = st.multiselect("Filtrează după echipă", options=sorted(filtered_players["team"].unique().tolist()))
        disp_df = filtered_players if not team_filter else filtered_players[filtered_players["team"].isin(team_filter)]
        st.dataframe(
            disp_df[[
                "player", "team", "price", "rating", "Adj Rating", "Team Qual %",
                "Exp Maps", "Rating Pts", "Win Pts", "Qual Bonus", "Stat Edge",
                "Exp Pts", "Pts / $100k",
            ]],
            use_container_width=True,
            hide_index=True,
        )