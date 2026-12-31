import os
import sys

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.fantasy_optimizer import (
    fit_fantasy_model_from_past,
    load_fantasy_players,
    optimize_fantasy_lineups,
    score_fantasy_players,
)
from src.features_v4 import FEATURE_COLS_V4, build_features_v4, load_vrs_stats_map, swap_features_v4
from src.tournament_registry import get_event_by_id, get_stage_config, load_tournament_registry
from src.v4_inference import (
    ACTIVE_MAPS,
    SINGAPORE_S1_SEEDS,
    build_singapore_teams_df,
    fit_v4_model,
    load_map_pool,
    load_matches_clean,
    predict_match_with_veto,
    series_win_prob_from_maps,
    simulate_playoffs_bracket,
    simulate_swiss_16,
    simulate_veto,
)


def test_vrs_cutoff_prevents_leakage():
    stats_csv = os.path.join(REPO_ROOT, "data", "vrs_team_stats_singapore.csv")
    # 2026-11-23 must only see 2026-11-22 snapshots, NOT 2026-11-27
    s_map = load_vrs_stats_map(stats_csv, pd.to_datetime("2026-11-23"))
    assert "parivision" in s_map
    assert s_map["parivision"]["vrs_points"] == 1560.0  # 2026-11-22 value, not 1568
    assert "natus vincere" not in s_map  # only enters on 2026-11-27

    matches_df = load_matches_clean(os.path.join(REPO_ROOT, "data", "matches.csv"))
    tdf = build_singapore_teams_df(stats_csv, matches_df, teams_list=["PARIVISION"], as_of_date="2026-11-23")
    assert int(tdf.iloc[0]["vrs_points"]) == 1560


def test_swap_features_antisymmetry():
    df = pd.DataFrame([{
        "date": "2026-11-24",
        "event_name": "PGL Major Singapore 2026",
        "event_tier": "Major",
        "stage": "Stage 1",
        "format": "BO1",
        "team_a": "PARIVISION",
        "team_b": "Liquid",
        "rank_a": 16,
        "rank_b": 21,
        "winrate_3m_a": 0.446,
        "winrate_3m_b": 0.547,
    }])
    X = build_features_v4(df, stats_csv=os.path.join(REPO_ROOT, "data", "vrs_team_stats_singapore.csv"), fixed_as_of="2026-11-23")
    X_sw = swap_features_v4(X)
    assert list(X.columns) == FEATURE_COLS_V4
    assert np.allclose(X.values, -X_sw.values)


def test_veto_formats_and_unknown_team_fallback():
    pool = {
        "TeamA": {m: {"maps_played": 10, "raw_wr": 0.6, "eff_wr": 0.6} for m in ACTIVE_MAPS},
        "TeamB": {m: {"maps_played": 10, "raw_wr": 0.4, "eff_wr": 0.4} for m in ACTIVE_MAPS},
    }
    for fmt, expected_len in [("BO1", 1), ("BO3", 3), ("BO5", 5)]:
        res = simulate_veto("TeamA", "UnknownTeam", fmt, pool)
        assert len(res["played_maps"]) == expected_len
        assert len(set(res["played_maps"])) == expected_len


def test_series_win_prob_invariants():
    assert pytest.approx(series_win_prob_from_maps([0.5, 0.5, 0.5])) == 0.5
    assert pytest.approx(series_win_prob_from_maps([0.5] * 5)) == 0.5
    p1 = series_win_prob_from_maps([0.6])
    p3 = series_win_prob_from_maps([0.6] * 3)
    p5 = series_win_prob_from_maps([0.6] * 5)
    assert p5 > p3 > p1 > 0.5
    assert pytest.approx(series_win_prob_from_maps([0.6, 0.7, 0.4, 0.55, 0.65]) + series_win_prob_from_maps([0.4, 0.3, 0.6, 0.45, 0.35])) == 1.0


def test_swiss_and_playoffs_simulations():
    matches_df = load_matches_clean(os.path.join(REPO_ROOT, "data", "matches.csv"))
    stats_csv = os.path.join(REPO_ROOT, "data", "vrs_team_stats_singapore.csv")
    map_pool_csv = os.path.join(REPO_ROOT, "data", "map_pool_singapore.csv")
    train_df = matches_df[matches_df["date_dt"] < pd.to_datetime("2026-11-23")].copy().reset_index(drop=True)
    pipe, _ = fit_v4_model(train_df, stats_csv=stats_csv)

    teams_df = build_singapore_teams_df(stats_csv, train_df, teams_list=SINGAPORE_S1_SEEDS, as_of_date="2026-11-23")
    map_pool = load_map_pool(map_pool_csv, teams_df)

    sim_df, r1_df = simulate_swiss_16(pipe, teams_df, stats_csv, "2026-11-23", map_pool, n_sims=500, seed=7)
    assert len(sim_df) == 16
    assert len(r1_df) == 8
    assert abs(sim_df["3-0 %"].sum() - 200.0) < 2.0
    assert abs(sim_df["0-3 %"].sum() - 200.0) < 2.0
    assert abs(sim_df["Qual %"].sum() - 800.0) < 2.0

    po_teams = teams_df.head(8).reset_index(drop=True)
    po_df, qf_df = simulate_playoffs_bracket(pipe, po_teams, stats_csv, "2026-11-23", map_pool, n_sims=500, seed=7, grand_final_format="BO5")
    assert len(po_df) == 8
    assert len(qf_df) == 4
    assert abs(po_df["Champion %"].sum() - 100.0) < 1.0


def test_fantasy_optimizer_constraints():
    past_csv = os.path.join(REPO_ROOT, "data", "fantasy_past_events.csv")
    players_csv = os.path.join(REPO_ROOT, "data", "fantasy_players_singapore.csv")
    weights, n_valid = fit_fantasy_model_from_past(past_csv)
    assert n_valid > 100
    players = load_fantasy_players(players_csv)
    sim_proxy = pd.DataFrame({
        "Team": players["team"].unique(),
        "3-0 %": 12.5,
        "3-1/3-2 %": 37.5,
        "0-3 %": 12.5,
        "Qual %": 50.0,
        "Rating": 1.05,
    })
    scored = score_fantasy_players(players, sim_proxy, learned_weights=weights)
    lineups = optimize_fantasy_lineups(scored, budget=1000000, team_size=5, max_per_team=2, pool_top_n=20)
    for _, l_df in lineups.items():
        assert len(l_df) == 5
        assert int(l_df["price"].sum()) <= 1000000
        assert int(l_df.groupby("team").size().max()) <= 2


def test_tournament_registry():
    reg = load_tournament_registry()
    ev = get_event_by_id(reg, "pgl_major_singapore_2026")
    for stg in ("Stage 1", "Stage 2", "Stage 3", "Playoffs"):
        cfg = get_stage_config(ev, stg)
        assert len(cfg["seeds"]) >= 8


def test_v5_ensemble_and_score_distribution():
    from src.model_v5 import fit_v5_ensemble, run_event_backtest_v5, series_score_distribution

    # Exact score distribution invariants for BO3 and BO5
    d3 = series_score_distribution([0.6, 0.55, 0.5])
    assert set(d3.keys()) == {"2-0", "2-1", "1-2", "0-2"}
    assert pytest.approx(sum(d3.values())) == 1.0
    assert pytest.approx(d3["2-0"] + d3["2-1"]) == series_win_prob_from_maps([0.6, 0.55, 0.5])

    d5 = series_score_distribution([0.6, 0.5, 0.55, 0.45, 0.6])
    assert set(d5.keys()) == {"3-0", "3-1", "3-2", "2-3", "1-3", "0-3"}
    assert pytest.approx(sum(d5.values())) == 1.0
    assert pytest.approx(d5["3-0"] + d5["3-1"] + d5["3-2"]) == series_win_prob_from_maps([0.6, 0.5, 0.55, 0.45, 0.6])

    matches_df = load_matches_clean(os.path.join(REPO_ROOT, "data", "matches.csv"))
    bt = run_event_backtest_v5(matches_df, "PGL Major Singapore 2026", "2026-11-23", stats_sources=os.path.join(REPO_ROOT, "data"))
    assert "error" not in bt
    assert bt["n_eval"] == 107
    assert 0.50 <= bt["accuracy"] <= 0.80


def test_data_importer_normalization_and_dedup(tmp_path):
    from src.data_importer import append_matches_dedup, upsert_team_snapshots

    snap_csv = str(tmp_path / "team_snapshots.csv")
    df_in = pd.DataFrame([
        {"Team": "Vitality", "snapshot_date": "2027-01-15", "vrs_rank": 1, "vrs_points": 1950, "map_winrate": "72.5%", "pistol_wr": "56.0%"},
        {"Team": "Vitality", "snapshot_date": "2027-01-15", "vrs_rank": 1, "vrs_points": 1960, "map_winrate": 0.73, "pistol_wr": 0.57},
    ])
    _, total = upsert_team_snapshots(df_in, target_csv=snap_csv)
    assert total == 1
    saved = pd.read_csv(snap_csv)
    assert pytest.approx(float(saved.iloc[0]["map_winrate"])) == 0.73
    assert pytest.approx(float(saved.iloc[0]["pistol_wr"])) == 0.57

    m_csv = str(tmp_path / "matches.csv")
    m_in = pd.DataFrame([{
        "date": "2027-01-20", "event_name": "IEM Katowice 2027", "event_tier": "S-Tier LAN",
        "stage": "Groups", "format": "BO3", "team_a": "Vitality", "team_b": "Spirit",
        "rank_a": 1, "rank_b": 2, "winrate_3m_a": "72.0%", "winrate_3m_b": "68.0%", "winner": 1,
    }])
    added1, tot1 = append_matches_dedup(m_in, target_csv=m_csv)
    added2, tot2 = append_matches_dedup(m_in, target_csv=m_csv)
    assert added1 == 1 and tot1 == 1
    assert added2 == 0 and tot2 == 1

