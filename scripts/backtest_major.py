#!/usr/bin/env python3
"""
Retroactive backtest for PGL Major Singapore 2026 (strict pre-event cutoff)
plus multi-event V4 & HLTV Fantasy evaluation.

Strictly enforces temporal cutoff (`match_date < cutoff` and `snapshot_date < cutoff`)
to eliminate look-ahead leakage.
"""

from __future__ import annotations

import argparse
import os
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

# Allow running from repo root without PYTHONPATH tweaks
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.fantasy_optimizer import (
    fit_fantasy_model_from_past,
    optimize_fantasy_lineups,
    score_fantasy_players,
)
from src.v4_inference import (
    SINGAPORE_S1_R1_PAIRS,
    SINGAPORE_S1_SEEDS,
    fit_v4_model,
    load_map_pool,
    load_matches_clean,
    pick_10_slots,
    predict_match_with_veto,
    simulate_swiss_16,
)


def build_cutoff_teams_df(
    stats_csv: str,
    matches_df: pd.DataFrame,
    teams_list: list[str],
    as_of_date: str,
) -> pd.DataFrame:
    """Leakage-free replacement for build_singapore_teams_df enforcing snapshot_date < as_of_date."""
    cutoff_ts = pd.to_datetime(as_of_date)
    stats_df = pd.read_csv(stats_csv) if stats_csv and os.path.exists(stats_csv) else pd.DataFrame()
    if not stats_df.empty and "snapshot_date" in stats_df.columns:
        stats_df["snap_dt"] = pd.to_datetime(stats_df["snapshot_date"], errors="coerce")
        stats_df = stats_df[stats_df["snap_dt"].notna() & (stats_df["snap_dt"] < cutoff_ts)].sort_values("snap_dt")

    rows = []
    for idx, t in enumerate(teams_list, start=1):
        t_clean = str(t).strip()
        sub = (
            stats_df[stats_df["team"].astype(str).str.strip().str.lower() == t_clean.lower()]
            if not stats_df.empty and "team" in stats_df.columns
            else pd.DataFrame()
        )
        if not sub.empty:
            r0 = sub.iloc[-1]
            rows.append({
                "seed": idx,
                "team": t_clean,
                "vrs_rank": int(r0["vrs_rank"]),
                "vrs_points": int(r0["vrs_points"]),
                "maps_played": int(r0["maps_played"]),
                "map_winrate": float(r0["map_winrate"]),
                "top20_maps": int(r0["top20_maps"]),
                "top20_winrate": float(r0["top20_winrate"]),
                "round_winrate": float(r0["round_winrate"]),
                "team_rating": float(r0["team_rating"]),
            })
        else:
            m_sub = matches_df[
                (matches_df["date_dt"] < cutoff_ts)
                & (
                    (matches_df["team_a"].astype(str).str.strip().str.lower() == t_clean.lower())
                    | (matches_df["team_b"].astype(str).str.strip().str.lower() == t_clean.lower())
                )
            ]
            if not m_sub.empty:
                last_m = m_sub.iloc[-1]
                is_a = str(last_m["team_a"]).strip().lower() == t_clean.lower()
                rk = int(last_m["rank_a"] if is_a else last_m["rank_b"])
                wr = float(last_m["winrate_3m_a"] if is_a else last_m["winrate_3m_b"])
            else:
                rk = 25 + idx
                wr = 0.50
            rows.append({
                "seed": idx,
                "team": t_clean,
                "vrs_rank": rk,
                "vrs_points": 1300,
                "maps_played": 20,
                "map_winrate": wr,
                "top20_maps": 0,
                "top20_winrate": 0.0,
                "round_winrate": 0.50,
                "team_rating": 1.00,
            })
    return pd.DataFrame(rows)


def calibration_buckets(y_true: np.ndarray, y_prob: np.ndarray) -> pd.DataFrame:
    """Fold probabilities into favorite-confidence buckets [0.5, 0.6), [0.6, 0.7), [0.7, 0.8), [0.8, 1.0]."""
    fav_p = np.where(y_prob >= 0.5, y_prob, 1.0 - y_prob)
    fav_hit = np.where(y_prob >= 0.5, y_true == 1, y_true == 0).astype(float)
    bins = [(0.50, 0.60), (0.60, 0.70), (0.70, 0.80), (0.80, 1.01)]
    rows = []
    for lo, hi in bins:
        mask = (fav_p >= lo) & (fav_p < hi)
        cnt = int(mask.sum())
        rows.append({
            "Bucket": f"{int(lo*100)}-{min(100, int(hi*100))}%",
            "Count": cnt,
            "Mean Pred %": round(float(fav_p[mask].mean() * 100.0), 1) if cnt else np.nan,
            "Actual Hit %": round(float(fav_hit[mask].mean() * 100.0), 1) if cnt else np.nan,
        })
    return pd.DataFrame(rows)


def eval_singapore_stage1(
    matches_df: pd.DataFrame,
    stats_csv: str,
    map_pool_csv: str,
    cutoff: str = "2026-11-23",
    weights: list[float] | None = None,
    n_sims: int = 10000,
) -> dict:
    weights = weights or [0.0, 0.10, 0.35, 0.55]
    cutoff_ts = pd.to_datetime(cutoff)
    train_df = matches_df[matches_df["date_dt"] < cutoff_ts].copy().reset_index(drop=True)
    eval_df = matches_df[
        matches_df["event_name"].astype(str).str.contains("Singapore", case=False, na=False)
        & (matches_df["stage"].astype(str) == "Stage 1")
    ].copy().reset_index(drop=True)

    pipe, coefs = fit_v4_model(train_df, stats_csv=stats_csv)
    teams_df = build_cutoff_teams_df(stats_csv, train_df, SINGAPORE_S1_SEEDS, as_of_date=cutoff)
    map_pool = load_map_pool(map_pool_csv, teams_df)

    # Actual Stage 1 outcomes (verified from Stage 2 seeds + Stage 1 bracket):
    # FlyQuest (3-0), Ninjas in Pyjamas (3-0),
    # Eternal Fire / Liquid / PARIVISION (3-1), Lynn Vision / Imperial / 100 Thieves (3-2),
    # BC.Game (0-3), DENDELE (0-3).
    actual_3_0 = {"FlyQuest", "Ninjas in Pyjamas"}
    actual_3_1_2 = {"Eternal Fire", "Liquid", "PARIVISION", "Lynn Vision", "Imperial", "100 Thieves"}
    actual_0_3 = {"BC.Game", "DENDELE"}

    match_rows = []
    swiss_rows = []
    preds_by_w: dict[float, np.ndarray] = {}

    y_true = eval_df["winner"].astype(int).to_numpy()
    for mw in weights:
        probs = []
        for _, r in eval_df.iterrows():
            res = predict_match_with_veto(
                pipe=pipe,
                team_a=str(r["team_a"]),
                team_b=str(r["team_b"]),
                rank_a=int(r["rank_a"]),
                rank_b=int(r["rank_b"]),
                wr3_a=float(r["winrate_3m_a"]),
                wr3_b=float(r["winrate_3m_b"]),
                match_format=str(r["format"]),
                stats_csv=stats_csv,
                as_of_date=cutoff,
                map_pool=map_pool,
                map_weight=mw,
                stage="Stage 1",
            )
            probs.append(res["p_series"])
        p_arr = np.array(probs, dtype=float)
        preds_by_w[mw] = p_arr
        pred_bin = (p_arr >= 0.5).astype(int)

        bo1_m = eval_df["format"].astype(str).str.upper() == "BO1"
        bo3_m = eval_df["format"].astype(str).str.upper() == "BO3"

        match_rows.append({
            "map_weight": mw,
            "n_matches": len(eval_df),
            "accuracy": round(float((pred_bin == y_true).mean()), 4),
            "bo1_acc": round(float((pred_bin[bo1_m] == y_true[bo1_m]).mean()), 4) if bo1_m.any() else np.nan,
            "bo3_acc": round(float((pred_bin[bo3_m] == y_true[bo3_m]).mean()), 4) if bo3_m.any() else np.nan,
            "log_loss": round(float(log_loss(y_true, p_arr, labels=[0, 1])), 4),
            "brier": round(float(brier_score_loss(y_true, p_arr)), 4),
            "roc_auc": round(float(roc_auc_score(y_true, p_arr)), 4),
        })

        sim_df, _ = simulate_swiss_16(
            pipe=pipe,
            teams_df=teams_df,
            stats_csv=stats_csv,
            as_of_date=cutoff,
            map_pool=map_pool,
            map_weight=mw,
            n_sims=n_sims,
            seed=42,
            stage="Stage 1",
            r1_pairings=SINGAPORE_S1_R1_PAIRS,
        )
        picks = pick_10_slots(sim_df)
        h30 = len(set(picks["3-0"]) & actual_3_0)
        h312 = len(set(picks["3-1 / 3-2"]) & actual_3_1_2)
        h03 = len(set(picks["0-3"]) & actual_0_3)
        swiss_rows.append({
            "map_weight": mw,
            "pred_3_0": ", ".join(picks["3-0"]),
            "hit_3_0": f"{h30}/2",
            "pred_3_1_2": ", ".join(picks["3-1 / 3-2"]),
            "hit_3_1_2": f"{h312}/6",
            "pred_0_3": ", ".join(picks["0-3"]),
            "hit_0_3": f"{h03}/2",
            "total_hits": h30 + h312 + h03,
        })

    # Per-match error table at mw=0.0 vs mw=0.35
    detail_df = eval_df[["date", "format", "team_a", "team_b", "winner"]].copy()
    detail_df["p_base"] = np.round(preds_by_w[0.0], 3)
    detail_df["p_veto_035"] = np.round(preds_by_w[0.35], 3)
    detail_df["ok_base"] = ((preds_by_w[0.0] >= 0.5).astype(int) == y_true)
    detail_df["ok_veto_035"] = ((preds_by_w[0.35] >= 0.5).astype(int) == y_true)

    return {
        "n_train": len(train_df),
        "coefs": coefs,
        "match_metrics": pd.DataFrame(match_rows),
        "swiss_metrics": pd.DataFrame(swiss_rows),
        "calibration_base": calibration_buckets(y_true, preds_by_w[0.0]),
        "calibration_veto": calibration_buckets(y_true, preds_by_w[0.35]),
        "detail_df": detail_df,
    }


def _oracle_best_lineup(df: pd.DataFrame, budget: int = 1000000, max_per_team: int = 2) -> tuple[float, list[str]]:
    cand = df.sort_values("actual_points", ascending=False).head(min(30, len(df))).reset_index(drop=True)
    prices = cand["price"].astype(int).to_numpy()
    pts = cand["actual_points"].astype(float).to_numpy()
    teams = cand["team"].astype(str).tolist()
    players = cand["player"].astype(str).tolist()
    best_pts = -1e9
    best_names: list[str] = []
    for combo in combinations(range(len(cand)), 5):
        if int(prices[list(combo)].sum()) > budget:
            continue
        counts: dict[str, int] = {}
        ok = True
        for idx in combo:
            c = counts.get(teams[idx], 0) + 1
            if c > max_per_team:
                ok = False
                break
            counts[teams[idx]] = c
        if not ok:
            continue
        tot = float(pts[list(combo)].sum())
        if tot > best_pts:
            best_pts = tot
            best_names = [players[i] for i in combo]
    return best_pts, best_names


def eval_fantasy_past_events(past_csv: str) -> pd.DataFrame:
    """Leave-one-event-out evaluation of Fantasy Exp Pts vs actual_points."""
    pdf = pd.read_csv(past_csv)
    pdf["actual_points"] = pd.to_numeric(pdf["actual_points"], errors="coerce")
    pdf["rating"] = pd.to_numeric(pdf["rating"], errors="coerce")
    pdf["price"] = pd.to_numeric(pdf["price"], errors="coerce")
    valid = pdf.dropna(subset=["actual_points", "rating", "price"]).copy()
    valid = valid[valid["rating"] > 0.1].copy()

    rows = []
    for ev_name, grp in valid.groupby("event_name"):
        train_other = valid[valid["event_name"] != ev_name]
        tmp_path = os.path.join(REPO_ROOT, ".tmp_fantasy_train.csv")
        train_other.to_csv(tmp_path, index=False)
        try:
            weights, _ = fit_fantasy_model_from_past(tmp_path)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        # Build a rank-based proxy sim_df (since past events don't have saved Swiss sim_df)
        team_ranks = grp.groupby("team")["world_rank"].first().reset_index()
        team_ranks["p_qual"] = np.clip(85.0 - team_ranks["world_rank"].astype(float) * 2.5, 15.0, 90.0)
        sim_proxy = pd.DataFrame({
            "Team": team_ranks["team"],
            "3-0 %": np.clip(team_ranks["p_qual"] * 0.25, 2.0, 35.0),
            "3-1/3-2 %": np.clip(team_ranks["p_qual"] * 0.75, 10.0, 65.0),
            "0-3 %": np.clip((100.0 - team_ranks["p_qual"]) * 0.30, 2.0, 35.0),
            "Qual %": team_ranks["p_qual"],
            "Rating": 1.05,
        })

        scored = score_fantasy_players(grp.reset_index(drop=True), sim_proxy, learned_weights=weights)
        pearson = float(scored["Exp Pts"].corr(scored["actual_points"], method="pearson"))
        spearman = float(scored["Exp Pts"].corr(scored["actual_points"], method="spearman"))
        mae = float(np.abs(scored["Exp Pts"] - scored["actual_points"]).mean())
        bias = float((scored["Exp Pts"] - scored["actual_points"]).mean())

        lineups = optimize_fantasy_lineups(scored, budget=1000000, team_size=5, max_per_team=2, pool_top_n=24)
        top_l = next(iter(lineups.values())) if lineups else pd.DataFrame()
        pred_realized = float(
            top_l.merge(grp[["player", "team", "actual_points"]], on=["player", "team"], how="left")[
                "actual_points"
            ].sum()
        ) if not top_l.empty else np.nan
        oracle_pts, _ = _oracle_best_lineup(grp)
        regret = oracle_pts - pred_realized if pd.notna(pred_realized) else np.nan

        rows.append({
            "Event": ev_name,
            "Players": len(scored),
            "Pearson r": round(pearson, 3),
            "Spearman rho": round(spearman, 3),
            "MAE": round(mae, 1),
            "Mean Bias (Pred-Act)": round(bias, 1),
            "Pred Lineup Actual": round(pred_realized, 1),
            "Oracle Lineup Actual": round(oracle_pts, 1),
            "Lineup Regret": round(regret, 1),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Retroactive Major & Fantasy Backtest.")
    parser.add_argument("--matches", default="data/matches.csv")
    parser.add_argument("--stats", default="data/vrs_team_stats_singapore.csv")
    parser.add_argument("--map-pool", default="data/map_pool_singapore.csv")
    parser.add_argument("--fantasy-past", default="data/fantasy_past_events.csv")
    parser.add_argument("--cutoff", default="2026-11-23")
    parser.add_argument("--sims", type=int, default=10000)
    args = parser.parse_args()

    matches_df = load_matches_clean(args.matches)
    sg = eval_singapore_stage1(
        matches_df=matches_df,
        stats_csv=args.stats,
        map_pool_csv=args.map_pool,
        cutoff=args.cutoff,
        n_sims=args.sims,
    )

    print(f"=== SINGAPORE MAJOR 2026 STAGE 1 BACKTEST (cutoff={args.cutoff}, n_train={sg['n_train']}) ===")
    print("\n--- Match Metrics by map_weight ---")
    print(sg["match_metrics"].to_string(index=False))

    print("\n--- Swiss Pick'Em 10-Slot Hits by map_weight ---")
    print(sg["swiss_metrics"][["map_weight", "hit_3_0", "hit_3_1_2", "hit_0_3", "total_hits", "pred_3_0", "pred_0_3"]].to_string(index=False))

    print("\n--- Calibration Buckets (V4 Base, map_weight=0.0) ---")
    print(sg["calibration_base"].to_string(index=False))

    print("\n--- Calibration Buckets (V4 + Veto, map_weight=0.35) ---")
    print(sg["calibration_veto"].to_string(index=False))

    print("\n=== HLTV FANTASY LEAVE-ONE-EVENT-OUT BACKTEST ===")
    f_df = eval_fantasy_past_events(args.fantasy_past)
    print(f_df.to_string(index=False))


if __name__ == "__main__":
    main()
