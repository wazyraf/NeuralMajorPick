"""
V5 Ensemble Match Predictor, Exact Series Score Predictor & Tournament Simulator.

100% local, zero external API calls.
Combines:
- Model A: Calibrated Core Logistic Regression (trained on 100% of matches).
- Model B: HistGradientBoostingClassifier (native NaN support for rich 2027 HLTV stats).
- Exact BO1 / BO3 / BO5 Veto & Series Score Distribution (2-0, 2-1, 1-2, 0-2, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features_v5 import (
    ALL_FEATURE_COLS_V5,
    CORE_FEATURE_COLS_V5,
    RICH_FEATURE_COLS_V5,
    build_features_v5,
    swap_features_v5,
)
from src.v4_inference import (
    DEFAULT_TIER_WEIGHTS,
    _get_team_pool,
    _resolve_r1_index_pairs,
    logit,
    pick_10_slots,
    series_win_prob_from_maps,
    sigmoid,
    simulate_veto,
)


@dataclass
class V5EnsembleModel:
    core_pipe: Pipeline
    rich_gbdt: HistGradientBoostingClassifier | None
    gbdt_weight: float
    rich_coverage: float
    core_coefs: dict[str, float]
    n_train: int

    def predict_proba_batch(self, X: pd.DataFrame) -> np.ndarray:
        """Symmetrized ensemble probability P(team_a wins) clipped to [0.05, 0.95]."""
        X_core = X[CORE_FEATURE_COLS_V5].values
        p_core = sigmoid(self.core_pipe.decision_function(X_core))

        if self.rich_gbdt is None or self.gbdt_weight <= 0.0:
            return np.clip(p_core, 0.05, 0.95)

        X_all = X[ALL_FEATURE_COLS_V5].values
        p_g_fwd = self.rich_gbdt.predict_proba(X_all)[:, 1]
        p_g_rev = self.rich_gbdt.predict_proba(-X_all)[:, 1]
        p_gbdt = 0.5 * (p_g_fwd + (1.0 - p_g_rev))

        p_blend = (1.0 - self.gbdt_weight) * p_core + self.gbdt_weight * p_gbdt
        return np.clip(p_blend, 0.05, 0.95)


def fit_v5_ensemble(
    train_df: pd.DataFrame,
    stats_sources: str | Iterable[str] | None = "data",
    map_pool_csv: str | None = "data/map_pools.csv",
    reg_c: float = 0.35,
    decay: float = 0.003,
    tier_weights: dict[str, float] | None = None,
) -> V5EnsembleModel:
    X_tr = build_features_v5(
        train_df,
        stats_sources=stats_sources,
        map_pool_csv=map_pool_csv,
        fixed_as_of=None,
    )
    X_sw = swap_features_v5(X_tr)

    y_tr = train_df["winner"].astype(int).values
    y_all = np.concatenate([y_tr, 1 - y_tr])
    X_all = pd.concat([X_tr, X_sw], ignore_index=True)

    days_ago = (train_df["date_dt"].max() - train_df["date_dt"]).dt.days.clip(lower=0).values
    tw_map = tier_weights or DEFAULT_TIER_WEIGHTS
    if "event_tier" in train_df.columns:
        t_mult = np.array(
            [tw_map.get(str(t).strip().lower(), 0.80) for t in train_df["event_tier"]],
            dtype=float,
        )
    else:
        t_mult = np.ones(len(train_df), dtype=float)

    base_w = np.exp(-decay * days_ago) * t_mult
    w_all = np.concatenate([base_w, base_w])

    # Model A: Core Logistic Regression (100% coverage, zero NaNs)
    core_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=reg_c, max_iter=1000)),
    ])
    core_pipe.fit(X_all[CORE_FEATURE_COLS_V5].values, y_all, clf__sample_weight=w_all)
    core_coefs = dict(zip(CORE_FEATURE_COLS_V5, core_pipe.named_steps["clf"].coef_[0]))

    # Rich feature coverage across training matches
    rich_present = X_tr[RICH_FEATURE_COLS_V5].notna().any(axis=1)
    rich_coverage = float(rich_present.mean()) if len(X_tr) > 0 else 0.0

    # Model B: HistGradientBoostingClassifier (native NaN handling)
    rich_gbdt: HistGradientBoostingClassifier | None = None
    gbdt_weight = 0.0
    if len(train_df) >= 60:
        rich_gbdt = HistGradientBoostingClassifier(
            max_depth=3,
            min_samples_leaf=20,
            l2_regularization=6.0,
            learning_rate=0.04,
            max_iter=70,
            random_state=42,
        )
        rich_gbdt.fit(X_all[ALL_FEATURE_COLS_V5].values, y_all, sample_weight=w_all)
        # Adaptive weight: conservative (0.15) when rich stats are sparse, grows up to 0.40 as 2027 snapshots accumulate
        gbdt_weight = float(min(0.40, 0.12 + 0.35 * rich_coverage))

    return V5EnsembleModel(
        core_pipe=core_pipe,
        rich_gbdt=rich_gbdt,
        gbdt_weight=round(gbdt_weight, 3),
        rich_coverage=round(rich_coverage, 4),
        core_coefs=core_coefs,
        n_train=len(train_df),
    )


def series_score_distribution(map_probs: list[float]) -> dict[str, float]:
    """
    Exact probability distribution over final series scores for BO1, BO3, or BO5.
    Stops simulating maps as soon as either team reaches `needed` map wins.
    """
    k = len(map_probs)
    if k == 1:
        p1 = float(map_probs[0])
        return {"1-0": p1, "0-1": 1.0 - p1}

    needed = (k // 2) + 1
    # state: (wins_a, wins_b) -> probability
    states: dict[tuple[int, int], float] = {(0, 0): 1.0}
    final_scores: dict[tuple[int, int], float] = {}

    for p in map_probs:
        nxt: dict[tuple[int, int], float] = {}
        for (wa, wb), prob in states.items():
            # Team A wins map
            nwa, nwb = wa + 1, wb
            if nwa == needed:
                final_scores[(nwa, nwb)] = final_scores.get((nwa, nwb), 0.0) + prob * p
            else:
                nxt[(nwa, nwb)] = nxt.get((nwa, nwb), 0.0) + prob * p
            # Team B wins map
            nwa2, nwb2 = wa, wb + 1
            if nwb2 == needed:
                final_scores[(nwa2, nwb2)] = final_scores.get((nwa2, nwb2), 0.0) + prob * (1.0 - p)
            else:
                nxt[(nwa2, nwb2)] = nxt.get((nwa2, nwb2), 0.0) + prob * (1.0 - p)
        states = nxt

    # Order cleanly: e.g. 2-0, 2-1, 1-2, 0-2 (or 3-0..0-3 for BO5)
    ordered_keys = (
        [(needed, b) for b in range(needed)]
        + [(a, needed) for a in range(needed - 1, -1, -1)]
    )
    return {f"{a}-{b}": float(final_scores.get((a, b), 0.0)) for a, b in ordered_keys}


def predict_match_v5(
    model: V5EnsembleModel,
    team_a: str,
    team_b: str,
    rank_a: int,
    rank_b: int,
    wr3_a: float,
    wr3_b: float,
    match_format: str,
    stats_sources: str | Iterable[str] | None,
    as_of_date: str,
    map_pool: dict[str, dict[str, dict]],
    map_weight: float = 0.25,
    stage: str = "Stage 1",
    map_pool_csv: str | None = "data/map_pools.csv",
    p_base_override: float | None = None,
) -> dict:
    fmt = match_format.strip().upper()
    if p_base_override is not None:
        p_base = float(p_base_override)
    else:
        one = pd.DataFrame([{
            "date": as_of_date,
            "event_name": "Season Event",
            "event_tier": "Major",
            "stage": stage,
            "format": fmt,
            "team_a": team_a,
            "team_b": team_b,
            "rank_a": rank_a,
            "rank_b": rank_b,
            "winrate_3m_a": wr3_a,
            "winrate_3m_b": wr3_b,
        }])
        x_row = build_features_v5(one, stats_sources=stats_sources, map_pool_csv=map_pool_csv, fixed_as_of=as_of_date)
        p_base = float(model.predict_proba_batch(x_row)[0])

    veto = simulate_veto(team_a, team_b, fmt, map_pool)
    played = veto["played_maps"]
    pool_a = _get_team_pool(map_pool, team_a)
    pool_b = _get_team_pool(map_pool, team_b)

    map_details = []
    map_probs = []
    base_l = logit(p_base)
    for m in played:
        wa = pool_a[m]["eff_wr"]
        wb = pool_b[m]["eff_wr"]
        adj_l = base_l + map_weight * 4.0 * (wa - wb)
        pm = float(np.clip(sigmoid(adj_l), 0.05, 0.95))
        map_probs.append(pm)
        map_details.append({
            "Map": m,
            f"{team_a} Eff WR %": round(wa * 100.0, 1),
            f"{team_b} Eff WR %": round(wb * 100.0, 1),
            f"P({team_a}) %": round(pm * 100.0, 1),
        })

    score_dist = series_score_distribution(map_probs)
    most_likely_score = max(score_dist.items(), key=lambda kv: kv[1])[0]
    p_series = series_win_prob_from_maps(map_probs)

    return {
        "p_base": p_base,
        "p_series": float(np.clip(p_series, 0.05, 0.95)),
        "played_maps": played,
        "veto_steps": veto["steps"],
        "map_details": map_details,
        "score_dist": score_dist,
        "most_likely_score": most_likely_score,
    }


def _batch_base_probs_v5(
    model: V5EnsembleModel,
    teams: list[str],
    ranks: list[int],
    wrs: list[float],
    match_format: str,
    stats_sources: str | Iterable[str] | None,
    as_of_date: str,
    stage: str,
    map_pool_csv: str | None = "data/map_pools.csv",
) -> np.ndarray:
    n = len(teams)
    pair_rows = []
    coords = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            coords.append((i, j))
            pair_rows.append({
                "date": as_of_date,
                "event_name": "Season Event",
                "event_tier": "Major",
                "stage": stage,
                "format": match_format,
                "team_a": teams[i],
                "team_b": teams[j],
                "rank_a": ranks[i],
                "rank_b": ranks[j],
                "winrate_3m_a": wrs[i],
                "winrate_3m_b": wrs[j],
            })
    mat = np.zeros((n, n), dtype=float)
    if not pair_rows:
        return mat
    X_batch = build_features_v5(
        pd.DataFrame(pair_rows),
        stats_sources=stats_sources,
        map_pool_csv=map_pool_csv,
        fixed_as_of=as_of_date,
    )
    probs = model.predict_proba_batch(X_batch)
    for (i, j), p in zip(coords, probs):
        mat[i, j] = float(p)
    return mat


def simulate_swiss_v5(
    model: V5EnsembleModel,
    teams_df: pd.DataFrame,
    stats_sources: str | Iterable[str] | None,
    as_of_date: str,
    map_pool: dict[str, dict[str, dict]],
    map_weight: float = 0.25,
    n_sims: int = 10000,
    seed: int = 42,
    overqual_cap: float = 85.0,
    overqual_mult: float = 1.2,
    stage: str = "Stage 1",
    r1_pairings: list[tuple[str, str]] | None = None,
    map_pool_csv: str | None = "data/map_pools.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = len(teams_df)
    teams = teams_df["team"].tolist()
    ranks = teams_df["vrs_rank"].tolist()
    wrs = teams_df["map_winrate"].tolist()

    base_bo1 = _batch_base_probs_v5(model, teams, ranks, wrs, "BO1", stats_sources, as_of_date, stage, map_pool_csv)
    base_bo3 = _batch_base_probs_v5(model, teams, ranks, wrs, "BO3", stats_sources, as_of_date, stage, map_pool_csv)

    p_bo1 = np.zeros((n, n))
    p_bo3 = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            r1 = predict_match_v5(
                model, teams[i], teams[j], ranks[i], ranks[j], wrs[i], wrs[j],
                "BO1", stats_sources, as_of_date, map_pool, map_weight, stage=stage,
                p_base_override=base_bo1[i, j],
            )
            r3 = predict_match_v5(
                model, teams[i], teams[j], ranks[i], ranks[j], wrs[i], wrs[j],
                "BO3", stats_sources, as_of_date, map_pool, map_weight, stage=stage,
                p_base_override=base_bo3[i, j],
            )
            p_bo1[i, j] = r1["p_series"]
            p_bo3[i, j] = r3["p_series"]

    r1_pairs = _resolve_r1_index_pairs(teams, r1_pairings=r1_pairings)
    r1_rows = []
    for t1, t2 in r1_pairs:
        res1_pair = predict_match_v5(
            model, teams[t1], teams[t2], ranks[t1], ranks[t2], wrs[t1], wrs[t2],
            "BO1", stats_sources, as_of_date, map_pool, map_weight, stage=stage,
            p_base_override=base_bo1[t1, t2],
        )
        pa = round(res1_pair["p_series"] * 100.0, 1)
        pb_base = round(res1_pair["p_base"] * 100.0, 1)
        dec_map = res1_pair["played_maps"][0]
        wa_m = round(_get_team_pool(map_pool, teams[t1])[dec_map]["eff_wr"] * 100.0, 1)
        wb_m = round(_get_team_pool(map_pool, teams[t2])[dec_map]["eff_wr"] * 100.0, 1)
        r1_rows.append({
            "Match": f"#{t1+1} {teams[t1]} vs #{t2+1} {teams[t2]}",
            "Veto Decider": dec_map,
            "Map WR (A vs B)": f"{wa_m}% vs {wb_m}%",
            "V5 Base %": f"{pb_base}%",
            "Final P(A) %": pa,
            "Final P(B) %": round(100.0 - pa, 1),
            "Favorite": teams[t1] if pa >= 50.0 else teams[t2],
        })

    c_3_0 = np.zeros(n)
    c_qual = np.zeros(n)
    c_3_1_2 = np.zeros(n)
    c_0_3 = np.zeros(n)

    rng = np.random.default_rng(seed)
    for _ in range(n_sims):
        wins = np.zeros(n, dtype=int)
        losses = np.zeros(n, dtype=int)
        opponents: list[list[int]] = [[] for _ in range(n)]
        played: set[tuple[int, int]] = set()

        for t1, t2 in r1_pairs:
            played.update({(t1, t2), (t2, t1)})
            opponents[t1].append(t2)
            opponents[t2].append(t1)
            if rng.random() < p_bo1[t1, t2]:
                wins[t1] += 1
                losses[t2] += 1
            else:
                wins[t2] += 1
                losses[t1] += 1

        for _ in range(2, 6):
            active = [i for i in range(n) if wins[i] < 3 and losses[i] < 3]
            if not active:
                break
            buchholz = {i: sum(int(wins[o]) - int(losses[o]) for o in opponents[i]) for i in active}
            pools: dict[tuple[int, int], list[int]] = {}
            for idx in active:
                pools.setdefault((int(wins[idx]), int(losses[idx])), []).append(idx)

            for (w_rec, l_rec), pool in sorted(pools.items(), key=lambda kv: (-kv[0][0], kv[0][1])):
                pool.sort(key=lambda idx: (-buchholz[idx], idx))
                mat = p_bo3 if (w_rec == 2 or l_rec == 2) else p_bo1
                unpaired = pool.copy()
                while len(unpaired) >= 2:
                    t1 = unpaired.pop(0)
                    opp_pos = len(unpaired) - 1
                    while opp_pos > 0 and (t1, unpaired[opp_pos]) in played:
                        opp_pos -= 1
                    t2 = unpaired.pop(opp_pos)
                    played.update({(t1, t2), (t2, t1)})
                    opponents[t1].append(t2)
                    opponents[t2].append(t1)
                    if rng.random() < mat[t1, t2]:
                        wins[t1] += 1
                        losses[t2] += 1
                    else:
                        wins[t2] += 1
                        losses[t1] += 1

        for i in range(n):
            if wins[i] == 3 and losses[i] == 0:
                c_3_0[i] += 1
                c_qual[i] += 1
            elif wins[i] == 3:
                c_qual[i] += 1
                c_3_1_2[i] += 1
            elif losses[i] == 3 and wins[i] == 0:
                c_0_3[i] += 1

    p_3_0 = (c_3_0 / n_sims) * 100.0
    p_qual = (c_qual / n_sims) * 100.0
    p_3_1_2 = (c_3_1_2 / n_sims) * 100.0
    p_0_3 = (c_0_3 / n_sims) * 100.0

    overqual_penalty = np.where(p_qual > overqual_cap, (p_qual - overqual_cap) * overqual_mult, 0.0)
    score_3_0 = p_3_0 * (p_3_0 / np.maximum(p_3_1_2, 1.0)) - overqual_penalty

    sim_df = pd.DataFrame({
        "Seed": teams_df["seed"].values,
        "Team": teams,
        "VRS Rank": ranks,
        "Rating": teams_df["team_rating"].values,
        "Winrate 3M %": np.round(np.array(wrs) * 100.0, 1),
        "3-0 %": np.round(p_3_0, 1),
        "Score 3-0": np.round(score_3_0, 2),
        "3-1/3-2 %": np.round(p_3_1_2, 1),
        "0-3 %": np.round(p_0_3, 1),
        "Qual %": np.round(p_qual, 1),
    })
    return sim_df, pd.DataFrame(r1_rows)


def simulate_playoffs_v5(
    model: V5EnsembleModel,
    teams_df: pd.DataFrame,
    stats_sources: str | Iterable[str] | None,
    as_of_date: str,
    map_pool: dict[str, dict[str, dict]],
    map_weight: float = 0.25,
    n_sims: int = 10000,
    seed: int = 42,
    qf_pairings: list[tuple[str, str]] | None = None,
    grand_final_format: str = "BO5",
    map_pool_csv: str | None = "data/map_pools.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = len(teams_df)
    teams = teams_df["team"].tolist()
    ranks = teams_df["vrs_rank"].tolist()
    wrs = teams_df["map_winrate"].tolist()
    gf_fmt = grand_final_format.strip().upper()

    base_bo3 = _batch_base_probs_v5(model, teams, ranks, wrs, "BO3", stats_sources, as_of_date, "Playoffs", map_pool_csv)
    base_gf = (
        _batch_base_probs_v5(model, teams, ranks, wrs, gf_fmt, stats_sources, as_of_date, "Playoffs", map_pool_csv)
        if gf_fmt != "BO3"
        else base_bo3
    )

    p_bo3 = np.zeros((n, n))
    p_gf = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            r3 = predict_match_v5(
                model, teams[i], teams[j], ranks[i], ranks[j], wrs[i], wrs[j],
                "BO3", stats_sources, as_of_date, map_pool, map_weight, stage="Playoffs",
                p_base_override=base_bo3[i, j],
            )
            p_bo3[i, j] = r3["p_series"]
            if gf_fmt == "BO3":
                p_gf[i, j] = r3["p_series"]
            else:
                rgf = predict_match_v5(
                    model, teams[i], teams[j], ranks[i], ranks[j], wrs[i], wrs[j],
                    gf_fmt, stats_sources, as_of_date, map_pool, map_weight, stage="Playoffs",
                    p_base_override=base_gf[i, j],
                )
                p_gf[i, j] = rgf["p_series"]

    qf_pairs = _resolve_r1_index_pairs(teams, r1_pairings=qf_pairings)
    qf_rows = []
    for t1, t2 in qf_pairs:
        res = predict_match_v5(
            model, teams[t1], teams[t2], ranks[t1], ranks[t2], wrs[t1], wrs[t2],
            "BO3", stats_sources, as_of_date, map_pool, map_weight, stage="Playoffs",
            p_base_override=base_bo3[t1, t2],
        )
        pa = round(res["p_series"] * 100.0, 1)
        qf_rows.append({
            "Match": f"QF: #{t1+1} {teams[t1]} vs #{t2+1} {teams[t2]}",
            "Maps (BO3)": ", ".join(res["played_maps"]),
            "Likely Score": res["most_likely_score"],
            "Final P(A) %": pa,
            "Final P(B) %": round(100.0 - pa, 1),
            "Favorite": teams[t1] if pa >= 50.0 else teams[t2],
        })

    c_sf = np.zeros(n)
    c_gf = np.zeros(n)
    c_win = np.zeros(n)
    rng = np.random.default_rng(seed)

    for _ in range(n_sims):
        sf_teams = []
        for t1, t2 in qf_pairs:
            w = t1 if rng.random() < p_bo3[t1, t2] else t2
            sf_teams.append(w)
            c_sf[w] += 1

        gf_teams = []
        for idx in range(0, len(sf_teams) - 1, 2):
            a, b = sf_teams[idx], sf_teams[idx + 1]
            w = a if rng.random() < p_bo3[a, b] else b
            gf_teams.append(w)
            c_gf[w] += 1

        if len(gf_teams) >= 2:
            a, b = gf_teams[0], gf_teams[1]
            champ = a if rng.random() < p_gf[a, b] else b
            c_win[champ] += 1
        elif len(gf_teams) == 1:
            c_win[gf_teams[0]] += 1

    probs_df = pd.DataFrame({
        "Seed": teams_df["seed"].values,
        "Team": teams,
        "VRS Rank": ranks,
        "Rating": teams_df["team_rating"].values,
        "SF %": np.round((c_sf / n_sims) * 100.0, 1),
        "Final %": np.round((c_gf / n_sims) * 100.0, 1),
        "Champion %": np.round((c_win / n_sims) * 100.0, 1),
    }).sort_values("Champion %", ascending=False).reset_index(drop=True)

    return probs_df, pd.DataFrame(qf_rows)


def run_event_backtest_v5(
    matches_df: pd.DataFrame,
    event_name: str,
    cutoff_date: str,
    stats_sources: str | Iterable[str] | None = "data",
    map_pool_csv: str | None = "data/map_pools.csv",
) -> dict:
    """Fast, leakage-free event backtest for the UI Backtest & Model Lab."""
    cutoff_ts = pd.to_datetime(cutoff_date)
    train_df = matches_df[matches_df["date_dt"] < cutoff_ts].copy().reset_index(drop=True)
    eval_df = matches_df[
        (matches_df["event_name"].astype(str) == event_name)
        & (matches_df["date_dt"] >= cutoff_ts)
    ].copy().reset_index(drop=True)

    if len(train_df) < 20 or eval_df.empty:
        return {"error": f"Date insuficiente (train={len(train_df)}, eval={len(eval_df)})."}

    model = fit_v5_ensemble(train_df, stats_sources=stats_sources, map_pool_csv=map_pool_csv)
    X_ev = build_features_v5(eval_df, stats_sources=stats_sources, map_pool_csv=map_pool_csv, fixed_as_of=cutoff_date)
    probs = model.predict_proba_batch(X_ev)
    y = eval_df["winner"].astype(int).to_numpy()
    preds = (probs >= 0.5).astype(int)

    stage_rows = []
    ev_with_p = eval_df.assign(p_a=np.round(probs, 3), pred=preds, ok=(preds == y))
    for stg, grp in ev_with_p.groupby("stage", sort=False):
        yg = grp["winner"].astype(int).to_numpy()
        pg = grp["p_a"].to_numpy()
        stage_rows.append({
            "Stage": stg,
            "Matches": len(grp),
            "Accuracy %": round(float(grp["ok"].mean() * 100.0), 1),
            "LogLoss": round(float(log_loss(yg, pg, labels=[0, 1])), 4),
            "Brier": round(float(brier_score_loss(yg, pg)), 4),
        })

    # Calibration buckets
    fav_p = np.where(probs >= 0.5, probs, 1.0 - probs)
    fav_hit = np.where(probs >= 0.5, y == 1, y == 0).astype(float)
    cal_rows = []
    for lo, hi in [(0.50, 0.60), (0.60, 0.70), (0.70, 0.80), (0.80, 1.01)]:
        m = (fav_p >= lo) & (fav_p < hi)
        cnt = int(m.sum())
        cal_rows.append({
            "Bucket": f"{int(lo*100)}-{min(100, int(hi*100))}%",
            "Count": cnt,
            "Predicted %": round(float(fav_p[m].mean() * 100.0), 1) if cnt else 0.0,
            "Actual %": round(float(fav_hit[m].mean() * 100.0), 1) if cnt else 0.0,
        })

    # Top upsets
    ev_with_p["p_winner"] = np.where(y == 1, probs, 1.0 - probs)
    ev_with_p["winner_name"] = np.where(y == 1, ev_with_p["team_a"], ev_with_p["team_b"])
    upsets = (
        ev_with_p.sort_values("p_winner", ascending=True)
        .head(8)[["date", "stage", "format", "team_a", "team_b", "winner_name", "p_winner"]]
        .copy()
    )
    upsets["p_winner"] = np.round(upsets["p_winner"] * 100.0, 1)
    upsets = upsets.rename(columns={"winner_name": "Actual Winner", "p_winner": "Model P(Winner) %"})

    return {
        "n_train": len(train_df),
        "n_eval": len(eval_df),
        "accuracy": float((preds == y).mean()),
        "log_loss": float(log_loss(y, probs, labels=[0, 1])),
        "brier": float(brier_score_loss(y, probs)),
        "roc_auc": float(roc_auc_score(y, probs)) if len(set(y)) == 2 else np.nan,
        "gbdt_weight": model.gbdt_weight,
        "rich_coverage": model.rich_coverage,
        "stage_df": pd.DataFrame(stage_rows),
        "cal_df": pd.DataFrame(cal_rows),
        "upsets_df": upsets,
    }
