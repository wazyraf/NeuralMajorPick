from __future__ import annotations

import os
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features_v4 import (
    FEATURE_COLS_V4,
    SPARSE_VRS_FEATURE_COLS,
    build_features_v4,
    swap_features_v4,
)

SINGAPORE_S1_SEEDS = [
    "PARIVISION", "Liquid", "Ninjas in Pyjamas", "FaZe",
    "9z", "Eternal Fire", "HEROIC", "M80",
    "100 Thieves", "DENDELE", "Wildcard", "Lynn Vision",
    "BC.Game", "Imperial", "FlyQuest", "Chinggis Warriors",
]

SINGAPORE_S1_R1_PAIRS: list[tuple[str, str]] = [
    ("Eternal Fire", "FlyQuest"),
    ("FaZe", "Wildcard"),
    ("PARIVISION", "DENDELE"),
    ("Liquid", "BC.Game"),
    ("100 Thieves", "Chinggis Warriors"),
    ("Ninjas in Pyjamas", "M80"),
    ("9z", "Lynn Vision"),
    ("HEROIC", "Imperial"),
]

STAGE_2_SEEDS = [
    "Natus Vincere", "The MongolZ", "Nemiga", "FUT",
    "G2", "PARIVISION", "Liquid", "1win",
    "100 Thieves", "Astralis", "MIBR", "Ninjas in Pyjamas",
    "Eternal Fire", "Imperial", "FlyQuest", "Lynn Vision",
]

SINGAPORE_S2_R1_PAIRS: list[tuple[str, str]] = [
    ("FUT", "FlyQuest"),
    ("Nemiga", "Ninjas in Pyjamas"),
    ("G2", "Liquid"),
    ("1win", "Eternal Fire"),
    ("Natus Vincere", "PARIVISION"),
    ("Astralis", "Imperial"),
    ("The MongolZ", "Lynn Vision"),
    ("MIBR", "100 Thieves"),
]

ACTIVE_MAPS = ["Anubis", "Cache", "Nuke", "Dust2", "Ancient", "Inferno", "Mirage"]

DEFAULT_TIER_WEIGHTS = {
    "major": 1.25,
    "s-tier lan": 1.00,
    "a-tier lan": 0.85,
    "online": 0.65,
}


def sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def logit(p: float) -> float:
    p_c = float(np.clip(p, 0.01, 0.99))
    return float(np.log(p_c / (1.0 - p_c)))


def load_matches_clean(matches_csv: str) -> pd.DataFrame:
    df = pd.read_csv(matches_csv)
    df["date_dt"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date_dt", "winner"]).sort_values("date_dt", ascending=True).reset_index(drop=True)
    return df


def _default_team_map_pool(base_wr: float = 0.50) -> dict[str, dict]:
    prior_wr = float(np.clip(0.5 * base_wr + 0.5 * 0.50, 0.25, 0.75))
    return {
        m: {"maps_played": 0, "raw_wr": np.nan, "eff_wr": prior_wr}
        for m in ACTIVE_MAPS
    }


def load_map_pool(
    map_pool_csv: str,
    teams_df: pd.DataFrame,
    as_of_date: str | None = None,
    shrink_k: float = 8.0,
) -> dict[str, dict[str, dict]]:
    overall_wr_map = {
        str(r["team"]).strip().lower(): float(r["map_winrate"])
        for _, r in teams_df.iterrows()
    }
    raw: dict[str, dict[str, tuple[int, float]]] = {}
    if map_pool_csv and os.path.exists(map_pool_csv):
        mdf = pd.read_csv(map_pool_csv)
        if "snapshot_date" in mdf.columns and as_of_date:
            cutoff_ts = pd.to_datetime(as_of_date)
            mdf["snap_dt"] = pd.to_datetime(mdf["snapshot_date"], errors="coerce")
            mdf = mdf[mdf["snap_dt"].notna() & (mdf["snap_dt"] < cutoff_ts)].sort_values("snap_dt")
        for _, r in mdf.iterrows():
            tk = str(r["team"]).strip().lower()
            mp = str(r["map"]).strip()
            cnt_val = pd.to_numeric(r["maps_played"], errors="coerce")
            wr_val = pd.to_numeric(r["map_winrate"], errors="coerce")
            cnt = int(cnt_val) if pd.notna(cnt_val) else 0
            wr = float(wr_val) if pd.notna(wr_val) else 0.0
            raw.setdefault(tk, {})[mp] = (cnt, wr)

    pool: dict[str, dict[str, dict]] = {}
    for _, r in teams_df.iterrows():
        t_name = str(r["team"])
        tk = t_name.strip().lower()
        base_wr = overall_wr_map.get(tk, 0.50)
        # Blend team base_wr with 0.50 so regional/small-sample winrates don't over-inflate map priors
        prior_wr = 0.65 * base_wr + 0.35 * 0.50
        pool[t_name] = {}
        for m in ACTIVE_MAPS:
            cnt, wr = raw.get(tk, {}).get(m, (0, 0.0))
            if cnt > 0:
                eff_wr = (cnt * wr + shrink_k * prior_wr) / (cnt + shrink_k)
            else:
                eff_wr = max(0.20, prior_wr - 0.14)
            pool[t_name][m] = {
                "maps_played": cnt,
                "raw_wr": wr if cnt > 0 else np.nan,
                "eff_wr": float(eff_wr),
            }
    return pool


def _get_team_pool(map_pool: dict[str, dict[str, dict]], team: str) -> dict[str, dict]:
    if team in map_pool:
        return map_pool[team]
    tl = team.strip().lower()
    for k, v in map_pool.items():
        if k.strip().lower() == tl:
            return v
    return _default_team_map_pool(0.50)


def simulate_veto(
    team_a: str,
    team_b: str,
    match_format: str,
    map_pool: dict[str, dict[str, dict]],
) -> dict:
    rem = ACTIVE_MAPS.copy()
    steps: list[dict] = []
    pool_a = _get_team_pool(map_pool, team_a)
    pool_b = _get_team_pool(map_pool, team_b)
    pools = {team_a: pool_a, team_b: pool_b}

    def best_ban_for(chooser: str, opponent: str, candidates: list[str]) -> str:
        return min(
            candidates,
            key=lambda m: (
                pools[chooser][m]["eff_wr"] - 0.65 * pools[opponent][m]["eff_wr"],
                pools[chooser][m]["maps_played"],
            ),
        )

    def best_pick_for(chooser: str, opponent: str, candidates: list[str]) -> str:
        return max(
            candidates,
            key=lambda m: (
                pools[chooser][m]["eff_wr"] - 0.55 * pools[opponent][m]["eff_wr"],
                pools[chooser][m]["maps_played"],
            ),
        )

    fmt = match_format.strip().upper()
    if fmt == "BO1":
        sequence = [
            (team_a, team_b, "Ban"),
            (team_a, team_b, "Ban"),
            (team_b, team_a, "Ban"),
            (team_b, team_a, "Ban"),
            (team_b, team_a, "Ban"),
            (team_a, team_b, "Ban"),
        ]
        for chooser, opp, action in sequence:
            chosen = best_ban_for(chooser, opp, rem)
            rem.remove(chosen)
            steps.append({"Step": f"{chooser} {action}", "Map": chosen})
        decider = rem[0]
        steps.append({"Step": "Decider (BO1)", "Map": decider})
        return {"played_maps": [decider], "steps": steps}

    if fmt == "BO5":
        b1 = best_ban_for(team_a, team_b, rem); rem.remove(b1); steps.append({"Step": f"{team_a} Ban", "Map": b1})
        b2 = best_ban_for(team_b, team_a, rem); rem.remove(b2); steps.append({"Step": f"{team_b} Ban", "Map": b2})
        p1 = best_pick_for(team_a, team_b, rem); rem.remove(p1); steps.append({"Step": f"{team_a} Pick (Map 1)", "Map": p1})
        p2 = best_pick_for(team_b, team_a, rem); rem.remove(p2); steps.append({"Step": f"{team_b} Pick (Map 2)", "Map": p2})
        p3 = best_pick_for(team_a, team_b, rem); rem.remove(p3); steps.append({"Step": f"{team_a} Pick (Map 3)", "Map": p3})
        p4 = best_pick_for(team_b, team_a, rem); rem.remove(p4); steps.append({"Step": f"{team_b} Pick (Map 4)", "Map": p4})
        dec = rem[0]
        steps.append({"Step": "Decider (Map 5)", "Map": dec})
        return {"played_maps": [p1, p2, p3, p4, dec], "steps": steps}

    # Default BO3: Ban-Ban-Pick-Pick-Ban-Ban-Decider
    b1 = best_ban_for(team_a, team_b, rem); rem.remove(b1); steps.append({"Step": f"{team_a} Ban", "Map": b1})
    b2 = best_ban_for(team_b, team_a, rem); rem.remove(b2); steps.append({"Step": f"{team_b} Ban", "Map": b2})
    p1 = best_pick_for(team_a, team_b, rem); rem.remove(p1); steps.append({"Step": f"{team_a} Pick (Map 1)", "Map": p1})
    p2 = best_pick_for(team_b, team_a, rem); rem.remove(p2); steps.append({"Step": f"{team_b} Pick (Map 2)", "Map": p2})
    b3 = best_ban_for(team_a, team_b, rem); rem.remove(b3); steps.append({"Step": f"{team_a} Ban", "Map": b3})
    b4 = best_ban_for(team_b, team_a, rem); rem.remove(b4); steps.append({"Step": f"{team_b} Ban", "Map": b4})
    dec = rem[0]
    steps.append({"Step": "Decider (Map 3)", "Map": dec})
    return {"played_maps": [p1, p2, dec], "steps": steps}


def series_win_prob_from_maps(map_probs: list[float]) -> float:
    """Exact probability of winning a BO1 (1 map), BO3 (3 maps), or BO5 (5 maps) series."""
    k = len(map_probs)
    if k == 1:
        return float(map_probs[0])
    # Dynamic programming over independent map outcomes
    dp = [1.0]
    for p in map_probs:
        nxt = [0.0] * (len(dp) + 1)
        for w, prob in enumerate(dp):
            nxt[w] += prob * (1.0 - p)
            nxt[w + 1] += prob * p
        dp = nxt
    needed = (k // 2) + 1
    return float(sum(dp[needed:]))


class SparseCoverageMasker(BaseEstimator, TransformerMixin):
    """Zeros out sparse VRS-only feature columns whose training non-zero coverage is below `min_coverage`."""

    def __init__(self, sparse_indices: tuple[int, ...] = (), min_coverage: float = 0.25):
        self.sparse_indices = sparse_indices
        self.min_coverage = min_coverage

    def fit(self, X: np.ndarray, y=None):
        arr = np.asarray(X, dtype=float)
        self.zero_indices_: list[int] = []
        for idx in self.sparse_indices:
            if idx < arr.shape[1]:
                cov = float(np.mean(np.abs(arr[:, idx]) > 1e-9))
                if cov < self.min_coverage:
                    self.zero_indices_.append(idx)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.array(X, dtype=float, copy=True)
        for idx in getattr(self, "zero_indices_", []):
            if idx < arr.shape[1]:
                arr[:, idx] = 0.0
        return arr


def fit_v4_model(
    train_df: pd.DataFrame,
    stats_csv: str | Iterable[str] | None,
    reg_c: float = 0.35,
    decay: float = 0.003,
    tier_weights: dict[str, float] | None = None,
    min_vrs_coverage: float = 0.25,
) -> tuple[Pipeline, dict[str, float]]:
    X_tr = build_features_v4(train_df, stats_csv=stats_csv, fixed_as_of=None)
    X_tr_sw = swap_features_v4(X_tr)

    y_tr = train_df["winner"].astype(int).values
    y_all = np.concatenate([y_tr, 1 - y_tr])
    X_all = pd.concat([X_tr, X_tr_sw], ignore_index=True)

    days_ago = (train_df["date_dt"].max() - train_df["date_dt"]).dt.days.clip(lower=0).values
    tw_map = tier_weights or DEFAULT_TIER_WEIGHTS
    if "event_tier" in train_df.columns:
        t_mult = np.array([
            tw_map.get(str(t).strip().lower(), 0.80)
            for t in train_df["event_tier"]
        ], dtype=float)
    else:
        t_mult = np.ones(len(train_df), dtype=float)

    base_w = np.exp(-decay * days_ago) * t_mult
    w_all = np.concatenate([base_w, base_w])

    sparse_idx = tuple(
        FEATURE_COLS_V4.index(c) for c in SPARSE_VRS_FEATURE_COLS if c in FEATURE_COLS_V4
    )
    pipe = Pipeline([
        ("masker", SparseCoverageMasker(sparse_indices=sparse_idx, min_coverage=min_vrs_coverage)),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=reg_c, max_iter=1000)),
    ])
    pipe.fit(X_all.values, y_all, clf__sample_weight=w_all)

    coefs = dict(zip(FEATURE_COLS_V4, pipe.named_steps["clf"].coef_[0]))
    return pipe, coefs


def predict_base_prob(
    pipe: Pipeline,
    team_a: str,
    team_b: str,
    rank_a: int,
    rank_b: int,
    wr3_a: float,
    wr3_b: float,
    match_format: str,
    stats_csv: str | Iterable[str] | None,
    as_of_date: str,
    stage: str = "Stage 1",
    event_name: str = "PGL Major Singapore 2026",
    event_tier: str = "Major",
) -> float:
    one = pd.DataFrame([{
        "date": as_of_date,
        "event_name": event_name,
        "event_tier": event_tier,
        "stage": stage,
        "format": match_format,
        "team_a": team_a,
        "team_b": team_b,
        "rank_a": rank_a,
        "rank_b": rank_b,
        "winrate_3m_a": wr3_a,
        "winrate_3m_b": wr3_b,
    }])
    x_row = build_features_v4(one, stats_csv=stats_csv, fixed_as_of=as_of_date)
    return float(np.clip(sigmoid(pipe.decision_function(x_row.values)[0]), 0.05, 0.95))


def predict_match_with_veto(
    pipe: Pipeline,
    team_a: str,
    team_b: str,
    rank_a: int,
    rank_b: int,
    wr3_a: float,
    wr3_b: float,
    match_format: str,
    stats_csv: str | Iterable[str] | None,
    as_of_date: str,
    map_pool: dict[str, dict[str, dict]],
    map_weight: float = 0.35,
    stage: str = "Stage 1",
    p_base_override: float | None = None,
) -> dict:
    fmt = match_format.strip().upper()
    p_base = (
        float(p_base_override)
        if p_base_override is not None
        else predict_base_prob(
            pipe, team_a, team_b, rank_a, rank_b, wr3_a, wr3_b, fmt, stats_csv, as_of_date, stage=stage
        )
    )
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

    p_series = series_win_prob_from_maps(map_probs)
    return {
        "p_base": p_base,
        "p_series": float(np.clip(p_series, 0.05, 0.95)),
        "played_maps": played,
        "veto_steps": veto["steps"],
        "map_details": map_details,
    }


def build_singapore_teams_df(
    stats_csv: str,
    matches_df: pd.DataFrame,
    teams_list: list[str] | None = None,
    as_of_date: str | None = None,
) -> pd.DataFrame:
    """
    Construiește tabelul cu echipele etapei respectând strict `snapshot_date < as_of_date`
    (atunci când `as_of_date` este furnizat) pentru a preveni data leakage.
    """
    stats_df = pd.read_csv(stats_csv) if stats_csv and os.path.exists(stats_csv) else pd.DataFrame()
    cutoff_ts = pd.to_datetime(as_of_date) if as_of_date else None
    if not stats_df.empty and "snapshot_date" in stats_df.columns:
        stats_df["snap_dt"] = pd.to_datetime(stats_df["snapshot_date"], errors="coerce")
        if cutoff_ts is not None:
            stats_df = stats_df[stats_df["snap_dt"].notna() & (stats_df["snap_dt"] < cutoff_ts)]
        stats_df = stats_df.sort_values("snap_dt", ascending=True)

    m_filtered = matches_df
    if cutoff_ts is not None and "date_dt" in matches_df.columns:
        m_filtered = matches_df[matches_df["date_dt"] < cutoff_ts]

    seeds = teams_list if teams_list else SINGAPORE_S1_SEEDS
    rows = []
    for idx, t in enumerate(seeds, start=1):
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
            m_sub = m_filtered[
                (m_filtered["team_a"].astype(str).str.strip().str.lower() == t_clean.lower())
                | (m_filtered["team_b"].astype(str).str.strip().str.lower() == t_clean.lower())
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


def _resolve_r1_index_pairs(
    teams: list[str],
    r1_pairings: list[tuple[str, str]] | None = None,
) -> list[tuple[int, int]]:
    n = len(teams)
    half = n // 2
    name_to_idx = {t.strip().lower(): i for i, t in enumerate(teams)}
    pairs: list[tuple[int, int]] = []
    used: set[int] = set()

    if r1_pairings:
        for ta, tb in r1_pairings:
            ia = name_to_idx.get(str(ta).strip().lower())
            ib = name_to_idx.get(str(tb).strip().lower())
            if ia is not None and ib is not None and ia != ib and ia not in used and ib not in used:
                pairs.append((ia, ib))
                used.update({ia, ib})

    if not pairs:
        for i in range(half):
            pairs.append((i, i + half))
    return pairs


def _batch_base_probs(
    pipe: Pipeline,
    teams: list[str],
    ranks: list[int],
    wrs: list[float],
    match_format: str,
    stats_csv: str | Iterable[str] | None,
    as_of_date: str,
    stage: str,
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
                "event_name": "PGL Major Singapore 2026",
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
    X_batch = build_features_v4(pd.DataFrame(pair_rows), stats_csv=stats_csv, fixed_as_of=as_of_date)
    probs = np.clip(sigmoid(pipe.decision_function(X_batch.values)), 0.05, 0.95)
    for (i, j), p in zip(coords, probs):
        mat[i, j] = float(p)
    return mat


def simulate_swiss_16(
    pipe: Pipeline,
    teams_df: pd.DataFrame,
    stats_csv: str | Iterable[str] | None,
    as_of_date: str,
    map_pool: dict[str, dict[str, dict]],
    map_weight: float = 0.35,
    n_sims: int = 10000,
    seed: int = 42,
    overqual_cap: float = 85.0,
    overqual_mult: float = 1.2,
    stage: str = "Stage 1",
    r1_pairings: list[tuple[str, str]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = len(teams_df)
    teams = teams_df["team"].tolist()
    ranks = teams_df["vrs_rank"].tolist()
    wrs = teams_df["map_winrate"].tolist()

    base_bo1 = _batch_base_probs(pipe, teams, ranks, wrs, "BO1", stats_csv, as_of_date, stage)
    base_bo3 = _batch_base_probs(pipe, teams, ranks, wrs, "BO3", stats_csv, as_of_date, stage)

    p_bo1 = np.zeros((n, n))
    p_bo3 = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            res1 = predict_match_with_veto(
                pipe, teams[i], teams[j], ranks[i], ranks[j], wrs[i], wrs[j],
                "BO1", stats_csv, as_of_date, map_pool, map_weight, stage=stage,
                p_base_override=base_bo1[i, j],
            )
            res3 = predict_match_with_veto(
                pipe, teams[i], teams[j], ranks[i], ranks[j], wrs[i], wrs[j],
                "BO3", stats_csv, as_of_date, map_pool, map_weight, stage=stage,
                p_base_override=base_bo3[i, j],
            )
            p_bo1[i, j] = res1["p_series"]
            p_bo3[i, j] = res3["p_series"]

    r1_pairs = _resolve_r1_index_pairs(teams, r1_pairings=r1_pairings)
    r1_rows = []
    for t1, t2 in r1_pairs:
        res1_pair = predict_match_with_veto(
            pipe, teams[t1], teams[t2], ranks[t1], ranks[t2], wrs[t1], wrs[t2],
            "BO1", stats_csv, as_of_date, map_pool, map_weight, stage=stage,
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
            "V4 Base %": f"{pb_base}%",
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
                is_decisive = (w_rec == 2 or l_rec == 2)
                mat = p_bo3 if is_decisive else p_bo1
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


def simulate_playoffs_bracket(
    pipe: Pipeline,
    teams_df: pd.DataFrame,
    stats_csv: str | Iterable[str] | None,
    as_of_date: str,
    map_pool: dict[str, dict[str, dict]],
    map_weight: float = 0.35,
    n_sims: int = 10000,
    seed: int = 42,
    qf_pairings: list[tuple[str, str]] | None = None,
    grand_final_format: str = "BO5",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Simulează un bracket single-elimination de 8 echipe (QF BO3 -> SF BO3 -> GF BO3/BO5).
    Returnează (bracket_probs_df, qf_matchups_df).
    """
    n = len(teams_df)
    teams = teams_df["team"].tolist()
    ranks = teams_df["vrs_rank"].tolist()
    wrs = teams_df["map_winrate"].tolist()

    gf_fmt = grand_final_format.strip().upper()
    base_bo3 = _batch_base_probs(pipe, teams, ranks, wrs, "BO3", stats_csv, as_of_date, "Playoffs")
    base_gf = (
        _batch_base_probs(pipe, teams, ranks, wrs, gf_fmt, stats_csv, as_of_date, "Playoffs")
        if gf_fmt != "BO3"
        else base_bo3
    )

    p_bo3 = np.zeros((n, n))
    p_gf = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            r3 = predict_match_with_veto(
                pipe, teams[i], teams[j], ranks[i], ranks[j], wrs[i], wrs[j],
                "BO3", stats_csv, as_of_date, map_pool, map_weight, stage="Playoffs",
                p_base_override=base_bo3[i, j],
            )
            p_bo3[i, j] = r3["p_series"]
            if gf_fmt == "BO3":
                p_gf[i, j] = r3["p_series"]
            else:
                rgf = predict_match_with_veto(
                    pipe, teams[i], teams[j], ranks[i], ranks[j], wrs[i], wrs[j],
                    gf_fmt, stats_csv, as_of_date, map_pool, map_weight, stage="Playoffs",
                    p_base_override=base_gf[i, j],
                )
                p_gf[i, j] = rgf["p_series"]

    qf_pairs = _resolve_r1_index_pairs(teams, r1_pairings=qf_pairings)
    qf_rows = []
    for t1, t2 in qf_pairs:
        res = predict_match_with_veto(
            pipe, teams[t1], teams[t2], ranks[t1], ranks[t2], wrs[t1], wrs[t2],
            "BO3", stats_csv, as_of_date, map_pool, map_weight, stage="Playoffs",
            p_base_override=base_bo3[t1, t2],
        )
        pa = round(res["p_series"] * 100.0, 1)
        qf_rows.append({
            "Match": f"QF: #{t1+1} {teams[t1]} vs #{t2+1} {teams[t2]}",
            "Maps (BO3)": ", ".join(res["played_maps"]),
            "V4 Base %": f"{round(res['p_base'] * 100.0, 1)}%",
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


def pick_10_slots(sim_df: pd.DataFrame) -> dict[str, list[str]]:
    p_3_0 = sim_df.sort_values("Score 3-0", ascending=False).head(2)["Team"].tolist()
    p_0_3 = sim_df.sort_values("0-3 %", ascending=False).head(2)["Team"].tolist()
    excluded = set(p_3_0).union(set(p_0_3))
    p_3_1_2 = (
        sim_df[~sim_df["Team"].isin(excluded)]
        .sort_values("3-1/3-2 %", ascending=False)
        .head(6)["Team"]
        .tolist()
    )
    return {"3-0": p_3_0, "3-1 / 3-2": p_3_1_2, "0-3": p_0_3}