"""
V5 Feature Engine:
- Unifies legacy `vrs_team_stats_*.csv` and rich `team_snapshots.csv` with strict
  temporal cutoff (`snapshot_date < match_date`) and 90-day staleness cap.
- Separates Core features (always populated, zero NaN) for Model A (Logistic)
  from Rich features (native NaN allowed) for Model B (HistGradientBoosting).
- Computes Map Pool Depth when dated `map_pools.csv` snapshots exist.
"""

from __future__ import annotations

import glob
import os
from typing import Iterable

import numpy as np
import pandas as pd

CORE_FEATURE_COLS_V5 = [
    "diff_vrs_points_norm",
    "diff_shrunk_map_wr",
    "diff_vrs_x_bo1",
    "diff_shrunk_wr_x_bo1",
    "diff_vrs_x_bo5",
]

RICH_FEATURE_COLS_V5 = [
    "diff_shrunk_top20_wr",
    "diff_round_winrate",
    "diff_team_rating",
    "diff_ct_round_wr",
    "diff_t_round_wr",
    "diff_pistol_wr",
    "diff_r2_conv",
    "diff_eco_wr",
    "diff_recent_15_wr",
    "diff_form_momentum",
    "diff_map_pool_depth",
]

ALL_FEATURE_COLS_V5 = CORE_FEATURE_COLS_V5 + RICH_FEATURE_COLS_V5

TEAM_SNAPSHOT_SCHEMA = [
    "team",
    "snapshot_date",
    "vrs_rank",
    "vrs_points",
    "maps_played",
    "map_winrate",
    "top20_maps",
    "top20_winrate",
    "round_winrate",
    "ct_round_wr",
    "t_round_wr",
    "pistol_wr",
    "r2_conv",
    "eco_wr",
    "team_rating",
    "recent_15_wr",
]


def _shrink_rate(rate: float, n_maps: float, prior: float = 0.50, k: float = 15.0) -> float:
    if np.isnan(rate):
        return prior
    n = max(0.0, float(n_maps))
    return float((n * rate + k * prior) / (n + k))


def _resolve_snapshot_paths(stats_sources: str | Iterable[str] | None) -> list[str]:
    paths: list[str] = []
    if not stats_sources:
        return paths
    if isinstance(stats_sources, str):
        if os.path.isdir(stats_sources):
            paths.extend(sorted(glob.glob(os.path.join(stats_sources, "vrs_team_stats_*.csv"))))
            unified = os.path.join(stats_sources, "team_snapshots.csv")
            if os.path.exists(unified):
                paths.append(unified)
        else:
            for p in stats_sources.split(","):
                p_clean = p.strip()
                if p_clean and os.path.exists(p_clean):
                    paths.append(p_clean)
            # Also auto-include unified team_snapshots.csv from same folder if present
            base_dir = os.path.dirname(stats_sources.split(",")[0].strip()) or "data"
            unified = os.path.join(base_dir, "team_snapshots.csv")
            if os.path.exists(unified) and os.path.abspath(unified) not in {os.path.abspath(x) for x in paths}:
                paths.append(unified)
    else:
        for p in stats_sources:
            p_str = str(p).strip()
            if p_str and os.path.exists(p_str):
                paths.append(p_str)
    return paths


def _to_float_or_nan(val) -> float:
    v = pd.to_numeric(val, errors="coerce")
    return float(v) if pd.notna(v) else np.nan


def load_unified_snapshots(
    stats_sources: str | Iterable[str] | None,
    before_date: pd.Timestamp,
    max_age_days: int | None = 90,
) -> dict[str, dict[str, float]]:
    """
    Loads the latest snapshot per team strictly before `before_date` (`snapshot_date < before_date`).
    Merges legacy `vrs_team_stats_*.csv` and rich `team_snapshots.csv`.
    """
    paths = _resolve_snapshot_paths(stats_sources)
    if not paths:
        return {}

    frames = []
    for p in paths:
        try:
            d = pd.read_csv(p)
            if not d.empty and "team" in d.columns:
                frames.append(d)
        except Exception:
            continue
    if not frames:
        return {}

    df = pd.concat(frames, ignore_index=True)
    df["team_key"] = df["team"].astype(str).str.strip().str.lower()
    if "snapshot_date" in df.columns:
        df["snap_dt"] = pd.to_datetime(df["snapshot_date"], errors="coerce")
        mask = df["snap_dt"].notna() & (df["snap_dt"] < before_date)
        if max_age_days is not None and before_date != pd.Timestamp.max:
            mask = mask & (df["snap_dt"] >= before_date - pd.Timedelta(days=int(max_age_days)))
        df = df[mask].sort_values("snap_dt", ascending=True)

    out: dict[str, dict[str, float]] = {}
    num_fields = [
        "vrs_points", "vrs_rank", "maps_played", "map_winrate",
        "top20_maps", "top20_winrate", "round_winrate", "team_rating",
        "ct_round_wr", "t_round_wr", "pistol_wr", "r2_conv", "eco_wr", "recent_15_wr",
    ]
    for _, row in df.iterrows():
        key = row["team_key"]
        if not key:
            continue
        rec = out.get(key, {})
        for f in num_fields:
            if f in row.index:
                val = _to_float_or_nan(row.get(f, np.nan))
                if not np.isnan(val):
                    rec[f] = val
                elif f not in rec:
                    rec[f] = np.nan
            elif f not in rec:
                rec[f] = np.nan
        out[key] = rec
    return out


def load_dated_map_pool_depth(
    map_pool_csv: str | None,
    before_date: pd.Timestamp,
    max_age_days: int = 90,
) -> dict[str, float]:
    """
    Computes Map Pool Depth (count of active maps with shrunk winrate >= 0.55)
    strictly from dated map pool snapshots (`snapshot_date < before_date`).
    Returns empty dict if `map_pool_csv` has no `snapshot_date` column (preventing leakage).
    """
    if not map_pool_csv or not os.path.exists(map_pool_csv):
        return {}
    try:
        mdf = pd.read_csv(map_pool_csv)
    except Exception:
        return {}
    if mdf.empty or "snapshot_date" not in mdf.columns:
        return {}

    mdf["snap_dt"] = pd.to_datetime(mdf["snapshot_date"], errors="coerce")
    mask = mdf["snap_dt"].notna() & (mdf["snap_dt"] < before_date)
    if before_date != pd.Timestamp.max:
        mask = mask & (mdf["snap_dt"] >= before_date - pd.Timedelta(days=int(max_age_days)))
    mdf = mdf[mask].sort_values("snap_dt", ascending=True)
    if mdf.empty:
        return {}

    # Keep latest (team, map) row before cutoff
    mdf["tk"] = mdf["team"].astype(str).str.strip().str.lower()
    mdf["mp"] = mdf["map"].astype(str).str.strip().str.lower()
    latest = mdf.drop_duplicates(subset=["tk", "mp"], keep="last")

    depth: dict[str, float] = {}
    for tk, grp in latest.groupby("tk"):
        strong_maps = 0.0
        for _, r in grp.iterrows():
            cnt = _to_float_or_nan(r.get("maps_played", 0.0))
            wr = _to_float_or_nan(r.get("map_winrate", np.nan))
            if not np.isnan(cnt) and cnt >= 3 and not np.isnan(wr):
                shrunk = _shrink_rate(wr, cnt, prior=0.50, k=6.0)
                if shrunk >= 0.55:
                    strong_maps += 1.0
        depth[str(tk)] = strong_maps
    return depth


def _diff_or_nan(va: float, vb: float) -> float:
    if np.isnan(va) or np.isnan(vb):
        return np.nan
    return float(va - vb)


def build_features_v5(
    df: pd.DataFrame,
    stats_sources: str | Iterable[str] | None = "data",
    map_pool_csv: str | None = "data/map_pools.csv",
    fixed_as_of: str | None = None,
    max_age_days: int | None = 90,
) -> pd.DataFrame:
    """Builds Core + Rich V5 features. Core features have zero NaNs; Rich features preserve NaN when unavailable."""
    rows = []
    has_date = "date" in df.columns
    dates = pd.to_datetime(df["date"], errors="coerce") if has_date else pd.Series([pd.NaT] * len(df))
    snap_cache: dict[str, dict[str, dict[str, float]]] = {}
    depth_cache: dict[str, dict[str, float]] = {}

    for pos, (_, r) in enumerate(df.iterrows()):
        if fixed_as_of:
            cutoff_ts = pd.to_datetime(fixed_as_of)
            c_key = str(cutoff_ts.date())
        elif pd.notna(dates.iloc[pos]):
            cutoff_ts = dates.iloc[pos]
            c_key = str(cutoff_ts.date())
        else:
            cutoff_ts = pd.Timestamp.max
            c_key = "MAX"

        if c_key not in snap_cache:
            snap_cache[c_key] = load_unified_snapshots(stats_sources, cutoff_ts, max_age_days=max_age_days)
            depth_cache[c_key] = load_dated_map_pool_depth(map_pool_csv, cutoff_ts)

        s_map = snap_cache[c_key]
        d_map = depth_cache[c_key]

        ta = str(r.get("team_a", "")).strip().lower()
        tb = str(r.get("team_b", "")).strip().lower()
        sa = s_map.get(ta, {})
        sb = s_map.get(tb, {})

        ra = max(1.0, float(sa.get("vrs_rank") if pd.notna(sa.get("vrs_rank")) else r.get("rank_a", 50)))
        rb = max(1.0, float(sb.get("vrs_rank") if pd.notna(sb.get("vrs_rank")) else r.get("rank_b", 50)))

        pts_a = sa.get("vrs_points", np.nan)
        pts_b = sb.get("vrs_points", np.nan)
        if pd.notna(pts_a) and pd.notna(pts_b):
            diff_vrs_pts = float((float(pts_a) - float(pts_b)) / 400.0)
        else:
            diff_vrs_pts = float((np.log1p(rb) - np.log1p(ra)) * 0.55)

        wr3_a = float(r.get("winrate_3m_a", 0.5))
        wr3_b = float(r.get("winrate_3m_b", 0.5))

        ma_wr = sa.get("map_winrate", np.nan)
        mb_wr = sb.get("map_winrate", np.nan)
        ma_n = sa.get("maps_played", np.nan)
        mb_n = sb.get("maps_played", np.nan)
        s_map_a = _shrink_rate(ma_wr if pd.notna(ma_wr) else wr3_a, ma_n if pd.notna(ma_n) else 20.0, prior=0.50, k=15.0)
        s_map_b = _shrink_rate(mb_wr if pd.notna(mb_wr) else wr3_b, mb_n if pd.notna(mb_n) else 20.0, prior=0.50, k=15.0)
        diff_shrunk_wr = float(s_map_a - s_map_b)

        # Rich features (NaN when either team lacks snapshot data)
        t20_a = sa.get("top20_winrate", np.nan)
        t20_b = sb.get("top20_winrate", np.nan)
        t20_na = sa.get("top20_maps", np.nan)
        t20_nb = sb.get("top20_maps", np.nan)
        if pd.notna(t20_a) and pd.notna(t20_b):
            st20_a = _shrink_rate(t20_a, t20_na if pd.notna(t20_na) else 0.0, prior=0.45, k=10.0)
            st20_b = _shrink_rate(t20_b, t20_nb if pd.notna(t20_nb) else 0.0, prior=0.45, k=10.0)
            diff_t20 = float(st20_a - st20_b)
        else:
            diff_t20 = np.nan

        rec_a = sa.get("recent_15_wr", np.nan)
        rec_b = sb.get("recent_15_wr", np.nan)
        mom_a = (rec_a - s_map_a) if pd.notna(rec_a) else np.nan
        mom_b = (rec_b - s_map_b) if pd.notna(rec_b) else np.nan

        da = d_map.get(ta, np.nan)
        db = d_map.get(tb, np.nan)

        fmt = str(r.get("format", "BO3")).strip().upper()
        is_bo1 = 1.0 if fmt == "BO1" else 0.0
        is_bo5 = 1.0 if fmt == "BO5" else 0.0

        rows.append({
            "diff_vrs_points_norm": diff_vrs_pts,
            "diff_shrunk_map_wr": diff_shrunk_wr,
            "diff_vrs_x_bo1": float(diff_vrs_pts * is_bo1),
            "diff_shrunk_wr_x_bo1": float(diff_shrunk_wr * is_bo1),
            "diff_vrs_x_bo5": float(diff_vrs_pts * is_bo5),
            "diff_shrunk_top20_wr": diff_t20,
            "diff_round_winrate": _diff_or_nan(sa.get("round_winrate", np.nan), sb.get("round_winrate", np.nan)),
            "diff_team_rating": _diff_or_nan(sa.get("team_rating", np.nan), sb.get("team_rating", np.nan)),
            "diff_ct_round_wr": _diff_or_nan(sa.get("ct_round_wr", np.nan), sb.get("ct_round_wr", np.nan)),
            "diff_t_round_wr": _diff_or_nan(sa.get("t_round_wr", np.nan), sb.get("t_round_wr", np.nan)),
            "diff_pistol_wr": _diff_or_nan(sa.get("pistol_wr", np.nan), sb.get("pistol_wr", np.nan)),
            "diff_r2_conv": _diff_or_nan(sa.get("r2_conv", np.nan), sb.get("r2_conv", np.nan)),
            "diff_eco_wr": _diff_or_nan(sa.get("eco_wr", np.nan), sb.get("eco_wr", np.nan)),
            "diff_recent_15_wr": _diff_or_nan(rec_a, rec_b),
            "diff_form_momentum": _diff_or_nan(mom_a, mom_b),
            "diff_map_pool_depth": _diff_or_nan(da, db),
        })

    return pd.DataFrame(rows, index=df.index)[ALL_FEATURE_COLS_V5]


def swap_features_v5(X: pd.DataFrame) -> pd.DataFrame:
    return (-X[ALL_FEATURE_COLS_V5].copy())
