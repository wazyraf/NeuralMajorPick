from __future__ import annotations

import glob
import os
from typing import Iterable

import numpy as np
import pandas as pd

FEATURE_COLS_V4 = [
    "diff_vrs_points_norm",
    "diff_shrunk_map_wr",
    "diff_shrunk_top20_wr",
    "diff_round_winrate",
    "diff_team_rating",
    "diff_vrs_x_bo1",
    "diff_shrunk_wr_x_bo1",
]

SPARSE_VRS_FEATURE_COLS = [
    "diff_shrunk_top20_wr",
    "diff_round_winrate",
    "diff_team_rating",
]


def _shrink_rate(rate: float, n_maps: float, prior: float = 0.50, k: float = 15.0) -> float:
    """Empirical Bayes shrinkage spre un prior neutru în funcție de volumul de hărți."""
    if np.isnan(rate):
        return prior
    n = max(0.0, float(n_maps))
    return float((n * rate + k * prior) / (n + k))


def _resolve_stats_paths(stats_csv: str | Iterable[str] | None) -> list[str]:
    if not stats_csv:
        return []
    if isinstance(stats_csv, str):
        if os.path.isdir(stats_csv):
            return sorted(glob.glob(os.path.join(stats_csv, "vrs_team_stats_*.csv")))
        parts = [p.strip() for p in stats_csv.split(",") if p.strip()]
        return [p for p in parts if os.path.exists(p)]
    return [str(p) for p in stats_csv if p and os.path.exists(str(p))]


def load_vrs_stats_map(
    stats_csv: str | Iterable[str] | None,
    before_date: pd.Timestamp,
    max_age_days: int | None = 90,
) -> dict[str, dict]:
    """
    Încarcă cel mai recent snapshot VRS strict anterior datei `before_date` (`snapshot_date < before_date`).
    Acceptă un singur CSV, o listă de CSV-uri sau un director (îmbină toate `vrs_team_stats_*.csv`).
    Aplică o limită de vechime (`max_age_days`) pentru a preveni folosirea unor snapshot-uri expirate.
    """
    paths = _resolve_stats_paths(stats_csv)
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
            min_dt = before_date - pd.Timedelta(days=int(max_age_days))
            mask = mask & (df["snap_dt"] >= min_dt)
        df = df[mask].copy()
        df = df.sort_values("snap_dt", ascending=True)

    out: dict[str, dict] = {}
    for _, row in df.iterrows():
        key = row["team_key"]
        if not key:
            continue

        vrs_pts = pd.to_numeric(row.get("vrs_points", np.nan), errors="coerce")
        vrs_rnk = pd.to_numeric(row.get("vrs_rank", np.nan), errors="coerce")
        maps_p = pd.to_numeric(row.get("maps_played", 0.0), errors="coerce")
        map_wr = pd.to_numeric(row.get("map_winrate", np.nan), errors="coerce")
        t20_maps = pd.to_numeric(row.get("top20_maps", 0.0), errors="coerce")
        t20_wr = pd.to_numeric(row.get("top20_winrate", np.nan), errors="coerce")
        r_wr = pd.to_numeric(row.get("round_winrate", np.nan), errors="coerce")
        t_rat = pd.to_numeric(row.get("team_rating", np.nan), errors="coerce")

        out[key] = {
            "vrs_points": float(vrs_pts) if pd.notna(vrs_pts) else np.nan,
            "vrs_rank": float(vrs_rnk) if pd.notna(vrs_rnk) else np.nan,
            "maps_played": float(maps_p) if pd.notna(maps_p) else 0.0,
            "map_winrate": float(map_wr) if pd.notna(map_wr) else np.nan,
            "top20_maps": float(t20_maps) if pd.notna(t20_maps) else 0.0,
            "top20_winrate": float(t20_wr) if pd.notna(t20_wr) else np.nan,
            "round_winrate": float(r_wr) if pd.notna(r_wr) else np.nan,
            "team_rating": float(t_rat) if pd.notna(t_rat) else np.nan,
        }
    return out


def build_features_v4(
    df: pd.DataFrame,
    stats_csv: str | Iterable[str] | None = "data/vrs_team_stats_cologne.csv",
    fixed_as_of: str | None = None,
    max_age_days: int | None = 90,
) -> pd.DataFrame:
    rows = []
    has_date = "date" in df.columns
    dates = pd.to_datetime(df["date"], errors="coerce") if has_date else pd.Series([pd.NaT] * len(df))
    cache: dict[str, dict[str, dict]] = {}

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

        if c_key not in cache:
            cache[c_key] = load_vrs_stats_map(stats_csv, cutoff_ts, max_age_days=max_age_days)
        s_map = cache[c_key]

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
        diff_wr3 = float(wr3_a - wr3_b)

        s_map_a = _shrink_rate(sa.get("map_winrate", wr3_a), sa.get("maps_played", 20.0), prior=0.50, k=15.0)
        s_map_b = _shrink_rate(sb.get("map_winrate", wr3_b), sb.get("maps_played", 20.0), prior=0.50, k=15.0)

        s_t20_a = _shrink_rate(sa.get("top20_winrate", s_map_a), sa.get("top20_maps", 0.0), prior=0.45, k=10.0)
        s_t20_b = _shrink_rate(sb.get("top20_winrate", s_map_b), sb.get("top20_maps", 0.0), prior=0.45, k=10.0)

        rwr_a = float(sa.get("round_winrate")) if pd.notna(sa.get("round_winrate")) else 0.50
        rwr_b = float(sb.get("round_winrate")) if pd.notna(sb.get("round_winrate")) else 0.50

        rat_a = float(sa.get("team_rating")) if pd.notna(sa.get("team_rating")) else 1.00
        rat_b = float(sb.get("team_rating")) if pd.notna(sb.get("team_rating")) else 1.00

        fmt = str(r.get("format", "BO3")).strip().upper()
        is_bo1 = 1.0 if fmt == "BO1" else 0.0

        diff_shrunk_wr = float(s_map_a - s_map_b)
        rows.append({
            "diff_vrs_points_norm": diff_vrs_pts,
            "diff_shrunk_map_wr": diff_shrunk_wr,
            "diff_shrunk_top20_wr": float(s_t20_a - s_t20_b),
            "diff_round_winrate": float(rwr_a - rwr_b),
            "diff_team_rating": float(rat_a - rat_b),
            "diff_vrs_x_bo1": float(diff_vrs_pts * is_bo1),
            "diff_shrunk_wr_x_bo1": float(diff_shrunk_wr * is_bo1),
        })

    return pd.DataFrame(rows, index=df.index)[FEATURE_COLS_V4]


def swap_features_v4(X: pd.DataFrame) -> pd.DataFrame:
    sw = X.copy()
    for c in FEATURE_COLS_V4:
        sw[c] = -sw[c]
    return sw[FEATURE_COLS_V4]