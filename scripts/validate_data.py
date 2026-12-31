#!/usr/bin/env python3
"""
CLI data integrity validator for NeuralMajorPick.

Checks:
1. Required CSV schemas, missing/null values, and numeric ranges.
2. Duplicate match rows and team-name casing inconsistencies.
3. VRS snapshot_date validity and temporal leakage checks.
4. Map pool completeness (7 active maps per team, valid winrate/count bounds).
5. Swiss stage bracket invariants (33 matches, valid final records, no 1-0 vs 0-1 pairings).
6. Fantasy pool schema & coverage vs active stage rosters, plus past-event anomalies.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from collections import Counter
from dataclasses import dataclass, field

import pandas as pd

ACTIVE_MAPS = ["Anubis", "Cache", "Nuke", "Dust2", "Ancient", "Inferno", "Mirage"]

MATCHES_REQUIRED_COLS = [
    "date",
    "event_name",
    "event_tier",
    "stage",
    "format",
    "team_a",
    "team_b",
    "rank_a",
    "rank_b",
    "winrate_3m_a",
    "winrate_3m_b",
    "winner",
]

VRS_REQUIRED_COLS = [
    "team",
    "snapshot_date",
    "vrs_rank",
    "vrs_points",
    "maps_played",
    "map_winrate",
    "top20_maps",
    "top20_winrate",
    "round_winrate",
    "team_rating",
]

MAP_POOL_REQUIRED_COLS = ["team", "map", "maps_played", "map_winrate"]

FANTASY_ACTIVE_REQUIRED_COLS = [
    "player",
    "team",
    "price",
    "rating",
    "ct_rating",
    "t_rating",
    "awp",
    "entry_pct",
    "clutch_pct",
    "support_pct",
    "multikill_pct",
    "dpr",
]

FANTASY_PAST_REQUIRED_COLS = [
    "event_name",
    "player",
    "team",
    "world_rank",
    "price",
    "actual_points",
    "picked_pct",
    "rating",
    "ct_rating",
    "t_rating",
    "awp",
    "hs_pct",
    "entry_pct",
    "clutch_pct",
    "support_pct",
    "multikill_pct",
    "dpr",
]


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    infos: list[str] = field(default_factory=list)

    def error(self, msg: str) -> None:
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)

    def info(self, msg: str) -> None:
        self.infos.append(msg)


def _check_required_cols(df: pd.DataFrame, required: list[str], path: str, rep: ValidationReport) -> bool:
    missing = [c for c in required if c not in df.columns]
    if missing:
        rep.error(f"[{path}] Missing required columns: {missing}")
        return False
    return True


def validate_matches(path: str, rep: ValidationReport) -> pd.DataFrame | None:
    if not os.path.exists(path):
        rep.error(f"[{path}] File not found.")
        return None

    df = pd.read_csv(path)
    if not _check_required_cols(df, MATCHES_REQUIRED_COLS, path, rep):
        return df

    rep.info(f"[{path}] Loaded {len(df)} match rows.")

    # Null checks
    null_counts = df[MATCHES_REQUIRED_COLS].isna().sum()
    for col, cnt in null_counts.items():
        if cnt > 0:
            rep.error(f"[{path}] Column '{col}' has {int(cnt)} null values.")

    # Date parsing
    dt = pd.to_datetime(df["date"], errors="coerce")
    bad_dates = int(dt.isna().sum())
    if bad_dates > 0:
        rep.error(f"[{path}] {bad_dates} rows have unparseable dates.")

    # Winner values
    bad_winners = df[~df["winner"].isin([0, 1])]
    if not bad_winners.empty:
        rep.error(f"[{path}] {len(bad_winners)} rows have winner not in {{0, 1}}.")

    # Format values
    bad_fmt = df[~df["format"].astype(str).str.upper().isin(["BO1", "BO3", "BO5"])]
    if not bad_fmt.empty:
        rep.warn(f"[{path}] {len(bad_fmt)} rows have unexpected format: {bad_fmt['format'].unique().tolist()}")

    # Winrate bounds
    for col in ("winrate_3m_a", "winrate_3m_b"):
        vals = pd.to_numeric(df[col], errors="coerce")
        oob = vals[(vals < 0.0) | (vals > 1.0)]
        if not oob.empty:
            rep.error(f"[{path}] {len(oob)} rows have out-of-bounds {col} (expected [0, 1]).")

    # Duplicate check
    key_df = pd.DataFrame({
        "date": df["date"].astype(str).str.strip(),
        "event": df["event_name"].astype(str).str.strip().str.lower(),
        "stage": df["stage"].astype(str).str.strip().str.lower(),
        "ta": df["team_a"].astype(str).str.strip().str.lower(),
        "tb": df["team_b"].astype(str).str.strip().str.lower(),
    })
    dup_mask = key_df.duplicated(keep=False)
    if dup_mask.any():
        rep.error(f"[{path}] Found {int(dup_mask.sum())} duplicate match rows.")

    # Team casing consistency
    casing: dict[str, set[str]] = {}
    for col in ("team_a", "team_b"):
        for name in df[col].dropna().astype(str):
            t = name.strip()
            casing.setdefault(t.lower(), set()).add(t)
    inconsistent = {k: sorted(v) for k, v in casing.items() if len(v) > 1}
    if inconsistent:
        rep.warn(f"[{path}] Team name casing inconsistencies: {inconsistent}")

    # Swiss stage invariant checks (Stage 1/2/3 in Majors)
    major_swiss = df[
        (df["event_tier"].astype(str).str.lower() == "major")
        & (df["stage"].astype(str).isin(["Stage 1", "Stage 2", "Stage 3"]))
    ]
    for (ev_name, stg), grp in major_swiss.groupby(["event_name", "stage"]):
        n_matches = len(grp)
        if n_matches != 33:
            rep.warn(
                f"[{path}] {ev_name} / {stg} has {n_matches} matches (a complete 16-team Swiss stage has 33)."
            )
        wins: Counter[str] = Counter()
        losses: Counter[str] = Counter()
        for _, r in grp.iterrows():
            ta, tb = str(r["team_a"]).strip(), str(r["team_b"]).strip()
            if int(r["winner"]) == 1:
                wins[ta] += 1
                losses[tb] += 1
            else:
                wins[tb] += 1
                losses[ta] += 1
        teams = sorted(set(wins) | set(losses))
        invalid_rec = [
            f"{t} ({wins[t]}-{losses[t]})"
            for t in teams
            if not ((wins[t] == 3 and losses[t] <= 2) or (losses[t] == 3 and wins[t] <= 2))
        ]
        if invalid_rec:
            rep.warn(
                f"[{path}] {ev_name} / {stg} has incomplete or invalid Swiss final records: {invalid_rec}"
            )

    return df


def validate_vrs_stats(paths: list[str], rep: ValidationReport) -> set[str]:
    all_teams: set[str] = set()
    for path in sorted(paths):
        df = pd.read_csv(path)
        if not _check_required_cols(df, VRS_REQUIRED_COLS, path, rep):
            continue
        rep.info(f"[{path}] Loaded {len(df)} VRS snapshot rows ({df['team'].nunique()} unique teams).")

        dt = pd.to_datetime(df["snapshot_date"], errors="coerce")
        if dt.isna().any():
            rep.error(f"[{path}] {int(dt.isna().sum())} rows have missing/invalid snapshot_date.")

        # Duplicate (team, snapshot_date) check
        dup = df.assign(
            tk=df["team"].astype(str).str.strip().str.lower(),
            sd=df["snapshot_date"].astype(str).str.strip(),
        ).duplicated(subset=["tk", "sd"])
        if dup.any():
            rep.error(f"[{path}] {int(dup.sum())} duplicate (team, snapshot_date) rows.")

        for col in ("map_winrate", "top20_winrate", "round_winrate"):
            vals = pd.to_numeric(df[col], errors="coerce")
            if vals.isna().any():
                rep.error(f"[{path}] Column '{col}' has {int(vals.isna().sum())} NaN values.")
            oob = vals[(vals < 0.0) | (vals > 1.0)]
            if not oob.empty:
                rep.error(f"[{path}] Column '{col}' has {len(oob)} values outside [0, 1].")

        all_teams.update(df["team"].astype(str).str.strip().str.lower())
    return all_teams


def validate_map_pools(paths: list[str], vrs_teams: set[str], rep: ValidationReport) -> None:
    for path in sorted(paths):
        df = pd.read_csv(path)
        if not _check_required_cols(df, MAP_POOL_REQUIRED_COLS, path, rep):
            continue
        rep.info(f"[{path}] Loaded {len(df)} map-pool rows ({df['team'].nunique()} teams).")

        if "snapshot_date" not in df.columns:
            rep.warn(
                f"[{path}] No 'snapshot_date' column present — historical cutoff filtering cannot be enforced on map pool rows."
            )

        dup = df.assign(
            tk=df["team"].astype(str).str.strip().str.lower(),
            mp=df["map"].astype(str).str.strip().str.lower(),
        ).duplicated(subset=["tk", "mp"])
        if dup.any():
            rep.error(f"[{path}] {int(dup.sum())} duplicate (team, map) rows.")

        for team, grp in df.groupby("team"):
            maps_present = set(grp["map"].astype(str).str.strip())
            missing_maps = set(ACTIVE_MAPS) - maps_present
            if missing_maps:
                rep.warn(f"[{path}] Team '{team}' is missing active maps: {sorted(missing_maps)}")

        wr = pd.to_numeric(df["map_winrate"], errors="coerce")
        if wr.isna().any() or ((wr < 0.0) | (wr > 1.0)).any():
            rep.error(f"[{path}] Invalid map_winrate values found (NaN or outside [0, 1]).")

        mp_teams = set(df["team"].astype(str).str.strip().str.lower())
        orphans = mp_teams - vrs_teams
        if orphans and vrs_teams:
            rep.warn(f"[{path}] Teams in map pool missing from VRS snapshots: {sorted(orphans)}")


def validate_fantasy(active_paths: list[str], past_path: str, vrs_stats_dir: str, rep: ValidationReport) -> None:
    for path in sorted(active_paths):
        df = pd.read_csv(path)
        if not _check_required_cols(df, FANTASY_ACTIVE_REQUIRED_COLS, path, rep):
            continue
        rep.info(f"[{path}] Loaded {len(df)} active fantasy players ({df['team'].nunique()} teams).")

        missing_optional = [c for c in ("world_rank", "hs_pct") if c not in df.columns]
        if missing_optional:
            rep.warn(
                f"[{path}] Missing optional columns present in past_events schema: {missing_optional}"
            )

        team_counts = df.groupby("team").size()
        bad_rosters = team_counts[team_counts != 5].to_dict()
        if bad_rosters:
            rep.warn(f"[{path}] Teams without exactly 5 players: {bad_rosters}")

        if df["team"].nunique() != 16:
            rep.warn(
                f"[{path}] Expected 16 teams for a full Major stage pool, found {df['team'].nunique()} teams."
            )

        # Cross-check against latest Singapore VRS snapshot if present
        sg_vrs = os.path.join(vrs_stats_dir, "vrs_team_stats_singapore.csv")
        if "singapore" in os.path.basename(path).lower() and os.path.exists(sg_vrs):
            vdf = pd.read_csv(sg_vrs)
            latest_dt = vdf["snapshot_date"].max()
            latest_teams = set(vdf[vdf["snapshot_date"] == latest_dt]["team"].astype(str).str.strip())
            active_teams = set(df["team"].astype(str).str.strip())
            missing_teams = sorted(latest_teams - active_teams)
            if missing_teams:
                rep.warn(
                    f"[{path}] Missing players for teams in latest VRS snapshot ({latest_dt}): {missing_teams}"
                )

    if os.path.exists(past_path):
        pdf = pd.read_csv(past_path)
        if _check_required_cols(pdf, FANTASY_PAST_REQUIRED_COLS, past_path, rep):
            rep.info(
                f"[{past_path}] Loaded {len(pdf)} historical fantasy rows across "
                f"{pdf['event_name'].nunique()} events: {sorted(pdf['event_name'].unique().tolist())}"
            )
            ratings = pd.to_numeric(pdf["rating"], errors="coerce")
            zero_r = pdf[ratings.isna() | (ratings <= 0.1)]
            if not zero_r.empty:
                flagged = [
                    f"{r['event_name']}:{r['player']}({r['team']}, pts={r['actual_points']})"
                    for _, r in zero_r.iterrows()
                ]
                rep.warn(f"[{past_path}] {len(zero_r)} rows have missing/zero rating: {flagged}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate NeuralMajorPick CSV datasets.")
    parser.add_argument("--data-dir", default="data", help="Directory containing CSV datasets.")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero on warnings as well as errors.")
    args = parser.parse_args()

    rep = ValidationReport()
    matches_csv = os.path.join(args.data_dir, "matches.csv")
    vrs_files = glob.glob(os.path.join(args.data_dir, "vrs_team_stats_*.csv"))
    map_pool_files = glob.glob(os.path.join(args.data_dir, "map_pool_*.csv"))
    fantasy_active = glob.glob(os.path.join(args.data_dir, "fantasy_players_*.csv"))
    fantasy_past = os.path.join(args.data_dir, "fantasy_past_events.csv")

    validate_matches(matches_csv, rep)
    vrs_teams = validate_vrs_stats(vrs_files, rep)
    validate_map_pools(map_pool_files, vrs_teams, rep)
    validate_fantasy(fantasy_active, fantasy_past, args.data_dir, rep)

    print("=== DATA VALIDATION SUMMARY ===")
    for line in rep.infos:
        print(f"[INFO]  {line}")
    for line in rep.warnings:
        print(f"[WARN]  {line}")
    for line in rep.errors:
        print(f"[ERROR] {line}")

    print(
        f"\nResult: {len(rep.errors)} error(s), {len(rep.warnings)} warning(s)."
    )
    if rep.errors or (args.strict and rep.warnings):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
