"""
Safe, local-only CSV ingestion, normalization, deduplication, and tournament registry management.
No external network calls, no API keys, no destructive overwrites of historical snapshots.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

import numpy as np
import pandas as pd

from src.features_v5 import TEAM_SNAPSHOT_SCHEMA
from src.tournament_registry import DEFAULT_REGISTRY_PATH, load_tournament_registry

RATE_01_COLS = {
    "map_winrate",
    "top20_winrate",
    "round_winrate",
    "ct_round_wr",
    "t_round_wr",
    "pistol_wr",
    "r2_conv",
    "eco_wr",
    "recent_15_wr",
    "winrate_3m_a",
    "winrate_3m_b",
}


def normalize_rate_series(s: pd.Series) -> pd.Series:
    """Converts strings like '58.4%' or floats like 58.4 into decimals in [0, 1]."""
    cleaned = s.astype(str).str.strip().str.replace("%", "", regex=False)
    nums = pd.to_numeric(cleaned, errors="coerce")
    # If values look like percentages > 1.0 (e.g. 58.4), divide by 100
    return np.where(nums > 1.0, nums / 100.0, nums)


def _clean_col_names(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [re.sub(r"\s+", "_", str(c).strip().lower()) for c in out.columns]
    return out


def upsert_team_snapshots(
    df_new: pd.DataFrame,
    target_csv: str = "data/team_snapshots.csv",
    default_snapshot_date: str | None = None,
) -> tuple[int, int]:
    """
    Normalizes and upserts team snapshot rows into `data/team_snapshots.csv`,
    deduplicating on (team.lower(), snapshot_date) while preserving all prior dates.
    Returns (added_or_updated_rows, total_rows).
    """
    ndf = _clean_col_names(df_new)
    if "team" not in ndf.columns:
        raise ValueError("CSV-ul trebuie să conțină coloana 'team'.")
    if "snapshot_date" not in ndf.columns:
        if default_snapshot_date:
            ndf["snapshot_date"] = default_snapshot_date
        else:
            raise ValueError("CSV-ul trebuie să conțină coloana 'snapshot_date' (YYYY-MM-DD).")

    for col in RATE_01_COLS:
        if col in ndf.columns:
            ndf[col] = np.round(normalize_rate_series(ndf[col]), 4)

    for col in TEAM_SNAPSHOT_SCHEMA:
        if col not in ndf.columns:
            ndf[col] = np.nan

    ndf = ndf[TEAM_SNAPSHOT_SCHEMA].copy()
    ndf["team"] = ndf["team"].astype(str).str.strip()
    ndf["snapshot_date"] = pd.to_datetime(ndf["snapshot_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    ndf = ndf.dropna(subset=["team", "snapshot_date"])

    if os.path.exists(target_csv):
        existing = pd.read_csv(target_csv)
        for col in TEAM_SNAPSHOT_SCHEMA:
            if col not in existing.columns:
                existing[col] = np.nan
        combined = pd.concat([existing[TEAM_SNAPSHOT_SCHEMA], ndf], ignore_index=True)
    else:
        os.makedirs(os.path.dirname(target_csv) or ".", exist_ok=True)
        combined = ndf

    combined["_k_team"] = combined["team"].astype(str).str.strip().str.lower()
    combined["_k_date"] = combined["snapshot_date"].astype(str).str.strip()
    combined = combined.drop_duplicates(subset=["_k_team", "_k_date"], keep="last")
    combined = combined.drop(columns=["_k_team", "_k_date"]).sort_values(["snapshot_date", "team"]).reset_index(drop=True)
    combined.to_csv(target_csv, index=False)
    return len(ndf), len(combined)


def upsert_map_pools(
    df_new: pd.DataFrame,
    target_csv: str = "data/map_pools.csv",
    default_snapshot_date: str | None = None,
) -> tuple[int, int]:
    """Upserts dated map pool rows deduplicated by (team, snapshot_date, map)."""
    ndf = _clean_col_names(df_new)
    required = {"team", "map", "maps_played", "map_winrate"}
    missing = required - set(ndf.columns)
    if missing:
        raise ValueError(f"Lipsesc coloane obligatorii din Map Pool CSV: {sorted(missing)}")

    if "snapshot_date" not in ndf.columns:
        if default_snapshot_date:
            ndf["snapshot_date"] = default_snapshot_date
        else:
            raise ValueError("Lipsește coloana 'snapshot_date' pentru Map Pool.")

    ndf["team"] = ndf["team"].astype(str).str.strip()
    ndf["map"] = ndf["map"].astype(str).str.strip()
    ndf["maps_played"] = pd.to_numeric(ndf["maps_played"], errors="coerce").fillna(0).astype(int)
    ndf["map_winrate"] = np.round(normalize_rate_series(ndf["map_winrate"]), 4)
    ndf["snapshot_date"] = pd.to_datetime(ndf["snapshot_date"], errors="coerce").dt.strftime("%Y-%m-%d")

    cols = ["team", "snapshot_date", "map", "maps_played", "map_winrate"]
    ndf = ndf[cols].dropna(subset=["team", "map", "snapshot_date"])

    if os.path.exists(target_csv):
        existing = pd.read_csv(target_csv)
        if "snapshot_date" not in existing.columns:
            existing["snapshot_date"] = "2026-11-22"
        combined = pd.concat([existing[cols], ndf], ignore_index=True)
    else:
        os.makedirs(os.path.dirname(target_csv) or ".", exist_ok=True)
        combined = ndf

    combined["_kt"] = combined["team"].str.lower()
    combined["_km"] = combined["map"].str.lower()
    combined = combined.drop_duplicates(subset=["_kt", "snapshot_date", "_km"], keep="last")
    combined = combined.drop(columns=["_kt", "_km"]).sort_values(["snapshot_date", "team", "map"]).reset_index(drop=True)
    combined.to_csv(target_csv, index=False)
    return len(ndf), len(combined)


def append_matches_dedup(
    df_new: pd.DataFrame,
    target_csv: str = "data/matches.csv",
) -> tuple[int, int]:
    """Appends completed match rows to `data/matches.csv` without creating duplicates."""
    ndf = _clean_col_names(df_new)
    required = [
        "date", "event_name", "event_tier", "stage", "format",
        "team_a", "team_b", "rank_a", "rank_b", "winrate_3m_a", "winrate_3m_b", "winner",
    ]
    missing = [c for c in required if c not in ndf.columns]
    if missing:
        raise ValueError(f"Lipsesc coloane obligatorii din Matches CSV: {missing}")

    ndf["winrate_3m_a"] = np.round(normalize_rate_series(ndf["winrate_3m_a"]), 4)
    ndf["winrate_3m_b"] = np.round(normalize_rate_series(ndf["winrate_3m_b"]), 4)
    ndf["date"] = pd.to_datetime(ndf["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    ndf["winner"] = pd.to_numeric(ndf["winner"], errors="coerce").astype(int)

    existing = pd.read_csv(target_csv) if os.path.exists(target_csv) else pd.DataFrame(columns=required)
    extra_cols = [c for c in ("score_a", "score_b") if c in ndf.columns or c in existing.columns]
    all_cols = required + extra_cols
    for c in all_cols:
        if c not in existing.columns:
            existing[c] = np.nan
        if c not in ndf.columns:
            ndf[c] = np.nan

    before_n = len(existing)
    combined = pd.concat([existing[all_cols], ndf[all_cols]], ignore_index=True)
    combined["_k"] = (
        combined["date"].astype(str).str.strip()
        + "|" + combined["event_name"].astype(str).str.strip().str.lower()
        + "|" + combined["stage"].astype(str).str.strip().str.lower()
        + "|" + combined["team_a"].astype(str).str.strip().str.lower()
        + "|" + combined["team_b"].astype(str).str.strip().str.lower()
    )
    combined = combined.drop_duplicates(subset=["_k"], keep="last").drop(columns=["_k"]).reset_index(drop=True)
    combined.to_csv(target_csv, index=False)
    return max(0, len(combined) - before_n), len(combined)


def archive_fantasy_actuals(
    df_new: pd.DataFrame,
    target_csv: str = "data/fantasy_past_events.csv",
) -> tuple[int, int]:
    """Appends completed Fantasy `actual_points` rows deduplicated by (event_name, player, team)."""
    ndf = _clean_col_names(df_new)
    required = [
        "event_name", "player", "team", "price", "actual_points", "rating",
    ]
    missing = [c for c in required if c not in ndf.columns]
    if missing:
        raise ValueError(f"Lipsesc coloane din Fantasy Actuals CSV: {missing}")

    existing = pd.read_csv(target_csv) if os.path.exists(target_csv) else pd.DataFrame()
    target_cols = list(existing.columns) if not existing.empty else list(ndf.columns)
    for c in target_cols:
        if c not in ndf.columns:
            ndf[c] = np.nan

    combined = pd.concat([existing, ndf[target_cols]], ignore_index=True)
    combined["_k"] = (
        combined["event_name"].astype(str).str.strip().str.lower()
        + "|" + combined["player"].astype(str).str.strip().str.lower()
        + "|" + combined["team"].astype(str).str.strip().str.lower()
    )
    combined = combined.drop_duplicates(subset=["_k"], keep="last").drop(columns=["_k"]).reset_index(drop=True)
    combined.to_csv(target_csv, index=False)
    return len(ndf), len(combined)


def add_tournament_to_registry(
    event_id: str,
    event_name: str,
    event_tier: str,
    stage_name: str,
    stage_type: str,
    as_of_date: str,
    seeds: list[str],
    registry_path: str = DEFAULT_REGISTRY_PATH,
) -> dict[str, Any]:
    """Adds or updates a tournament/stage inside `config/tournaments.json`."""
    reg = load_tournament_registry(registry_path)
    events = reg.get("events", [])
    existing_ev = next((e for e in events if e.get("id") == event_id), None)
    stage_obj = {
        "type": stage_type,
        "default_as_of_date": as_of_date,
        "default_match_date": as_of_date,
        "seeds": seeds,
        "qf_pairings" if stage_type == "playoffs" else "r1_pairings": [],
    }
    if stage_type == "playoffs":
        stage_obj["grand_final_format"] = "BO5"

    if existing_ev is not None:
        existing_ev["name"] = event_name
        existing_ev["event_tier"] = event_tier
        existing_ev.setdefault("stages", {})[stage_name] = stage_obj
    else:
        events.append({
            "id": event_id,
            "name": event_name,
            "event_tier": event_tier,
            "matches_csv": "data/matches.csv",
            "stats_csv": "data/team_snapshots.csv",
            "map_pool_csv": "data/map_pools.csv",
            "fantasy_players_csv": f"data/fantasy_players_{event_id}.csv",
            "fantasy_past_csv": "data/fantasy_past_events.csv",
            "stages": {stage_name: stage_obj},
        })
    reg["events"] = events
    with open(registry_path, "w", encoding="utf-8") as f:
        json.dump(reg, f, indent=2, ensure_ascii=False)
    return reg


def build_hltv_prompts(event_name: str, snapshot_date: str, teams: list[str]) -> dict[str, str]:
    """Generates ready-to-paste HLTV Brain AI table prompts (no CSV/export wording)."""
    teams_block = "\n".join(teams) if teams else "<PASTE TEAM LIST>"
    return {
        "1. Team Snapshots (HLTV Brain AI)": (
            f"For the last 3 months up to {snapshot_date}, show me a table with the VRS and team performance statistics "
            f"for these teams competing at {event_name}:\n{teams_block}\n\n"
            "Include these columns: Team, VRS Rank, VRS Points, Maps Played, Map Winrate (%), Maps vs Top 20, "
            "Winrate vs Top 20 (%), Round Winrate (%), CT Round Winrate (%), T Round Winrate (%), Pistol Round Winrate (%), "
            "Round 2 Conversion (%), Eco Round Winrate (%), Team Rating, and Winrate in Last 15 Maps (%).\n"
            "If a team has 0 maps vs Top 20, write 0 and 0.0%."
        ),
        "2. Map Pool 7 Hărți (HLTV Brain AI)": (
            f"For the last 3 months (up to {snapshot_date}), show me a table with the map statistics on all 7 active maps "
            f"(Anubis, Cache, Nuke, Dust2, Ancient, Inferno, Mirage) for these teams:\n{teams_block}\n\n"
            "Include these columns: Team, Map, Maps Played, and Map Winrate (%).\n"
            "Include all 7 maps for each team. If a team played 0 maps on a map, write 0 and 0.0%."
        ),
        "3. Rezultate După Turneu (HLTV Brain AI)": (
            f"Show me a table with all completed matches played at {event_name} (all stages and playoffs).\n"
            "Include these columns: Date, Stage, Format (BO1/BO3/BO5), Team A, Team B, Team A World Rank at the time, "
            "Team B World Rank at the time, Team A 3-month map winrate before the event, Team B 3-month map winrate before the event, "
            "and Final Score / Winner in chronological order."
        ),
        "4. Conversie Tabel/Screenshot → CSV (pentru Gemini)": (
            "Convert the table/screenshot above into a clean raw CSV block with decimals in 0..1 for all winrates "
            "(e.g. 58.4% -> 0.5840), exact column headers matching our schema, and snapshot_date="
            f"{snapshot_date}. Never invent missing values (leave blank or 0 where appropriate)."
        ),
    }
