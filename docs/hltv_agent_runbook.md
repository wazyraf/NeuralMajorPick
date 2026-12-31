# HLTV Brain AI Prompt Pack & Data Ingestion Runbook

> **Important HLTV Brain AI Rule:** HLTV Brain AI refuses prompts asking for "CSV", "JSON", "spreadsheets", or "export". Always ask for a **table** in natural language, then paste the table back here so Antigravity can convert, validate, and append it to `data/*.csv`.

---

## 1. Completed Event Match Results (`data/matches.csv`)

**Target:** `data/matches.csv` (33 rows per 16-team Swiss stage; 7 rows for 8-team Playoffs).

```text
Show me a table with all matches played at <EVENT_NAME> (<STAGE_LIST>).
Include the following columns in the table: Date, Stage, Format (BO1/BO3/BO5), Team A, Team B, Team A VRS Rank at the time, Team B VRS Rank at the time, Team A 3-month map winrate before the event, Team B 3-month map winrate before the event, and the Final Score / Winner.
List every match in chronological order and do not skip any rounds.
```

---

## 2. Team VRS & 3-Month Stats Snapshot (`data/vrs_team_stats_<event>.csv`)

**Rule:** Always specify the exact cutoff date strictly before the stage begins so historical snapshots are preserved without leakage.

```text
For the last 3 months up to <SNAPSHOT_DATE>, show me a table with the VRS and team map statistics for these teams:
<PASTE TEAM LIST, ONE PER LINE>

Include these columns: Team, VRS Rank, VRS Points, Maps Played, Map Winrate (%), Maps vs Top 20, Winrate vs Top 20 (%), Round Winrate (%), and Team Rating.
If a team played 0 maps against Top 20 opponents, write 0 for Maps vs Top 20 and 0.0% for Winrate vs Top 20.
```

---

## 3. Map Pool Delta / Snapshot (`data/map_pool_<event>.csv`)

**Rule:** Request only newly entering teams (e.g., the 8 teams entering Stage 2 or Stage 3 directly) so you don't double-count matches already logged via Live Match Input.

```text
For the last 3 months (up to <SNAPSHOT_DATE>), show me a table with the map statistics on all 7 active maps (Anubis, Cache, Nuke, Dust2, Ancient, Inferno, Mirage) for these teams:
<PASTE NEW/ENTERING TEAM LIST, ONE PER LINE>

Include these columns: Team, Map, Maps Played, and Map Winrate (%).
Include all 7 maps for each team. If a team played 0 maps on a map, write 0 for Maps Played and 0.0% for Map Winrate.
```

---

## 4. Active Stage HLTV Fantasy Pool (`data/fantasy_players_<event>.csv`)

**Rule:** Include all competing teams (80 players for a 16-team Swiss stage; 40 players for 8-team Playoffs).

```text
Show me a table with the HLTV Fantasy player prices and 3-month individual stats (up to <SNAPSHOT_DATE>) for all teams competing in <EVENT_NAME> <STAGE>.
Include these columns: Player, Team, World Rank, Fantasy Price ($), Rating, CT Rating, T Rating, AWP Kills per Round, Headshot %, Opening/Entry %, Clutch %, Support %, Multi-kill %, and Deaths per Round (DPR).
Include all 5 starters for every competing team.
```

---

## 5. Post-Event Fantasy Actual Points (`data/fantasy_past_events.csv`)

```text
Show me a table with the final HLTV Fantasy results for all players in <EVENT_NAME> <STAGE>.
Include these columns: Player, Team, World Rank, Fantasy Price ($), Actual Fantasy Points, Picked %, and their pre-event 3-month Rating, CT Rating, T Rating, AWP, HS %, Entry %, Clutch %, Support %, Multi-kill %, and DPR.
```

---

## 6. Validation & Commit Checklist (After Converting Tables into `data/*.csv`)

```bash
# 1. Validate schemas, nulls, duplicates, Swiss invariants, and coverage
python3 scripts/validate_data.py

# 2. Run unit & anti-leakage tests
pytest -v tests/test_pipeline.py

# 3. Re-run retroactive Major & Fantasy backtest
python3 scripts/backtest_major.py --sims 5000

# 4. Commit data separately from code changes
git add data/
git commit -m "data: update <Event> <Stage> snapshots/results"
```
