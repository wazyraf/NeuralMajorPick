# HLTV AI Agent Prompt Pack & Data Ingestion Runbook

Use these **copy-paste prompts** with your external HLTV AI agent to fetch clean, leakage-free CSV blocks. Always enforce explicit date bounds, exact column headers, decimals (not percentages), and `0` / `NA` for missing data.

---

## 1. Team VRS & 3-Month Stats Snapshot (`data/vrs_team_stats_<event>.csv`)

**Rule:** Append new `snapshot_date` rows per team — **never overwrite** earlier snapshot dates.

```text
Fetch HLTV team stats and Valve Regional Standings (VRS) as of <SNAPSHOT_DATE> (strictly before the event starts) using a 3-month rolling window (<START_DATE> to <SNAPSHOT_DATE>) for the following teams:
<PASTE TEAM LIST>

Output ONLY a raw CSV block with these exact columns:
team,snapshot_date,vrs_rank,vrs_points,maps_played,map_winrate,top20_maps,top20_winrate,round_winrate,team_rating

Strict rules:
- snapshot_date must be <SNAPSHOT_DATE> (YYYY-MM-DD) on every row.
- map_winrate, top20_winrate, round_winrate must be decimals between 0.0000 and 1.0000 (e.g., 0.5840, NOT 58.4%).
- If top20_maps is 0, set top20_winrate to 0.0000. Never write "N/A" or "not stated".
- Match exact HLTV team spelling.
```

---

## 2. Map Pool Delta / Snapshot (`data/map_pool_<event>.csv`)

**Rule:** Request only newly entering teams or post-event deltas to avoid double-counting matches already logged via Live Match Input. Include `snapshot_date` for new events so historical backtests stay leakage-free.

```text
Fetch 3-month HLTV map winrates (<START_DATE> to <SNAPSHOT_DATE>) across the 7 active CS2 maps (Anubis, Cache, Nuke, Dust2, Ancient, Inferno, Mirage) for these teams:
<PASTE NEW/ENTERING TEAM LIST>

Output ONLY a raw CSV block with these exact columns:
team,map,maps_played,map_winrate,snapshot_date

Strict rules:
- Output exactly 7 rows per team (one for every active map).
- If a team played 0 maps on a map, output maps_played=0 and map_winrate=0.0.
- map_winrate must be a decimal between 0.0 and 1.0 (e.g., 0.625, NOT 62.5%).
- snapshot_date must be <SNAPSHOT_DATE> (YYYY-MM-DD).
```

---

## 3. Completed Event Match Results (`data/matches.csv`)

**Rule:** Append completed matches to `data/matches.csv` so the dataset compounds across every regular season tournament and Major.

```text
Fetch all completed match results for <EVENT_NAME> (<STAGE_LIST>, dates <START_DATE> to <END_DATE>).
For each match, include each team's pre-event VRS rank and pre-event 3-month map winrate (decimal 0..1).

Output ONLY a raw CSV block with these exact columns:
date,event_name,event_tier,stage,format,team_a,team_b,rank_a,rank_b,winrate_3m_a,winrate_3m_b,winner

Strict rules:
- date format: YYYY-MM-DD.
- event_tier must be one of: Major, S-Tier LAN, A-Tier LAN, Online.
- stage must be one of: Stage 1, Stage 2, Stage 3, Groups, Playoffs.
- format must be one of: BO1, BO3, BO5.
- winner must be 1 if team_a won, 0 if team_b won.
- Preserve chronological round order. Do not skip any matches (a 16-team Swiss stage must have exactly 33 rows).
```

---

## 4. Active Stage HLTV Fantasy Pool (`data/fantasy_players_<event>.csv`)

**Rule:** Include **all 16 competing rosters** (80 rows = 16 teams × 5 players; or 40 rows for an 8-team Playoffs).

```text
Fetch the HLTV Fantasy player pool and 3-month individual stats (<START_DATE> to <SNAPSHOT_DATE>) for <EVENT_NAME> <STAGE>.

Output ONLY a raw CSV block with these exact columns:
player,team,world_rank,price,rating,ct_rating,t_rating,awp,hs_pct,entry_pct,clutch_pct,support_pct,multikill_pct,dpr

Strict rules:
- price must be an integer in USD (e.g., 215000, NOT $215k).
- rating, ct_rating, t_rating, awp, dpr must be decimals (e.g., 1.14, 0.36, 0.62).
- hs_pct, entry_pct, clutch_pct, support_pct, multikill_pct must be numeric percentages without the % sign (e.g., 52.3, 12.9).
- Include exactly 5 players per team. No blank or "not stated" cells (use 0.0 if unavailable).
```

---

## 5. Post-Event Fantasy Actual Points (`data/fantasy_past_events.csv`)

**Rule:** Append after every completed event/stage so the Fantasy calibration model improves continuously.

```text
Fetch the final HLTV Fantasy realized points (`actual_points`) and pick rate (`picked_pct`) for every player in <EVENT_NAME> <STAGE>, alongside their pre-event 3-month stats.

Output ONLY a raw CSV block with these exact columns:
event_name,player,team,world_rank,price,actual_points,picked_pct,rating,ct_rating,t_rating,awp,hs_pct,entry_pct,clutch_pct,support_pct,multikill_pct,dpr

Strict rules:
- actual_points must be the signed integer (can be negative, e.g., -15 or 103).
- picked_pct must be numeric without % (e.g., 14.2).
- Every player must have a valid pre-event rating > 0.1.
```

---

## 6. Validation & Commit Checklist (Run Before Every CSV Commit)

```bash
# 1. Validate schemas, nulls, duplicates, Swiss invariants, and coverage
python3 scripts/validate_data.py

# 2. Run unit tests (anti-leakage, veto, Swiss/Playoffs, Fantasy)
pytest -v tests/test_pipeline.py

# 3. Re-run backtest when a Major stage completes
python3 scripts/backtest_major.py --sims 5000

# 4. Commit data separately from code changes
git add data/
git commit -m "data: update <Event> <Stage> snapshots/results"
```

### Post-Stage Checklist (What to Paste Back to Antigravity)
1. Completed match rows for `data/matches.csv` (verify 33 rows per Swiss stage, 7 rows for 8-team Playoffs).
2. New `snapshot_date` rows for `data/vrs_team_stats_<event>.csv` for entering/advancing teams.
3. Map pool rows for newly entering teams only (do not re-add teams already updated live).
4. Completed `actual_points` rows for `data/fantasy_past_events.csv`.
