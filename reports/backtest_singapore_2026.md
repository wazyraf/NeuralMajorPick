# Retroactive Backtest Report — PGL Major Singapore 2026 & HLTV Fantasy

> **Strict Cutoff Protocol:** All Singapore Stage 1 evaluations enforce `match_date < 2026-11-23` and `snapshot_date < 2026-11-23` (training set `n = 443` matches, using only `2026-11-22` VRS snapshots).

---

## 1. Confirmed Data & Codebase Findings (Before Upgrades)

1. **Missing & Inverted Data in `data/matches.csv`:**
   - PGL Major Singapore 2026 currently has **32 Stage 1 matches** logged (a complete 16-team Swiss stage has 33 matches).
   - **Missing match:** Round 5 (2-2 decider, 2026-11-27, BO3) `100 Thieves vs M80` (won by `100 Thieves`, confirmed by Stage 2 seeds).
   - **Inverted winner (Line 445):** `2026-11-24, HEROIC vs Imperial, BO1` has `winner = 1` (HEROIC), which violates Swiss bracket invariants (places HEROIC 1-0 vs Chinggis Warriors 0-1 and 100 Thieves 1-0 vs Imperial 0-1 in Round 2, and leaves Imperial 2-3 instead of 3-2). In reality, Imperial won that opener (`winner = 0`).
   - **Not yet logged:** Singapore Stage 2, Stage 3, and Playoffs matches, plus Singapore HLTV Fantasy `actual_points`.
2. **Confirmed Leakage Bug in `src/v4_inference.py` (`build_singapore_teams_df`):**
   - `build_singapore_teams_df` loaded `sub.iloc[-1]` from `vrs_team_stats_singapore.csv` without filtering by `snapshot_date < as_of_date`, leaking `2026-11-27` post-Stage-1 stats into Stage 1 simulations.
   - `scripts/backtest_major.py` fixes this during backtesting via `build_cutoff_teams_df` (and Phase 3 fixes it in `src/v4_inference.py`).
3. **Confirmed Feature-Weight Collapse in V4 Training:**
   - When `fit_v4_model` is trained with only `data/vrs_team_stats_singapore.csv` (snapshots on `2026-11-22` and `2026-11-27`), all 443 historical training matches before `2026-11-22` get empty VRS lookups, causing `diff_shrunk_top20_wr`, `diff_round_winrate`, and `diff_team_rating` to receive **exact `0.0000` coefficients**.
   - Additionally, `is_bo1` and `is_major` receive **exact `0.0000` coefficients** because `swap_features_v4` flips `y` and `diff_*` while leaving `is_bo1` and `is_major` unchanged (antisymmetric cancellation).
4. **Map Pool Snapshot Caveat (`data/map_pool_singapore.csv`):**
   - `map_pool_singapore.csv` has **no `snapshot_date` column** and was mutated in-place by Live Match Input during Stage 1. Therefore, `map_weight > 0` metrics on Stage 1 below are **optimistically biased** relative to a strictly pre-Stage-1 map pool snapshot.
5. **Fantasy Pool Coverage (`data/fantasy_players_singapore.csv`):**
   - Contains 75 players (15 teams) — missing all 5 players of `100 Thieves` and missing optional columns `world_rank`, `hs_pct`.

---

## 2. Singapore Major 2026 — Stage 1 Match Backtest (`n = 32`, cutoff `2026-11-23`)

| `map_weight` | Matches | Accuracy | BO1 Acc | BO3 Acc | LogLoss | Brier | ROC-AUC |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.00` (V4 Base) | 32 | 62.50% | 60.0% | 66.7% | 0.6570 | 0.2320 | 0.6559 |
| `0.10` | 32 | 59.38% | 55.0% | 66.7% | 0.6462 | 0.2266 | 0.7328 |
| `0.35` (Default) | 32 | 68.75% | 65.0% | 75.0% | 0.6251 | 0.2163 | 0.7692 |
| `0.55` | 32 | 71.88% | 70.0% | 75.0% | 0.6141 | 0.2110 | 0.7895 |

### Calibration Buckets (Favorite Confidence)

**V4 Base (`map_weight = 0.00`):**
| Bucket | Count | Mean Pred % | Actual Hit % |
|---|---:|---:|---:|
| 50–60% | 24 | 55.1% | 54.2% |
| 60–70% | 7 | 64.0% | 100.0% |
| 70–80% | 1 | 72.2% | 0.0% |
| 80–100% | 0 | — | — |

**V4 + Veto (`map_weight = 0.35`):**
| Bucket | Count | Mean Pred % | Actual Hit % |
|---|---:|---:|---:|
| 50–60% | 19 | 54.6% | 63.2% |
| 60–70% | 11 | 63.4% | 81.8% |
| 70–80% | 2 | 75.1% | 50.0% |
| 80–100% | 0 | — | — |

---

## 3. Swiss Pick'Em 10-Slot Backtest (Singapore Stage 1, 5,000 Sims)

Actual outcomes:
- **3-0:** `FlyQuest`, `Ninjas in Pyjamas`
- **3-1 / 3-2:** `Eternal Fire`, `Liquid`, `PARIVISION`, `Lynn Vision`, `Imperial`, `100 Thieves`
- **0-3:** `BC.Game`, `DENDELE`

| `map_weight` | 3-0 Hits | 3-1/3-2 Hits | 0-3 Hits | Total / 10 | Predicted 3-0 | Predicted 0-3 |
|---:|---:|---:|---:|---:|---|---|
| `0.00` | 1/2 | 3/6 | 1/2 | **5/10** | 100 Thieves, Ninjas in Pyjamas | Chinggis Warriors, BC.Game |
| `0.10` | 1/2 | 4/6 | 1/2 | **6/10** | 100 Thieves, Ninjas in Pyjamas | Chinggis Warriors, BC.Game |
| `0.35` | 1/2 | 3/6 | 0/2 | **4/10** | 100 Thieves, Ninjas in Pyjamas | Chinggis Warriors, 9z |
| `0.55` | 1/2 | 3/6 | 0/2 | **4/10** | 100 Thieves, Ninjas in Pyjamas | 9z, Chinggis Warriors |

**Key Takeaway:** Higher `map_weight` improved match-level LogLoss (partially aided by post-Stage-1 map pool updates), but **over-weighted sparse/regional map winrates** in Swiss Monte Carlo, pushing `9z` into 0-3 over `BC.Game` and dropping Pick'Em score from `6/10` (`map_weight = 0.10`) to `4/10` (`map_weight = 0.35`).

---

## 4. HLTV Fantasy Leave-One-Event-Out Backtest (`data/fantasy_past_events.csv`)

| Event | Players | Pearson $r$ | Spearman $\rho$ | MAE | Mean Bias (Pred − Act) | Pred Lineup Actual | Oracle Lineup Actual | Lineup Regret |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BLAST Rivals | 39 | 0.480 | 0.398 | 54.6 | +47.6 | -62.0 | 274.0 | 336.0 |
| IEM Beijing Playoffs | 30 | 0.400 | 0.392 | 42.3 | +39.9 | 131.0 | 232.0 | 101.0 |
| PGL Bucharest (Swiss) | 79 | 0.556 | 0.532 | 38.1 | +22.2 | 152.0 | 542.0 | 390.0 |
| PGL Masters Bucharest Playoffs | 40 | 0.101 | 0.113 | 55.1 | +52.3 | -36.0 | 240.0 | 276.0 |

**Root Causes of +22 to +52 pt Bias & High Regret:**
1. `score_fantasy_players` centers `rating_pts` around `1.00` instead of the tournament pool mean (~`1.07`) and adds uncalibrated `win_pts` + `qual_pts`, causing systematic positive inflation.
2. Real HLTV Fantasy `actual_points` has a heavy negative tail (early exits score `-20` to `-62`), whereas `Exp Pts` almost never goes negative.
3. `fit_fantasy_model_from_past` divides `actual_points` by a hardcoded `7.0` maps even for Playoffs events (3–6 maps) and only feeds the learned Ridge weights into a tiny `Stat Edge` clipped to `[-3.5, +5.5]`.

---

## 5. Priority Upgrades for Phase 3

1. **Multi-file VRS snapshot loader + staleness cap** (`max_age_days=90`) and `as_of_date` enforcement in `build_singapore_teams_df` / `build_teams_df`.
2. **Format-aware interaction term (`diff_vrs_points_norm * is_bo1`)** so BO1 upset variance is actually learned instead of cancelling to `0.0` under feature swapping, plus event-tier sample weighting (`Major > S-Tier LAN`).
3. **Full BO5 veto & 5-map series probability** + safe fallback for teams missing from `map_pool_*.csv` + optional `snapshot_date` filtering on map pools.
4. **Calibrated HLTV Fantasy model** trained directly on `actual_points` (with event-format map-volume adjustment and downside-aware centering) so `Mean Bias` drops near `0` and MAE improves across held-out events.
5. **Season & Tournament Registry (`config/tournaments.json`)** + Stage 1 / Stage 2 / Stage 3 / Playoffs (single-elim bracket) support in `app_v4.py`.

---

## 6. Phase 3 Ablation Results (Before vs After Upgrades)

### Match & Swiss Pick'Em Calibration
| Benchmark | Metric | Before (Baseline V4) | After (Phase 3 V4+) | Delta |
|---|---|---:|---:|---:|
| Singapore Stage 1 (`mw=0.00`, `n=32`) | LogLoss | 0.6570 | **0.6539** | -0.0031 |
| Singapore Stage 1 (`mw=0.00`, `n=32`) | Brier | 0.2320 | **0.2305** | -0.0015 |
| Singapore Stage 1 (`mw=0.35`, Swiss) | Pick'Em Hits | 4/10 | **5/10** | +1 slot |
| Cologne Major 2026 (`n=106`, blind) | Brier | 0.2261 | **0.2256** | -0.0005 |
| Cologne Major 2026 Playoffs (`n=7`) | Brier | 0.2135 | **0.2013** | -0.0122 |

### HLTV Fantasy Leave-One-Event-Out Calibration
| Event | MAE (Before → After) | Mean Bias (Before → After) | Pearson $r$ (Before → After) |
|---|---:|---:|---:|
| BLAST Rivals | 54.6 → **30.0** (-45%) | +47.6 → **+8.6** | 0.480 → **0.488** |
| IEM Beijing Playoffs | 42.3 → **24.4** (-42%) | +39.9 → **+13.9** | 0.400 → **0.402** |
| PGL Bucharest (Swiss) | 38.1 → **32.3** (-15%) | +22.2 → **-8.1** | 0.556 → **0.563** |
| PGL Masters Bucharest Playoffs | 55.1 → **31.8** (-42%) | +52.3 → **+19.4** | 0.101 → **0.110** |

---

## 7. Complete 107-Match PGL Major Singapore 2026 Backtest (Stage 1 + Stage 2 + Stage 3 + Playoffs)

After ingesting all 75 missing/remaining matches (fixing Stage 1 R1 `HEROIC vs Imperial` → Imperial win, adding Stage 1 R5 `100 Thieves vs M80`, all 33 Stage 2, all 33 Stage 3, and all 8 Playoffs matches — verified with **0 Swiss bracket violations** across all 107 matches):

### Key Diagnostic Discovery: Sparse-Snapshot Overfitting on Mid-Tournament Retrains
When retraining mid-tournament before Stage 2 (`cutoff = 2026-11-28`), only 33 of 476 training matches (6.9%) had non-zero VRS `team_rating` and `round_winrate` values. `StandardScaler` amplified those 33 rows by ~4×, overfitting to Stage 1's 3-0 OCE run by FlyQuest (`team_rating = 1.21`) and crashing rolling Stage 2 accuracy from **66.7% → 45.5%** (giving #11 FUT only 28.9% vs #61 FlyQuest!). Collinear `diff_wr_3m` + `diff_shrunk_map_wr` also split into opposite signs (`-0.197` / `+0.275`).

### Verified Fix: `SparseCoverageMasker` (`min_coverage = 0.25`) + Deduplicated `diff_shrunk_map_wr`
| Benchmark | Metric | Before Fix | + Coverage Guard | + Guard & Deduplicated WR (Shipped) |
|---|---|---:|---:|---:|
| **Singapore Rolling (`n=107`)** | Accuracy | 52.34% | 57.01% | **58.88% (+6.54%)** |
| **Singapore Rolling (`n=107`)** | LogLoss / Brier | 0.6913 / 0.2493 | 0.6779 / 0.2427 | **0.6722 / 0.2399** |
| **Singapore Rolling (`n=107`)** | ROC-AUC | 0.5527 | 0.5725 | **0.5897 (+0.0370)** |
| **Singapore Pre-Major Blind (`n=107`)** | Accuracy / LogLoss / AUC | 59.81% / 0.6581 / 0.6150 | 59.81% / 0.6581 / 0.6150 | **59.81% / 0.6578 / 0.6198** |
| **Cologne Pre-Major Blind (`n=106`)** | Accuracy / LogLoss / AUC | 59.43% / 0.6423 / 0.6885 | 59.43% / 0.6423 / 0.6885 | **59.43% / 0.6432 / 0.6853** |

*(Note: Chronological online Elo was also ablated and rejected because sparse inter-event match logs degraded LogLoss on all three benchmarks.)*


