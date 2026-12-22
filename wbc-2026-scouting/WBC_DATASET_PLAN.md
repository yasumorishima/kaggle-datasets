# WBC 2026 Scouting Dataset — Data Guide

Pitch-by-pitch MLB Statcast data for players selected to the **WBC 2026 (World Baseball Classic)** rosters.
Regular season games of 2024 and 2025 only (corrected on 2026-12-22: earlier versions also held spring training and postseason pitches).

---

## Files

| File | Rows | Description |
|---|---|---|
| `statcast_batters.csv` | 324,943 | Pitch-by-pitch batting data, 18 countries |
| `statcast_pitchers.csv` | 211,852 | Pitch-by-pitch pitching data, 15 countries |
| `batter_summary.csv` | 111 | Per-player batting summary stats |
| `pitcher_summary.csv` | 92 | Per-player pitching summary stats |
| `rosters.csv` | 308 | MLB-affiliated WBC 2026 players (19 countries) |
| `stadiums.csv` | 15,029 | Outlines of the 30 MLB parks (as of about 2019) |
| `stadiums_LICENSE.txt` | - | MIT License of `stadiums.csv` |

---

## Key Columns

### statcast_batters.csv / statcast_pitchers.csv

| Column | Description |
|---|---|
| `country` | ISO country code (e.g. USA, JPN, DOM) |
| `country_name` | Full country name |
| `pitch_type` | Pitch type code (FF, SL, CH, CU, SI, FC, FS, ST, ...) |
| `release_speed` | Pitch velocity (mph) - pitchers file |
| `release_spin_rate` | Spin rate (rpm) - pitchers file |
| `plate_x / plate_z` | Pitch location at home plate |
| `launch_speed` | Exit velocity (mph), foul balls included |
| `launch_angle` | Launch angle (degrees), foul balls included |
| `estimated_woba_using_speedangle` | xwOBA |
| `events` | Plate appearance outcome (single, home_run, strikeout, ...) |
| `game_date` | Date of the game |

### batter_summary.csv

`mlbam_id`, `player_name`, `country`, `PA`, `AB`, `H`, `1B`, `2B`, `3B`, `HR`, `BB`, `HBP`, `K`, `TB`, `AVG`, `OBP`, `SLG`, `OPS`, `K_pct`, `BB_pct`, `xwOBA`, `avg_exit_velo`, `avg_launch_angle` (both: batted balls in play only)

### pitcher_summary.csv

`mlbam_id`, `player_name`, `country`, `total_pitches`, `PA_faced`, `K`, `BB`, `HR_allowed`, `H_allowed`, `opp_AVG`, `opp_SLG`, `K_pct`, `BB_pct`, `xwOBA_against`, `avg_velo`, `avg_spin_rate`, `pitch_type_count`, `primary_pitch`

### rosters.csv

`name`, `country`, `pool`, `position`, `team`, `on_40_man`, `role`

---

## Country Coverage

| Code | Country | Pool | Batting | Pitching |
|---|---|---|---|---|
| USA | USA | B (Houston) | yes | yes |
| JPN | Japan | C (Tokyo) | yes | yes |
| DOM | Dominican Republic | D (Miami) | yes | yes |
| VEN | Venezuela | D (Miami) | yes | yes |
| PUR | Puerto Rico | A (San Juan) | yes | yes |
| MEX | Mexico | B (Houston) | yes | yes |
| KOR | Korea | C (Tokyo) | yes | yes |
| NED | Netherlands | D (Miami) | yes | yes |
| CAN | Canada | A (San Juan) | yes | yes |
| ITA | Italy | B (Houston) | yes | yes |
| ISR | Israel | D (Miami) | yes | yes |
| GBR | Great Britain | B (Houston) | yes | yes |
| PAN | Panama | A (San Juan) | yes | yes |
| COL | Colombia | A (San Juan) | yes | yes |
| CUB | Cuba | A (San Juan) | yes | yes |
| TPE | Chinese Taipei | C (Tokyo) | yes | no |
| NCA | Nicaragua | D (Miami) | yes | no |
| AUS | Australia | C (Tokyo) | yes | no |
| BRA | Brazil | B (Houston) | no | no |
| CZE | Czechia | C (Tokyo) | no | no |

No player of Brazil or Czechia played in the MLB regular season in 2024 or 2025. Chinese Taipei, Nicaragua, and Australia have no pitcher records.

---

## Quick Start

```python
import pandas as pd

# Load summary stats
bat = pd.read_csv('/kaggle/input/wbc-2026-scouting/batter_summary.csv')
pit = pd.read_csv('/kaggle/input/wbc-2026-scouting/pitcher_summary.csv')

# Top batters by xwOBA (min 100 PA)
print(bat[bat['PA'] >= 100].sort_values('xwOBA', ascending=False).head(10))

# Load raw Statcast for a specific country
usa_bat = pd.read_csv(
    '/kaggle/input/wbc-2026-scouting/statcast_batters.csv',
    low_memory=False
)
usa_bat = usa_bat[usa_bat['country'] == 'USA']
```

---

## Analysis Ideas

- Compare batting exit velocity and xwOBA across national teams
- Study pitch arsenal composition and velocity by country
- Build country-level strength ratings for WBC pool predictions
- Analyze pitch type usage trends (e.g. Sweeper adoption)
- Explore how batting approach (K%, BB%, launch angle) varies by roster

---

## Website

Tournament results next to each player's MLB data: **https://yasumorishima.github.io/wbc-scouting/**

---

## Data Source

[Baseball Savant](https://baseballsavant.mlb.com/) (MLB Advanced Media, L.P.), checked against the MLB Stats API season totals.
Roster: WBC 2026 official roster (Baseball America, February 2026).
Park outlines: [GeomMLBStadiums](https://github.com/bdilday/GeomMLBStadiums) by Ben Dilday, via [pybaseball](https://github.com/jldbc/pybaseball).
License: CC0 1.0, except `stadiums.csv` (MIT, see `stadiums_LICENSE.txt`)
