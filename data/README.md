# GamePulse Data Directory

> **Disclaimer:** All datasets stored or generated in this directory are **100% synthetic** and created programmatically for educational and portfolio demonstration purposes. They do not represent real players, real transactions, or Electronic Arts (EA) systems or customer outcomes.

## Directory Layout

- `raw/`: Generated CSV files (`players.csv`, `game_sessions.csv`, `player_transactions.csv`) produced deterministically by `src/data_generation.py` (`seed=42`). Excluded from Git via `.gitignore` to avoid committing large raw datasets.
- `processed/`: Validated SQLite database (`gamepulse.db`), engineered snapshot feature datasets (`snapshots_features.parquet`), SQL query outputs, and evaluation summaries.

## Schema Summary

1. **`players.csv`** (10,000 rows)
   - `player_id`: Fictional unique identifier (`GP-00001` .. `GP-10000`)
   - `registration_date`: Account registration date (`YYYY-MM-DD`)
   - `player_region`: Broad simulated region (`North America`, `Europe`, `Asia-Pacific`, `Latin America`)
   - `device_type`: Primary platform (`PC`, `Console`, `Mobile`)
   - `acquisition_channel`: Simulated acquisition channel (`Organic`, `Creator Referral`, `Social Media`, `Paid Search`, `Platform Store`)
   - `player_level`: Baseline profile level at account creation / simulation start (static, leakage-free)

2. **`game_sessions.csv`** (100,000+ rows)
   - `session_id`: Unique session identifier (`SES-0000001` ..)
   - `player_id`: Foreign key referencing `players.player_id`
   - `session_date`: Timestamp of session start (`YYYY-MM-DD HH:MM:SS`)
   - `session_duration`: Duration in minutes
   - `levels_completed`: Progression levels completed during the session
   - `wins`: Match wins recorded in the session
   - `losses`: Match losses recorded in the session
   - `in_game_actions`: Total recorded gameplay actions

3. **`player_transactions.csv`**
   - `transaction_id`: Unique transaction identifier (`TXN-0000001` ..)
   - `player_id`: Foreign key referencing `players.player_id`
   - `transaction_date`: Timestamp of simulated purchase (`YYYY-MM-DD HH:MM:SS`)
   - `purchase_amount`: Simulated USD purchase amount
   - `purchase_category`: Simulated item category (`Cosmetic Skin`, `Battle Pass`, `Currency Pack`, `Starter Bundle`, `Expansion DLC`)

## Reproducing the Data

Run from the repository root:

```bash
python -m src.data_generation
```
