# CS-7643-Project-KKB
Repo for our 2026 Deep Learning Project. Members: Samuel Kearns, Justin Klotz, Thomas Brandenburg.

## Data preprocessing

`data/data_preprocessing.py` turns the 2015-16 SportVU tracking games into training tensors. For each game it builds 5 Hz frames, joins the play-by-play, filters to live-play events, and writes sliding windows of 10 context frames (`X`) and 20 target frames (`Y`).

### Inputs (not in the repo)

The raw data is too large for Git, so place these files yourself before running:

- Original Hugging Face Link: [dcayton/nba_tracking_data_15_16](https://huggingface.co/datasets/dcayton/nba_tracking_data_15_16)
- `data/raw/7z/*.7z`: Game archives (one JSON per game). Source: [linouk23/NBA-Player-Movements](https://github.com/linouk23/NBA-Player-Movements).
- `data/pbp_2015_16.csv`: the 2015-16 play-by-play. Source: [sumitrodatta/nba-alt-awards](https://github.com/sumitrodatta/nba-alt-awards).

### Setup

From the repo root, in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Run

```powershell
python data/data_preprocessing.py
```

Each game is saved to `data/processed_data/<gameid>_<home>_vs_<visitor>.pt` with keys `X`, `Y` and `game_id`. The script prints the windows per game and a `failed` dict for any game that raised an error. Expect about 5 minutes for all 50 games.

Output folders `data/processed_data/` and `data/raw/` are listed in `.gitignore`, so the tensors and raw archives are not committed.

Note: the script finds the repo root by looking for `pyproject.toml`. This repo doesn't have one yet, so the script will stop with `StopIteration` until we either add it or change that line.
