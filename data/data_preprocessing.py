import numpy as np
import torch
import pandas as pd
import json
import tempfile
from pathlib import Path
import py7zr
from tqdm import tqdm

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
OUT_DIR = ROOT / "data/processed_data"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def read_game(archive):
    with tempfile.TemporaryDirectory() as tmp:
        with py7zr.SevenZipFile(archive) as z:
            z.extractall(path=tmp)
        return json.loads(next(Path(tmp).rglob("*.json")).read_text(encoding="utf-8"))

def _create_game_ts(game):

    gameid = int(game["gameid"])
    frames = {}
    for ev in game["events"]:
        event_id = int(ev["eventId"])
        for quarter, ts, _, _, _, entities in ev["moments"]:
            frames.setdefault((quarter, ts), (event_id, entities))   # first event wins

    rows = []
    for frame, ((quarter, ts), (event_id, entities)) in enumerate(sorted(frames.items())):
        for team_id, player_id, x, y, z in entities:
            rows.append((gameid, quarter, ts, event_id, frame, team_id, player_id, x, y, z))
    
    df = pd.DataFrame(rows, columns=["game_id", "quarter", "ts", "event_id", "frame",
                                     "team_id", "player_id", "x", "y", "z"])

    players = pd.DataFrame([
        {"team_id": t["teamid"], "team": t["name"], "player_id": p["playerid"],
         "name": f'{p["firstname"]} {p["lastname"]}'}
        for t in (game["events"][0]["home"], game["events"][0]["visitor"])
        for p in t["players"]])

    ball = pd.DataFrame([{"team_id": -1, "player_id": -1, "name": "BALL"}])

    df = df.merge(pd.concat([players, ball]), on=["team_id", "player_id"], how="left")
    return df

def _clean_game_ts(raw_ts):
    
    # Deduplicate time points
    clean_ts = raw_ts.drop_duplicates(subset=["quarter", "ts", "player_id"])
        
    # keep every 5th slot (200 ms = 5 Hz)
    # Do it by time instead of frame since the frame may not always line up properly.
    ticks = pd.DataFrame({"tick": np.arange(clean_ts["ts"].min(), clean_ts["ts"].max(), 200)})
    
    matched = pd.merge_asof(
        ticks, clean_ts,
        left_on="tick", right_on="ts",
        direction="nearest", tolerance=20,
    ).dropna(subset=["ts"])
    
    t0 = clean_ts["ts"].min()
    matched["frame"] = ((matched["tick"] - t0) // 200).astype(int)
    clean_ts = (clean_ts.drop(columns="frame")
                        .merge(matched[["ts", "frame"]], on="ts")
                        .sort_values(["frame", "team_id", "player_id"]))

    # add a readable UTC time, keep the ms ts for merging
    clean_ts["ts"] = pd.to_datetime(clean_ts["ts"], unit="ms", utc=True)
    
    # convert event_id to int for merging with pbp data
    clean_ts['event_id'] = clean_ts['event_id'].astype(int)
    
    # Remove frames with less than 11 entities (ball + 10 players) since we can't use them for training
    counts = clean_ts.groupby("frame")["player_id"].transform("size")
    clean_ts = clean_ts[counts == 11].copy()
    
    return clean_ts.reset_index(drop=True)

def _filter_join_pbp(ts, pbp):
    game_id = ts["game_id"].iloc[0]
    
    # filter pbp data by game and valid events
    """
    The following table shows the meaning of each EVENTMSGTYPE value in the play-by-play data detailing the result of each play.
    EVENTMSGTYPE	Meaning
    1	            Shot made
    2	            Shot missed
    3	            Free throw
    4	            Rebound
    5	            Turnover
    6	            Foul
    7	            Violation
    8	            Substitution
    9	            Timeout
    10	            Jump ball
    11	            Ejection
    12	            Start of Quarter
    13	            End of Quarter
    18	            Instant Replay
    """

    # add the play-by-play data to the timeseries, EVENT TYPE so we know the result of the play
    ts_joined = ts.merge(
            pbp,
            left_on=["game_id", "quarter", "event_id"],
            right_on=["GAME_ID", "PERIOD", "EVENTNUM"],
            how="left",
            suffixes=("", "_pbp"),
    ).drop(columns=["GAME_ID", "PERIOD", "EVENTNUM"])
    
    # Keep valid events that have a ball possession (i.e. not substitutions, timeouts, etc.)
    valid_event_types = [1, 2, 4, 5, 6, 7, 10] # Only want to look at events that have a ball possession (i.e. not substitutions, timeouts, etc.)
    ts_filtered = ts_joined.query("EVENTMSGTYPE in @valid_event_types")

    return ts_filtered

def _create_tensors(clean, home_id, K=10, H=20, stride=2):
    """
    We are creating frame vectors of the ordered position of ball, home, and visitor players.
    We want to make sure for the K + H window that all frames are consecutive and we filter windows out if they are larger than strid.
    returns: a context vector X [N, K, 11, 3], and target vector Y [N, H, 11, 3], where 
        N is number of windows of size K + H, 
        K is context frame length, 
        H is prediction frame length, 
        11 is number of entities (ball + 10 players), 
        3 is the x,y,z coordinates of each entity.
    """
    clean_copy = clean.copy()

    # fixed entity order: ball, then home players, then away players
    clean_copy["order"] = np.where(clean_copy["player_id"] == -1, 0,
                           np.where(clean_copy["team_id"] == home_id, 1, 2))
    
    clean_copy = clean_copy.sort_values(["frame", "order", "player_id"])
    
    frames = clean_copy["frame"].unique()
    T = clean_copy["frame"].nunique()
    pos = clean_copy[["x", "y", "z"]].to_numpy(np.float32).reshape(T, 11, 3)
    
    # Ensure that the frames are consecutive and that we only keep frames that are valid (i.e. live play)
    step_ok = np.diff(frames) == 1
    L = K + H
    starts = [s for s in range(0, T - L + 1, stride)
          if step_ok[s:s + L - 1].all()]
    X = np.stack([pos[s:s + K] for s in starts])        # context
    Y = np.stack([pos[s + K:s + L] for s in starts])    # target
    
    return torch.from_numpy(X), torch.from_numpy(Y)

def _process_single_game(game, pbp, K=10, H=20, stride=2):
    
    full_game_ts = _create_game_ts(game)
    ts_filtered = _clean_game_ts(full_game_ts)
    clean_full_game_ts = _filter_join_pbp(ts_filtered, pbp)
    home_id = game["events"][0]["home"]["teamid"]
    X, Y = _create_tensors(clean_full_game_ts, home_id, K=K, H=H, stride=stride)
    
    return X, Y

if __name__ == "__main__":
    
    pbp_columns = ["GAME_ID", "EVENTNUM", "EVENTMSGTYPE", "PERIOD"]
    pbp = pd.read_csv(ROOT / "data/pbp_2015_16.csv", usecols=pbp_columns)

    results, failed = {}, {}
    for archive in tqdm(sorted((ROOT / "data/raw/7z").glob("*.7z"))):
        try:
            game = read_game(archive)
            gameid = int(game["gameid"])
            home_team = game['events'][0]['home']['name']
            visitor_team = game['events'][0]['visitor']['name']
            X, Y = _process_single_game(game, pbp, K=10, H=20, stride=2)
            torch.save({"X": X, "Y": Y, "game_id": gameid}, OUT_DIR / f"{gameid}_{home_team}_vs_{visitor_team}.pt")
            results[gameid] = len(X)
        except Exception as e:                  # keep going if one game breaks
            failed[archive.name] = repr(e)

    print(pd.Series(results).describe())
    print("failed:", failed)