""" 
Model is trained to predict player movement

Input is 2 seconds of a play (10 frames) Target is the next 4 seconds (20 frames)
For 11 agents: the ball + 5 offense players + 5 defense players =  11
The model sees and predicts x, y and z (height).

 This script is divided into 4 parts
  Part 1. Additional preprocessing  (Thomas's cleaned frames -> training examples)
  Part 2. The model                 (a small GAT -> Justin's CVAE )
  Part 3. The training loop         (guess -> measure -> adjust -> repeat)
  Part 4. Score it                  (best-of-20 minADE / minFDE at 1-4 s, players and ball)

Setup:  pip install -r requirements.txt
Run:    python src/train.py


        python src/train.py --remake-data    (after changing anything in Part 1)
"""
import argparse
import logging
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
import random
from torch.utils.data import TensorDataset, DataLoader
import optuna


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.trajectory_predictor import CVAE, CVAELoss, get_teacher_forcing_ratio
from evaluation.evaluation_functions import _best_of_k_sample_metrics, tune_cvae   # Justin's scoring + tuner
RUNS_DIR = ROOT / "runs"
FRAMES_DIR = ROOT / "data"                            # in:  Cleaned Frames from Pre-Processing output
FRAMES_NAME = "normalized_sportvu_5hz_batch_*.pkl"

SPLITS_PATH = ROOT / "configs" / "splits.json"        #  train / val / test splits
EXAMPLES_DIR = ROOT / "data" / "training_examples"     # out: train.pt, val.pt, test.pt

# Pre Processing up to this point: 5 frames per second, half-court plays
# only, every play going toward the right hoop. These steps finish the job:


# =====================================================================
# PART 1. ADDITIONAL PREPROCESSING STEPS TO HELP

#
#   1a. to_numbers       Keep x, y z, so the model gets a plain grid of numbers.
#                        Input is {'team_id': -1, 'player_id': -1, 'x': 96.0, 'y': 13.6, 'z': 4.5}
#                        Output: (96.0, 13.6, 4.5) -> 

#   1b. Label_Position   Use team average distance from basket to calculate Offense and apply label

#   
#   1c. cut_data         Cut plays into 6 s windows (2 s in -> 4 s out).

#   1d. Gen_Data         Run 1a-1c on every play, sort the games into
#                        train / val / test, and save.
# =====================================================================
EPOCHS       = 30         # passes through the training data (30: tuned lr is under 0.0001)
RUN_NAME     = "tuned"    # tuning round 2, trial 15
BETA_MAX     = 0.00062    # tuned
LR           = 9.1e-5     # tuned
WEIGHT_DECAY = 4.3e-5     # tuned
BATCH_SIZE   = 64
SEED         = 24
RUN_DIR      = RUNS_DIR / RUN_NAME
PAST, FUTURE, STRIDE = 10, 20, 2    # frames in, frames out, frames between examples
HOOP = np.array([88.75, 25.0])      # every play goes toward this hoop, on the right (feet)
HIDDEN_DIM   = 256        # tuned (from 64, 128, 256)
LATENT_DIM   = 64         # tuned (from 16, 32, 64)
HEADS        = 2          # tuned (from 1, 2, 4)
DROPOUT      = 0.058      # tuned (0 - 0.3)
RECON_LOSS   = "l1"       # tuned ("l2" or "l1")


def to_numbers(play):
    """1a. Keep x, y, z, as a plain grid of numbers: [frames, 11 agents, 3 positions]."""
    return np.array([[(a["x"], a["y"], a["z"]) for a in moment] for moment in play["positions"]],
                    dtype=np.float32)


def Label_Position(xyz):
    """1b. Take each team's average distance from the hoop. The team furthest away is the offense."""
    distance = np.linalg.norm(xyz[:, 1:, :2] - HOOP, axis=2)    # every player (x and y only)
    home_distance = distance[:, :5].mean()
    away_distance = distance[:, 5:].mean()
    if home_distance > away_distance:
        return xyz                                            # home is the offense: already first
    return xyz[:, [0, 6, 7, 8, 9, 10, 1, 2, 3, 4, 5]]         # swap away and home team (offense first always)


def cut_data(xyz):
    """1c. Cut one play into 30-frame clips, starting a new clip every 2 frames."""
    clip_length = PAST + FUTURE              # 10 + 20 = 30 frames
    last_start = len(xyz) - clip_length      # the last spot where a full clip still fits

    clips = []
    for start in range(0, last_start + 1, STRIDE):    # start at 0, 2, 4, ...
        end = start + clip_length
        clip = xyz[start:end]
        clips.append(clip)

    return clips


def Gen_Data():
    """1d. Run 1a-1c on every play in every game, then save train.pt, val.pt and test.pt."""

    # Step 1: establish Train Test Val Splits using the 17 pickle files
    gamesID = get_games_ids()

    random.seed(24)
    random.shuffle(gamesID)

    train = gamesID[0:35]

    val = gamesID[35:42]

    test = gamesID[42:50]

    #Dictionary of the Game ID with labeled (train/val/test)
    game_grouping = {}
    for games in train:
        game_grouping[games] = "train" 

    
    for games in val:
        game_grouping[games] = "val" 

    
    for games in test:
        game_grouping[games] = "test" 

    # Step 2: start an empty list of clips for each group
    clips = {"train": [], "val": [], "test": []}

    # Step 3: send every play in every file through 1a-1c
    
    for path in sorted(FRAMES_DIR.glob(FRAMES_NAME)):
        frames = pd.read_pickle(path)
        plays = frames.groupby(["gameid", "period", "sequence_id"], sort=False)
        for labels, play in plays:
            game_id = labels[0]
            if len(play) < 30:
                continue
            xyz = to_numbers(play)
            xyz = Label_Position(xyz)
            group = game_grouping[game_id]
            clips[group] += cut_data(xyz)
         

        

    # Step 4: split each clip into input/target, and save one file per group
    EXAMPLES_DIR.mkdir(exist_ok=True)
    for group in ["train", "val", "test"]:
        all_clips = torch.from_numpy(np.stack(clips[group]))    # [N, 30, 11, 3]
        past = all_clips[:, :PAST].clone()           # first 10 frames: what the model sees
        future = all_clips[:, PAST:].clone()         # last 20 frames: what it predicts
        torch.save({"past": past, "future": future}, EXAMPLES_DIR / f"{group}.pt")


def load_examples(split):
    """Returns Input [N, 10, 11, 3] (x, y, z) and Target [N, 20, 11, 3] (x, y, z), in feet."""
    data = torch.load(EXAMPLES_DIR / f"{split}.pt", weights_only=True)
    return data["past"], data["future"]


def get_games_ids():
    """ My little helper function for Gen_data(): This helps pull the Game ID's for each frame. S
        I want to make sure Train Test Validation splits are sorted by games """
    gamesID = []
    for path in sorted(FRAMES_DIR.glob(FRAMES_NAME)):
        frames = pd.read_pickle(path)
        for games in frames["gameid"].unique():
            if games not in gamesID:
                gamesID.append(games)

    return gamesID

        
            




# =====================================================================
# PART 2. THE MODEL (next)
# =====================================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def build_model():
    """2a. Make Justin's CVAE and put it on the GPU."""
    model = CVAE(input_dim=3, hidden_dim=HIDDEN_DIM, latent_dim=LATENT_DIM, 
                 trajectory_len=FUTURE, heads=HEADS, dropout=DROPOUT)    # x, y, z in; 20 frames out
    return model.to(DEVICE)

def make_guesses(model, past, num_futures=20):
    """2b. Ask the model for 20 different futures for each example."""
    guesses = []                      
    for _ in range(num_futures):
        guess = model.generate(past)            
        guesses.append(guess)
    return torch.stack(guesses, dim=1)   

# =====================================================================
# PART 3. THE TRAINING LOOP
# =====================================================================
SCALE = torch.tensor([94.0,50.0,10.0]) # scale to the dimensions of court and height of rim
def scale(xyz):
    return xyz / SCALE.to(xyz.device)

def unscale(xyz):
    return xyz * SCALE.to(xyz.device)

def train_epoch(model,batches,optimizer,loss_fn,teacher_forcing):
    model.train()
    total = 0 
    num_batches = len(batches)
    total = 0
    total_recon = 0       
    total_kl = 0          
    for past, future in batches:
        past = scale(past.to(DEVICE))
        future = scale(future.to(DEVICE))
        out,mu,logvar = model(past, future, teacher_forcing_ratio=teacher_forcing)
        loss, recon, kl = loss_fn(out, future, mu, logvar)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total  += loss.item()
        total_recon += recon.item()
        total_kl += kl.item()
     

    
    return total / num_batches, total_recon / num_batches, total_kl / num_batches

#needed for Check_val helper funciton. 
def best_of_20(guesses,future):
    guesses = guesses[...,1:,:2]
    future = future[..., 1:, :2] # [B, 20, 10, 2]
    future = future.unsqueeze(1) # [B, 1, 20, 10, 2] help prep the tensor for math
    distance = torch.linalg.norm(guesses - future, dim=-1) # Eucladean distance between the two trajectories across last dimension [B, 1, 20, 10, -> 2 <-]
    miss_per_guess = distance.mean(dim=(2,3)) #  [B,20] Average over timestep dimension and player dimension.... 20 timesteps X 10 players = 200 distances
    least_miss = miss_per_guess.min(dim=1).values # [B] take min value across
    return least_miss.mean().item()


def Check_val(model,batch_val):
    model.eval()
    total = 0
    num_batch = len(batch_val)
    with torch.no_grad():
        for past,future in batch_val:
            past = scale(past.to(DEVICE))
            future = future.to(DEVICE)
            guesses = make_guesses(model,past)
            guesses = unscale(guesses)
            score = best_of_20(guesses, future)

            total += score

    return total / num_batch



def train(model, train_past,train_future,val_past,val_future,epochs):
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    train_dataset = TensorDataset(train_past, train_future)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_dataset = TensorDataset(val_past,val_future)
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    cvae_loss = CVAELoss(recon_loss=RECON_LOSS, return_losses=True)
    best = float("inf")
    record = []
   
    
    

    for epoch in range(epochs):
        peak_ratio = get_teacher_forcing_ratio(epoch, epochs)
        cvae_loss.beta = BETA_MAX * min(1.0, epoch / 5) 
        loss, recon, kl = train_epoch(model, train_loader, optimizer, cvae_loss, peak_ratio)
        score = Check_val(model,val_loader)
       
        print(f"epoch {epoch}: train loss {loss:.4f}, val {score:.2f} ft")
        record.append({"epoch": epoch, "train_loss": loss, "kl": kl, "val": score,"beta": cvae_loss.beta, "teacher_forcing": peak_ratio})
        if score < best:
            best = score
            torch.save(model.state_dict(), RUN_DIR / "best_model.pt")
    return record

        








# =====================================================================
# PART 4. SCORE IT
# =====================================================================
#   Final numbers for the report, on the test set (use it once, at the end).
#   Uses Justin's best-of-20 scoring: each player gets their own best guess.
#   We score in feet, x and y only, with players and the ball listed separately.

def score_test(model, test_past, test_future):
    """4a. Load the best model, make 20 guesses per test play, score at 1, 2, 3 and 4 seconds."""
    # Step 1: load the best model saved during training
    model.load_state_dict(torch.load(RUN_DIR / "best_model.pt", map_location=DEVICE))
    model.eval()

    # Step 2: cut test into batches (no shuffle: we are only grading)
    test_dataset = TensorDataset(test_past, test_future)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    # Step 3: empty totals  totals["players"][5] = {"minADE": 0, "minFDE": 0}
    seconds = {5: "1 s", 10: "2 s", 15: "3 s", 20: "4 s"}    # frames -> seconds
    totals = {}
    for who in ["players", "ball"]:
        totals[who] = {}
        for frames in seconds:
            totals[who][frames] = {"minADE": 0.0, "minFDE": 0.0}
    num_plays = 0

    # Step 4: score every batch
    with torch.no_grad():
        for past, future in test_loader:
            past = scale(past.to(DEVICE))
            future = future.to(DEVICE)                       # stays in feet
            guesses = unscale(make_guesses(model, past))     # [B, 20, 20, 11, 3] in feet
            guesses = guesses.permute(1, 0, 2, 3, 4)         # [20, B, 20, 11, 3]  Justin's order

            groups = {
                "players": (guesses[..., 1:, :2], future[..., 1:, :2]),   # agents 1-10, x and y
                "ball":    (guesses[..., :1, :2], future[..., :1, :2]),   # agent 0, x and y
            }
            batch_size = len(past)
            for who, (who_guesses, who_future) in groups.items():
                for frames in seconds:
                    scores = _best_of_k_sample_metrics(who_guesses, who_future, frames=frames)
                    totals[who][frames]["minADE"] += scores["minADE"] * batch_size
                    totals[who][frames]["minFDE"] += scores["minFDE"] * batch_size
            num_plays += batch_size

        # Step 5: turn totals into averages 
    
    for who in totals:
        for frames, name in seconds.items():
            ade = totals[who][frames]["minADE"] / num_plays
            fde = totals[who][frames]["minFDE"] / num_plays
            totals[who][frames] = {"minADE": ade, "minFDE": fde}
          
    return totals


def main():
    
    torch.manual_seed(SEED)     
    parser = argparse.ArgumentParser()
    parser.add_argument("--remake-data", action="store_true")
    parser.add_argument("--tune", action="store_true")  
    args = parser.parse_args()

#  First-time users: this builds train.pt, val.pt and test.pt from Thomas's pickles.
    ready = all((EXAMPLES_DIR / f"{split}.pt").exists() for split in ("train", "val", "test"))
    if args.remake_data or not ready:
        Gen_Data()

    train_past, train_future = load_examples("train")
    val_past, val_future = load_examples("val")
    test_past, test_future = load_examples("test")

    if args.tune:
    # a random 20% of train and 3,000 val plays which is about 20% of val data. Will mention this for hyper-tuning in report
        pick = torch.randperm(len(train_past))[: len(train_past) // 5]
        vpick = torch.randperm(len(val_past))[:3000]

        # Justin's tuner doesn't scale, so we scale here
        train_loader = DataLoader(TensorDataset(scale(train_past[pick]), scale(train_future[pick])),
                                    batch_size=64, shuffle=True)
        val_loader = DataLoader(TensorDataset(scale(val_past[vpick]), scale(val_future[vpick])),
                                batch_size=256, shuffle=False)

        RUNS_DIR.mkdir(exist_ok=True)
        tune_log = logging.FileHandler(RUNS_DIR / "tune_log.txt", mode="w")     
        optuna.logging.get_logger("optuna").addHandler(tune_log)
        best_params = tune_cvae(train_loader, val_loader, DEVICE, n_trials=16, epochs=8)
        print("best settings:", best_params)

        RUNS_DIR.mkdir(exist_ok=True)
        with open(RUNS_DIR / "best_params.json", "w") as f:
            json.dump(best_params, f, indent=2)
        return                                   

     # Build Train test Model
    model = build_model()                                                        # Part 2
    record = train(model, train_past, train_future, val_past, val_future, EPOCHS)          # Part 3
    results = score_test(model, test_past, test_future)                          # Part 4

    results_dict = {
        "settings": {"hidden_dim": HIDDEN_DIM, "latent_dim": LATENT_DIM, "heads": HEADS,
"dropout": DROPOUT, "recon_loss": RECON_LOSS,"run": RUN_NAME, "epochs": EPOCHS, "beta_max": BETA_MAX, "lr": LR,
                     "weight_decay": WEIGHT_DECAY, "batch_size": BATCH_SIZE, "seed": SEED},"history": record,"test": results,}
    
    with open(RUN_DIR / "results.json", "w") as f:               # lets write it to a file for plot generation
        json.dump(results_dict, f, indent=2)
    # Print the final score
    print(results["players"][20])

if __name__ == "__main__":
    main()
