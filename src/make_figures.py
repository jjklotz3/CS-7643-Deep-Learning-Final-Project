"""
Make the results table (T1) and the training-curves plot (P2) for the report.

Reads only saved result files, so it runs in seconds and never retrains:
    results/cvae_tuned/results.json   CVAE settings, history per epoch, test minADE/minFDE
    results/ekf/ekf_results.csv       EKF ADE/FDE (made by src/run_ekf.py)

Run:
    python src/make_figures.py

Makes:
    prints T1 in the terminal (copy it into the report)
    figures/training_curves.png   (P2)
    figures/generalization.csv    (train vs val vs test, same metric; about 5 min on a GPU)
"""
import json
import sys
from pathlib import Path
import torch
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CVAE_RESULTS = ROOT / "results" / "cvae_tuned" / "results.json"
EKF_RESULTS = ROOT / "results" / "ekf" / "ekf_results.csv"
FIG_DIR = ROOT / "figures"

sys.path.insert(0, str(ROOT / "src"))
from train import load_examples, build_model, Check_val, DEVICE

# 1. LOAD THE SAVED RESULTS
# ================================
"""Returns the CVAE results as a dict and the EKF results as a table."""
def load_results():
    with open(CVAE_RESULTS) as f:      # open the JSON file for reading
        cvae = json.load(f)            # turns it into a Python dict

    ekf = pd.read_csv(EKF_RESULTS)     # the CSV becomes a pandas table

    
    return cvae, ekf



# 2. T1: RESULTS TABLE (EKF vs CVAE, players and ball, 1-4 s)
# ===================================================
"""Prints EKF vs CVAE, ADE / FDE at 1, 2, 3 and 4 s, players and ball."""
def print_table(cvae, ekf):
   
    rows = []
    for group, ekf_name in (("players", "Players"), ("ball", "Ball")):
        for seconds, frames in ((1, "5"), (2, "10"), (3, "15"), (4, "20")):
            e = ekf[(ekf["Group"] == ekf_name) & (ekf["Time (secs)"] == seconds)].iloc[0]
            c = cvae["test"][group][frames]
            rows.append({"group": group, "seconds": seconds,
                         "EKF ADE": e["ADE (ft)"], "EKF FDE": e["FDE (ft)"],
                         "CVAE minADE": c["minADE"], "CVAE minFDE": c["minFDE"]})

    table = pd.DataFrame(rows)
    print(table.round(2).to_string(index=False))
    FIG_DIR.mkdir(exist_ok=True)
    table.round(2).to_csv(FIG_DIR / "results_table.csv", index=False)



# 3. P2: TRAINING CURVES (val miss, train loss and KL by epoch)
# =====================================================================
def plot_training_curves(cvae):
    """Saves figures/training_curves.png: val miss, train loss and KL by epoch."""
    history = pd.DataFrame(cvae["history"])          # one row per epoch
    best = history.loc[history["val"].idxmin()]      # the epoch that was kept

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))    # 1 row, 3 panel set up to fit nicely in report

    axes[0].plot(history["epoch"], history["val"], marker="o")
    axes[0].axvline(best["epoch"], color="gray", linestyle="--", label=f"best epoch ({int(best['epoch'])})")
    axes[0].set_title("Validation miss (best of 20)")
    axes[0].set_ylabel("feet")
    axes[0].legend()

    axes[1].plot(history["epoch"], history["train_loss"], marker="o")
    axes[1].set_title("Training loss")

    axes[2].plot(history["epoch"], history["kl"], marker="o")
    axes[2].set_yscale("log")                        
    axes[2].set_title("KL")

    for ax in axes:
        ax.set_xlabel("epoch")

    fig.tight_layout()                               # stops labels overlapping
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / "training_curves.png", dpi=150)
    print("saved", FIG_DIR / "training_curves.png")


# 4. GENERALIZATION table for report (train vs val vs test, min ADE)
# =============================================================
MODEL_PATH = ROOT / "results" / "cvae_tuned" / "best_model.pt"

def check_generalization():
    """Scores the best model on train, val and test with Check_val (best of 20, players, feet).
    Saves figures/generalization.csv. Read-only: loads the saved model, never retrains.
    This helps Display generalization"""

    model = build_model()
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))

    
    # same random guesses every run
    torch.manual_seed(24)

    # Score each split with the same ruler
    rows = []
    for split in ("train", "val", "test"):
        past, future = load_examples(split)
        loader = DataLoader(TensorDataset(past, future), batch_size=256, shuffle=False)
        miss = Check_val(model, loader)
        rows.append({"split": split, "plays": len(past), "miss (ft)": round(miss, 2)})
        print(f"{split}: {miss:.2f} ft on {len(past)} plays")

    # Print and save
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    FIG_DIR.mkdir(exist_ok=True)
    table.to_csv(FIG_DIR / "generalization.csv", index=False)
    print("saved", FIG_DIR / "generalization.csv")



# 5. 1 Player, 20 Guesses for posterior collapse investigation
# =====================================================================
def plot_sample_spread(play=0, player=1):
    """One test play, one player: past, real future, and the CVAE's 20 guesses."""
    from train import make_guesses, scale, unscale

    # Load the model and the test plays
    model = build_model()
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    torch.manual_seed(24)
    past, future = load_examples("test")

    # 20 guesses for one play, (feet)
    with torch.no_grad():
        guesses = unscale(make_guesses(model, scale(past[play:play + 1].to(DEVICE)))).cpu()[0]   # [20, 20, 11, 3]

    # Draw: court position over time, one panel for x and one for y
    t_past = torch.arange(-9, 1) / 5          # 10 past frames: -1.8 to 0 s
    t_future = torch.arange(1, 21) / 5          # 20 future frames: 0.2 to  4 s

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    for d, name in enumerate(["x", "y"]):
        ax = axes[d]
        for k in range(20):
            ax.plot(t_future, guesses[k, :, player, d], color="tab:blue", alpha=0.35)
        ax.plot(t_past, past[play, :, player, d], color="black", linewidth=2, label="past 2 s")
        ax.plot(t_future, future[play, :, player, d], color="black", linestyle="--", label="real future")
        ax.set_xlabel("time (s)")
        ax.set_ylabel(f"{name} court position (ft)")
    axes[0].plot([], [], color="tab:blue", label="20 samples")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "sample_spread.png", dpi=150)
    print("saved", FIG_DIR / "sample_spread.png")




def main():
    cvae, ekf = load_results()
    print_table(cvae, ekf)
    plot_training_curves(cvae)
    check_generalization()
    plot_sample_spread()


if __name__ == "__main__":
    main()
