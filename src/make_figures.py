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
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CVAE_RESULTS = ROOT / "results" / "cvae_tuned" / "results.json"
EKF_RESULTS = ROOT / "results" / "ekf" / "ekf_results.csv"
FIG_DIR = ROOT / "figures"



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


def main():
    cvae, ekf = load_results()
    print_table(cvae, ekf)
    plot_training_curves(cvae)


if __name__ == "__main__":
    main()
