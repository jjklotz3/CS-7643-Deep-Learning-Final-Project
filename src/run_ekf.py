"""
Extended Kalman Filter (EKF) baseline, run on our shared test set
=================================================================
Credit: Thomas Brandenburg. The ekf() function, its tuned settings and the
results table come from his notebook notebooks/brandenburg_extended_kalman.ipynb
(thomas branch), which builds on the Stone Soup EKF tutorial:
https://stonesoup.readthedocs.io/en/v1.9.1/auto_tutorials/02_ExtendedKalmanFilterTutorial.html

Slightly changed to run on my machine (skearns8) as a script, on the same test set as the
CVAE (data/training_examples/test.pt, made by src/train.py), so both models are
scored on exactly the same plays. What changed:
  1. Loads our test.pt and keeps x and y (the EKF tracks position only)
  2. Uses his tuned settings directly (outputs/ekf_best_params.npz), no re-tuning
  3. Saves to results/ekf/

Run:
    python src/run_ekf.py        all 16,087 test plays (about 30 min)
"""

# 1. Imports (Thomas's, plus 3 for running as a script)
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from stonesoup.models.transition.nonlinear import ConstantTurn
from stonesoup.models.measurement.linear import LinearGaussian
from stonesoup.types.detection import Detection
from stonesoup.predictor.kalman import ExtendedKalmanPredictor
from stonesoup.updater.kalman import KalmanUpdater
from stonesoup.types.state import GaussianState
from stonesoup.types.hypothesis import SingleHypothesis

import time
from pathlib import Path
import torch

# 2. Settings (Thomas's, plus his tuned values)
sampling_rate = 5
timestep = timedelta(seconds = 1 / sampling_rate)
future_frames = 20

best_params = {
    "linear_noise": 1.5018737551946681,
    "turn_noise": 3.3388109188514323,
    "measurement_std": 0.011253444689877146,
}

ROOT = Path(__file__).resolve().parents[1]
TEST_PATH = ROOT / "data" / "training_examples" / "test.pt"
OUT_DIR = ROOT / "results" / "ekf"

# 3. Thomas's ekf(), unchanged, pasted straight from his notebook
def ekf(inputs, targets, params):

    transition_model = ConstantTurn(
        linear_noise_coeffs = [params["linear_noise"]] * 2,
        turn_noise_coeff = params["turn_noise"]
    )

    measurement_model = LinearGaussian(
        ndim_state = 5,
        mapping = (0, 2),
        noise_covar = np.diag([params["measurement_std"]**2] * 2)
    )

    predictor = ExtendedKalmanPredictor(transition_model)
    updater = KalmanUpdater(measurement_model)

    start_time = datetime(2015, 1, 1)
    errors = []

    for past, actual in zip(inputs, targets):
        forecasts = []

        for obj in range(11):
            positions = past[:, obj]
            velocity = (positions[1] - positions[0]) * sampling_rate
            prior = GaussianState(
                [positions[1, 0], velocity[0], positions[1, 1], velocity[1], 0],
                np.diag([params["measurement_std"]**2, 100,
                         params["measurement_std"]**2, 100, 1]),
                timestamp=start_time + timestep)

            for frame, position in enumerate(positions[2:], start=2):
                measurement = Detection(
                    position,
                    timestamp=start_time + frame * timestep,
                    measurement_model = measurement_model)

                prediction = predictor.predict(prior, timestamp = measurement.timestamp)
                hypothesis = SingleHypothesis(prediction, measurement)
                prior = updater.update(hypothesis)

            forecast = []
            state = prior

            for step in range(future_frames):
                state = predictor.predict(state, timestamp = state.timestamp + timestep)
                position = np.asarray(state.state_vector)[[0, 2], 0]
                forecast.append(position.copy())

            forecasts.append(forecast)

        forecasts = np.stack(forecasts, axis=1)
        error = np.linalg.norm(forecasts - actual, axis=2)
        errors.append(error)

    return np.array(errors)


# 4. Run it on our test set
def main():

    # 4a. Load our test set, x and y only (new)
    test = torch.load(TEST_PATH, weights_only=True)
    test_inputs = test["past"][..., :2].numpy()       # [N, 10, 11, 2]
    test_targets = test["future"][..., :2].numpy()    # [N, 20, 11, 2]

    # 4b. Run the EKF (Thomas's line, plus a timer)
    print(f"running the EKF on {len(test_inputs)} test plays")
    start = time.time()
    test_errors = ekf(test_inputs, test_targets, best_params)     # [N, 20, 11]
    print(f"took {time.time() - start:.0f} s")

    # 4c. Results table (Thomas's, unchanged)
    results = []

    groups = {
        "Players": test_errors[:, :, 1:],
        "Ball": test_errors[:, :, :1],
        "Combined PB": test_errors}

    for group, errors in groups.items():
        for seconds in [1, 2, 3, 4]:
            frames = seconds * sampling_rate
            ade = errors[:, :frames].mean()
            fde = errors[:, frames - 1].mean()

            results.append({
                "Group": group,
                "Time (secs)": seconds,
                "ADE (ft)": ade,
                "FDE (ft)": fde})

    results = pd.DataFrame(results)
    print(results.round(4).to_string(index=False))

    # 4d. Save (like Thomas's, with new paths)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUT_DIR / "ekf_results.csv", index=False)
    np.save(OUT_DIR / "ekf_test_errors.npy", test_errors)


if __name__ == "__main__":
    main()
