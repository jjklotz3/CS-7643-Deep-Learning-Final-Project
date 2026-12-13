import torch
import optuna
import torch
from models.trajectory_predictor import CVAE, CVAELoss, get_teacher_forcing_ratio

def _ade(pred, target, frames=20):
    """
    Calculates Average Displacement Error (ADE), average Euclidean error over the frames up to time t (1s = 5f, 2s = 10f, 3s = 15f, 4s = 20f) where f = frame number

    Args:
        y_hats:   [B, T, N, C] or [K, B, T, N, C] where k = 20 trajectories sampled from the model.
        ys: [B, T, N, C]
        frames: Number of frames to evaluate (1s = 5f, 2s = 10f, 3s = 15f, 4s = 20f).
    Returns:
        Per-agent ADE of shape [B, N] or [K, B, N].
    """
    pred_h = pred[..., :frames, :, :] # ... means covering all of the dimensions that are not written out as there could be a K dimension for best-of-K sampling
    target_h = target[:, :frames, :, :]
    if pred_h.ndim == 5:
        target_h = target_h.unsqueeze(0)

    dist = torch.linalg.norm(pred_h - target_h, dim=-1)  
    return dist.mean(dim=-2) 

def _fde(pred, target, frames=20):
    """
    Final Displacement Error (FDE), relative error for each individual frame measured at t (1s = 5f, 2s = 10f, 3s = 15f, 4s = 20f) where f = frame number

    Args:
        pred:    [B, T, N, C] or [K, B, T, N, C] where k = 20 trajectories sampled from the model.
        target: [B, T, N, C]
        frames: Target frame to evaluate (1s = 5f, 2s = 10f, 3s = 15f, 4s = 20f).
    Returns:
        Per-agent FDE of shape [B, N] or [K, B, N].
    """
    pred_f = pred[..., frames - 1, :, :]
    target_f = target[:, frames - 1, :, :]
    if pred_f.ndim == 4:
        target_f = target_f.unsqueeze(0)

    return torch.linalg.norm(pred_f - target_f, dim=-1)  # [..., N]

def _best_of_k_sample_metrics(preds, target, frames=20):
    """
    Compute agent-wise (minADE, minFDE) best-of-K metrics.

    Args:
        preds:  [K, B, T, N, C] where k = 20 trajectories sampled from the model.
        target: [B, T, N, C]
        frames: Number of frames to evaluate (5=1s, 10=2s, 15=3s, 20=4s).
    Returns:
        Dict with scalar floats: minADE, minFDE.
    """
    ade = _ade(preds, target, frames=frames)  # [K, B, N]
    fde = _fde(preds, target, frames=frames)  # [K, B, N]

    return {
        "minADE": ade.min(dim=0).values.mean().item(),
        "minFDE": fde.min(dim=0).values.mean().item(),
    }

@torch.no_grad()
def _evaluate_model(model, test_loader, device, num_samples=20, horizons=(5, 10, 15, 20)):
    """
    Evaluate a trajectory model on a normalized test DataLoader using Best-of-K sampling.

    Args:
        model:       Model with a `.generate(x)` method returning [B, T, N, C].
        test_loader: DataLoader yielding (x, y) batches.
        num_samples: Number of sampled trajectories per window (K=20).
        horizons:    Frame counts to evaluate (default (5, 10, 15, 20) for 1s, 2s, 3s, 4s).
        device:      Target device (defaults to model's parameter device).

    Returns:
        Dict mapping horizon label (e.g. "1s", "2s", "3s", "4s") to {minADE, minFDE}.
    """
    model.eval()
    totals = {
        f"{h // 5}s": {"minADE": 0.0, "minFDE": 0.0}
        for h in horizons
    }
    total_windows = 0

    for x, y in test_loader:
        x = x.to(device)
        y = y.to(device)
        batch_size = x.shape[0]

        preds = torch.stack([model.generate(x) for _ in range(num_samples)], dim=0)  # [K, B, T, N, C]

        for h in horizons:
            metrics = _best_of_k_sample_metrics(preds, y, frames=h)
            key = f"{h // 5}s"
            for name, val in metrics.items():
                totals[key][name] += val * batch_size

        total_windows += batch_size

    if total_windows == 0:
        return totals

    return {
        key: {name: val / total_windows for name, val in m.items()}
        for key, m in totals.items()
    }

def tune_cvae(train_loader, val_loader, device, n_trials=50, epochs = 10):

    """ 
    Hyperparameter tuning function for the CVAE model using Optuna for automated model training. 
    args:
        train_loader: [B, T_past + T_future, 11, 3]
        val_loader: [B, T_past + T_future, 11, 3]
        device: torch device
    outputs:
        best_params: dictionary of best hyperparameters found by Optuna
    
    """
    def objective(trial):
        beta = trial.suggest_float("beta", 1e-4, 1e-1, log=True)
        lr = trial.suggest_float("lr", 1e-5, 1e-3, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
        hidden_dim = trial.suggest_categorical("hidden_dim", [64, 128, 256])
        latent_dim = trial.suggest_categorical("latent_dim", [16, 32, 64])
        heads = trial.suggest_categorical("heads", [1, 2, 4])
        recon_loss = trial.suggest_categorical("recon_loss", ['l2', 'l1'])
        dropout = trial.suggest_float("dropout", 0.0, 0.3)

        model = CVAE(
            input_dim=3,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            trajectory_len=20,
            heads=heads,
            dropout=dropout,
        ).to(device)
        criterion = CVAELoss(beta=beta, recon_loss=recon_loss)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

        for epoch in range(epochs):
            model.train()
            teach_forcing_ratio = get_teacher_forcing_ratio(epoch, epochs)
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                out, mu, logvar = model(x, y, teacher_forcing_ratio=teach_forcing_ratio)
                loss = criterion(out, y, mu, logvar)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0) # Fail safe for large expanding gradients over 20-30 recurrent steps
                optimizer.step()

            # Evaluate 4s minADE on validation set as it gives a better indication of model performance than FDE.
            val_metrics = _evaluate_model(model, val_loader, num_samples=20, horizons=(20,), device=device)
            val_min_ade = val_metrics["4s"]["minADE"]
            trial.report(val_min_ade, epoch)
            
            # Interesting function that does a stop loss on clearly worse performing trails so the full number of epochs doesn't have to be run for all trials. Saves time on the number of hyperparameter combinations that need to be evaluated.
            if trial.should_prune():
                raise optuna.TrialPruned()

        return val_min_ade

    study = optuna.create_study(direction="minimize", pruner=optuna.pruners.MedianPruner())
    study.optimize(objective, n_trials=n_trials)
    return study.best_params
    
""" 
NEED TO DISCUSS WHAT PLOTTING FUNCTIONS FOR RESULTS WE SHOULD SHOW
"""
