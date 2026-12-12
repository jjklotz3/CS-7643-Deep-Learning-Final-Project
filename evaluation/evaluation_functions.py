import torch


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
def _evaluate_model(model, test_loader, num_samples=20, horizons=(5, 10, 15, 20), device=None):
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
    if device is None:
        device = next(model.parameters()).device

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
    
    
""" 
NEED TO DISCUSS WHAT PLOTTING FUNCTIONS FOR RESULTS WE SHOULD SHOW
"""
