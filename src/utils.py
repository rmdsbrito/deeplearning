import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import torch


def plot_band(axis, curves, color, ylabel, label="Mean"):
    for curve in curves:
        axis.plot(range(1, len(curve) + 1), curve, color=color, alpha=0.25)

    max_epochs = max(map(len, curves))
    means, stds = [], []
    for epoch in range(max_epochs):
        vals = torch.tensor([c[epoch] for c in curves if epoch < len(c)])
        means.append(vals.mean().item())
        stds.append(vals.std(unbiased=False).item())

    epochs = range(1, max_epochs + 1)
    axis.plot(epochs, means, color=color, linewidth=2, label=label)
    if len(curves) > 1:
        axis.fill_between(
            epochs,
            [m - s for m, s in zip(means, stds)],
            [m + s for m, s in zip(means, stds)],
            color=color,
            alpha=0.15,
            label=f"{label} ±1 std",
        )
    axis.set_xlabel("Epoch")
    axis.set_ylabel(ylabel)
    axis.legend()


def plot_results(histories, name, output_dir="output/classify", run_info=None):
    fig, (ax_loss, ax_val) = plt.subplots(1, 2, figsize=(10, 4))
    plot_band(
        ax_loss, [h["train_loss"] for h in histories], "tab:blue", "Loss", label="Train"
    )
    if any(h.get("val_loss") for h in histories):
        plot_band(
            ax_loss,
            [h["val_loss"] for h in histories],
            "tab:orange",
            "Loss",
            label="Val",
        )
    plot_band(
        ax_val, [h["val_score"] for h in histories], "tab:red", "Validation accuracy"
    )
    fig.tight_layout()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(output_dir) / f"{name}_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "plot.png", dpi=300, bbox_inches="tight")
    if run_info is not None:
        with open(output_dir / "results.json", "w") as f:
            json.dump(run_info, f, indent=2, default=str)
    print(f"Saved results to: {output_dir}")
    plt.show()


def make_warmup_cosine_scheduler(optimizer, warmup_epochs=5, epochs=50):
    """Linearly warm up the learning rate, then apply cosine annealing."""
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, epochs - warmup_epochs),
        eta_min=0.1 * optimizer.param_groups[0]["lr"],
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
    )
