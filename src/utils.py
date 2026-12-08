import math

import matplotlib.pyplot as plt
import torch
from torch import nn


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


def plot_results(histories, save_path=None):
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
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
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


def visualize_model_weights(model, class_names=None, max_items=10, cols=5):
    """Plot the first linear layer's weights as 64x64 RGB images (0.5 = neutral gray)."""
    layer = next((m for m in model.modules() if isinstance(m, nn.Linear)), None)
    if layer is None or layer.in_features != 3 * 64 * 64:
        raise ValueError("First nn.Linear layer must have 3*64*64 input features.")

    weights = layer.weight[10:30].detach().cpu().float().view(-1, 3, 64, 64).permute(0, 2, 3, 1)
    max_abs = weights.abs().max().clamp(min=1e-12)
    imgs = (0.5 + 0.5 * (weights / max_abs)).clamp(0.0, 1.0)

    cols = max(1, min(cols, len(imgs)))
    rows = math.ceil(len(imgs) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.4, rows * 2.4), squeeze=False)
    for idx, ax in enumerate(axes.flat):
        if idx < len(imgs):
            ax.imshow(imgs[idx], interpolation="nearest")
            ax.set_xlabel(class_names[idx] if class_names else f"Hidden Unit {idx}")
        ax.set_xticks(())
        ax.set_yticks(())
        ax.set_frame_on(idx < len(imgs))

    fig.suptitle("Class Templates (0.5 = neutral gray)" if class_names else "Layer 0 Weights (0.5 = neutral gray)")
    fig.tight_layout()
    plt.show()
