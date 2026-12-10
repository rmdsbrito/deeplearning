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


def visualize_model_weights(
    model, class_names=None, max_items=10, cols=5, save_path=None
):
    """Plot the first linear layer's weights as 64x64 RGB images (0.5 = neutral gray)."""
    layer = next((m for m in model.modules() if isinstance(m, nn.Linear)), None)
    if layer is None or layer.in_features != 3 * 64 * 64:
        raise ValueError("First nn.Linear layer must have 3*64*64 input features.")

    weights = (
        layer.weight[:max_items]
        .detach()
        .cpu()
        .float()
        .view(-1, 3, 64, 64)
        .permute(0, 2, 3, 1)
    )
    max_abs = weights.abs().max().clamp(min=1e-12)
    imgs = (0.5 + 0.5 * (weights / max_abs)).clamp(0.0, 1.0)

    cols = max(1, min(cols, len(imgs)))
    rows = math.ceil(len(imgs) / cols)
    fig, axes = plt.subplots(
        rows, cols, figsize=(cols * 2.4, rows * 2.4), squeeze=False
    )
    for idx, ax in enumerate(axes.flat):
        if idx < len(imgs):
            ax.imshow(imgs[idx], interpolation="nearest")
            ax.set_xlabel(class_names[idx] if class_names else f"Hidden Unit {idx}")
        ax.set_xticks(())
        ax.set_yticks(())
        ax.set_frame_on(idx < len(imgs))

    fig.suptitle(
        "Class Templates (0.5 = neutral gray)"
        if class_names
        else "Layer 0 Weights (0.5 = neutral gray)"
    )
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


def print_tables(classes, per_class, matrix, stds=None):
    prefix = "Mean test" if stds is not None else "Test"
    print(f"{prefix} per-class accuracy:")
    if stds is None:
        items = (f"{c}: {v:.4f}" for c, v in zip(classes, per_class))
        fmt = lambda x: f"{int(x):10}"
    else:
        items = (
            f"{c}: {m:.4f} +/- {s:.4f}" for c, m, s in zip(classes, per_class, stds)
        )
        fmt = lambda x: f"{x:10.2f}"
    print("  " + " | ".join(items))
    print(f"{prefix} confusion matrix (rows=true, columns=predicted):")
    print("  " + " ".join(f"{c:>10}" for c in classes))
    for cls, row in zip(classes, matrix):
        print(f"  {cls:>10} " + " ".join(fmt(x) for x in row))


def plot_shifts(shift_results, title, save_path):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(list(shift_results.keys()), list(shift_results.values()), marker="o")
    ax.set_xlabel("Shift (pixels, right & down)")
    ax.set_ylabel("Test accuracy")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
