import itertools
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch import nn

from data import SPLITS, channel_stats, image_loaders
from load_data import load_coco_dominant10
from metrics import accuracy
from train import count_parameters, get_device, set_seed, train

# TODO:
# test with F1 score, or per-class accuracy
# compare with cosine scheduler
# implement tqdm, with verbose=False
# clip gradient test


class MLP(nn.Module):
    def __init__(self, dim_layers, activation=nn.ReLU, dropout=0.0):
        super().__init__()
        layers = [nn.Flatten()]
        for i, (in_dim, out_dim) in enumerate(itertools.pairwise(dim_layers)):
            layers.append(nn.Linear(in_dim, out_dim))
            if i < len(dim_layers) - 2:
                layers.extend([activation(), nn.Dropout(dropout)])
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class CNN(nn.Module):
    def __init__(self, channels=(32, 64, 128), num_classes=10, dropout=0.2):
        super().__init__()
        blocks = []
        for in_c, out_c in itertools.pairwise((3, *channels)):
            blocks.extend(
                [
                    nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                ]
            )
        self.net = nn.Sequential(
            *blocks,
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(channels[-1], num_classes),
        )

    def forward(self, x):
        return self.net(x)


def validation_score(model, loader) -> float:
    """Compute validation accuracy."""
    device = next(model.parameters()).device
    predictions, labels = [], []
    with torch.no_grad():
        for images, batch_labels in loader:
            images = images.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)
            predictions.append(model(images).argmax(dim=1))
            labels.append(batch_labels)
    return accuracy(torch.cat(predictions), torch.cat(labels))


def load_classification_data(batch_size=128, verbose=False, device=None):
    """Load data, normalize, and optionally print split summaries or preload tensors onto `device`."""
    data = load_coco_dominant10()
    mean, std = channel_stats(data["train"]["images"])
    loaders = dict(zip(SPLITS, image_loaders(data, batch_size, mean, std)))

    if device is not None and device.type == "cuda":
        try:
            for loader in loaders.values():
                loader.dataset.images = loader.dataset.images.to(device)
                loader.dataset.labels = loader.dataset.labels.to(device)
        except torch.cuda.OutOfMemoryError:
            for loader in loaders.values():
                loader.dataset.images = loader.dataset.images.cpu()
                loader.dataset.labels = loader.dataset.labels.cpu()
            torch.cuda.empty_cache()

    if verbose:
        print(f"Normalization with mean: {mean}, std: {std} (train set)")
        for split, loader in loaders.items():
            counts = torch.bincount(loader.dataset.labels, minlength=10)
            print(f"{split:>10}: Class distribution {counts}")
            print(f"{split:>10}: Examples {len(loader.dataset)}, batches {len(loader)}")
    return loaders


def plot_band(axis, curves, color, ylabel):
    for curve in curves:
        axis.plot(range(1, len(curve) + 1), curve, color=color, alpha=0.25)

    max_epochs = max(map(len, curves))
    means, stds = [], []
    for epoch in range(max_epochs):
        vals = torch.tensor([c[epoch] for c in curves if epoch < len(c)])
        means.append(vals.mean().item())
        stds.append(vals.std(unbiased=False).item())

    epochs = range(1, max_epochs + 1)
    axis.plot(epochs, means, color=color, linewidth=2, label="Mean")
    if len(curves) > 1:
        axis.fill_between(
            epochs,
            [m - s for m, s in zip(means, stds)],
            [m + s for m, s in zip(means, stds)],
            color=color,
            alpha=0.15,
            label="±1 std",
        )
    axis.set_xlabel("Epoch")
    axis.set_ylabel(ylabel)
    axis.legend()


def plot_results(histories, name, run_info=None):
    fig, (ax_loss, ax_val) = plt.subplots(1, 2, figsize=(10, 4))
    plot_band(ax_loss, [h["train_loss"] for h in histories], "tab:blue", "Train loss")
    plot_band(
        ax_val, [h["val_score"] for h in histories], "tab:red", "Validation accuracy"
    )
    fig.tight_layout()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path("output/classify") / f"{name}_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "plot.png", dpi=300, bbox_inches="tight")
    if run_info is not None:
        with open(output_dir / "results.json", "w") as f:
            json.dump(run_info, f, indent=2, default=str)
    print(f"Saved results to: {output_dir}")
    plt.show()


def run_experiment(
    name,
    make_model,
    make_optimizer,
    loaders,
    device,
    make_scheduler=None,
    epochs=50,
    patience=10,
    seeds=(64, 65, 66),
):
    """Train and evaluate a model configuration across one or more seeds."""
    print(f"\n--- {name} ---")
    loss_fn = lambda model, batch: F.cross_entropy(model(batch[0]), batch[1])
    val_fn = lambda model: validation_score(model, loaders["validation"])
    histories, val_accs, test_accs = [], [], []

    for seed in seeds:
        set_seed(seed)
        model = make_model().to(device)
        if seed == seeds[0]:
            print(model)
            print(f"Parameters: {count_parameters(model)}")
        optimizer = make_optimizer(model)
        scheduler = make_scheduler(optimizer) if make_scheduler else None
        if seed == seeds[0]:
            config = {
                "name": name,
                "model": str(model),
                "num_parameters": count_parameters(model),
                "optimizer": type(optimizer).__name__,
                "optimizer_params": optimizer.defaults,
                "scheduler": type(scheduler).__name__ if scheduler else None,
                "scheduler_params": scheduler.state_dict() if scheduler else None,
                "batch_size": loaders["train"].batch_size,
                "epochs": epochs,
                "patience": patience,
                "seeds": list(seeds),
            }

        history = train(
            model,
            optimizer,
            loss_fn,
            loaders["train"],
            val_fn,
            epochs,
            scheduler=scheduler,
            patience=patience,
            device=device,
        )
        best_val = history["val_score"][history["best_epoch"] - 1]
        test_acc = validation_score(model, loaders["test"])
        print(
            f"{name} seed {seed}: best epoch {history['best_epoch']}, "
            f"val acc {best_val:.4f}, test acc {test_acc:.4f}"
        )
        histories.append(history)
        val_accs.append(best_val)
        test_accs.append(test_acc)

    val_t, test_t = torch.tensor(val_accs), torch.tensor(test_accs)
    if len(seeds) > 1:
        print(f"Val acc:  {val_t.mean():.4f} +/- {val_t.std(unbiased=True):.4f}")
        print(f"Test acc: {test_t.mean():.4f} +/- {test_t.std(unbiased=True):.4f}")
    total_secs = sum(sum(h["seconds"]) for h in histories)
    print(f"Total training time: {total_secs:.1f}s")
    run_info = {
        **config,
        "val_acc_mean": val_t.mean().item(),
        "val_acc_std": val_t.std(unbiased=True).item() if len(seeds) > 1 else 0.0,
        "test_acc_mean": test_t.mean().item(),
        "test_acc_std": test_t.std(unbiased=True).item() if len(seeds) > 1 else 0.0,
        "total_seconds": total_secs,
        "runs": [
            {"seed": seed, **h, "best_val_acc": v, "test_acc": t}
            for seed, h, v, t in zip(seeds, histories, val_accs, test_accs)
        ],
    }
    plot_results(histories, name, run_info=run_info)


if __name__ == "__main__":
    MODELS = {"logreg", "mlp", "cnn"}
    selected = set(sys.argv[1:]) or MODELS
    if unknown := selected - MODELS:
        raise ValueError(
            f"Unknown experiment(s): {', '.join(sorted(unknown))}; choose from {', '.join(sorted(MODELS))}"
        )

    device = get_device()
    print(f"Device: {device}")
    loaders = load_classification_data(batch_size=64, device=device)

    # 2.1 Linear baseline - Multinomial Logistic Regression (MLP with no hidden layers)
    if "logreg" in selected:
        run_experiment(
            "LogisticRegression",
            lambda: MLP([3 * 64**2, 10]),
            lambda m: torch.optim.SGD(m.parameters(), lr=0.01, momentum=0.5),
            loaders,
            device,
        )

    # 2.2 MLP
    if "mlp" in selected:
        run_experiment(
            "MLP",
            lambda: MLP([3 * 64**2, 256, 256, 10], activation=nn.ReLU, dropout=0.2),
            lambda m: torch.optim.SGD(m.parameters(), lr=1e-3, momentum=0.5),
            loaders,
            device,
            epochs=50,
            patience=None,
            # seeds=(0,),
            make_scheduler=lambda opt: torch.optim.lr_scheduler.StepLR(
                opt, step_size=10, gamma=0.5
            ),
        )

    # 2.3 CNN
    if "cnn" in selected:
        run_experiment(
            "CNN",
            lambda: CNN(),
            lambda m: torch.optim.Adam(m.parameters(), lr=1e-3),
            loaders,
            device,
        )
