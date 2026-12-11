import itertools
import json
import sys
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from data import SPLITS, channel_stats, image_loaders
from load_data import CLASSES, load_coco_dominant10
from metrics import accuracy, confusion_matrix, per_class_accuracy
from train import count_parameters, get_device, set_seed, train
from utils import (
    make_warmup_cosine_scheduler,
    plot_results,
    print_tables,
    visualize_model_weights,
)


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
    def __init__(self, channels=(32, 64, 64), num_classes=10, dropout=0.2):
        super().__init__()
        blocks = []
        for in_c, out_c in itertools.pairwise((3, *channels)):
            blocks.extend(
                [
                    nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_c),
                    nn.ReLU(),
                    nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_c),
                    nn.ReLU(),
                    nn.Dropout2d(dropout),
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


@torch.no_grad()
def predict(model, loader):
    device = next(model.parameters()).device
    predictions, labels = [], []
    for images, batch_labels in loader:
        predictions.append(model(images.to(device, non_blocking=True)).argmax(dim=1))
        labels.append(batch_labels.to(device, non_blocking=True))
    return torch.cat(predictions), torch.cat(labels)


@torch.no_grad()
def evaluate(model, loader):
    """Return (accuracy, mean cross-entropy loss) of `model` on `loader`."""
    device = next(model.parameters()).device
    total_loss, correct, n = 0.0, 0, 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        total_loss += F.cross_entropy(logits, labels, reduction="sum").item()
        correct += (logits.argmax(dim=1) == labels).sum().item()
        n += labels.size(0)
    return correct / n, total_loss / n


def load_classification_data(batch_size=128, flip=False, verbose=False, device=None):
    """Load data, normalize, and optionally print split summaries or preload tensors onto `device`."""
    data = load_coco_dominant10()
    mean, std = channel_stats(data["train"]["images"])
    loaders = image_loaders(data, batch_size, mean, std, flip=flip)

    if device is not None and device.type == "cuda":
        try:
            for loader in loaders:
                loader.dataset.images = loader.dataset.images.to(device)
                loader.dataset.labels = loader.dataset.labels.to(device)
        except torch.cuda.OutOfMemoryError:
            for loader in loaders:
                loader.dataset.images = loader.dataset.images.cpu()
                loader.dataset.labels = loader.dataset.labels.cpu()
            torch.cuda.empty_cache()

    if verbose:
        print(f"Normalization with mean: {mean}, std: {std} (train set)")
        for split, loader in zip(SPLITS, loaders):
            counts = torch.bincount(loader.dataset.labels, minlength=10)
            print(f"{split:>10}: Class distribution {counts}")
            print(f"{split:>10}: Examples {len(loader.dataset)}, batches {len(loader)}")
    return loaders


def run_experiment(
    name,
    make_model,
    make_optimizer,
    loaders,
    device,
    make_scheduler=None,
    epochs=50,
    patience=10,
    grad_clip=None,
    seeds=(64, 65, 66),
):
    """Train and evaluate a model configuration across one or more seeds."""
    train_loader, val_loader, test_loader = loaders
    print(f"\n--- {name} ---")
    loss_fn = lambda model, batch: F.cross_entropy(model(batch[0]), batch[1])

    val_losses = []
    def val_fn(model):
        acc, loss = evaluate(model, val_loader)
        val_losses.append(loss)
        return acc

    histories, val_accs, test_accs = [], [], []
    test_matrices = []
    test_per_class_accs = []

    for seed in seeds:
        set_seed(seed)
        model = make_model().to(device)
        if seed == seeds[0]:
            num_params = count_parameters(model)
            print(model)
            print(f"Parameters: {num_params}")
        optimizer = make_optimizer(model)
        scheduler = make_scheduler(optimizer) if make_scheduler else None
        if seed == seeds[0]:
            config = {
                "name": name,
                "model": str(model),
                "num_parameters": num_params,
                "optimizer": type(optimizer).__name__,
                "optimizer_params": optimizer.defaults,
                "scheduler": type(scheduler).__name__ if scheduler else None,
                "scheduler_params": scheduler.state_dict() if scheduler else None,
                "batch_size": train_loader.batch_size,
                "epochs": epochs,
                "patience": patience,
                "seeds": list(seeds),
            }

        val_losses = []
        history = train(
            model,
            optimizer,
            loss_fn,
            train_loader,
            val_fn,
            epochs,
            scheduler=scheduler,
            patience=patience,
            grad_clip=grad_clip,
            device=device,
        )
        history["val_loss"] = val_losses
        best_idx = history["best_epoch"] - 1
        best_val = history["val_score"][best_idx]
        test_preds, test_labels = predict(model, test_loader)
        test_acc = accuracy(test_preds, test_labels)
        test_matrix = confusion_matrix(test_preds, test_labels)
        test_per_class = per_class_accuracy(test_preds, test_labels)
        best_val_loss = history["val_loss"][best_idx] if history["val_loss"] else None
        val_loss_text = f"{best_val_loss:.4f}" if best_val_loss is not None else "n/a"
        print(
            f"{name} seed {seed}: best epoch {history['best_epoch']}, "
            f"val loss {val_loss_text}, val acc {best_val:.4f}, test acc {test_acc:.4f}"
        )
        print_tables(CLASSES, test_per_class, test_matrix)
        histories.append(history)
        val_accs.append(best_val)
        test_accs.append(test_acc)
        test_matrices.append(test_matrix)
        test_per_class_accs.append(test_per_class)

    mean_std = lambda t: (
        t.mean().item(),
        t.std(unbiased=True).item() if len(seeds) > 1 else 0.0,
    )
    val_mean, val_std = mean_std(torch.tensor(val_accs))
    test_mean, test_std = mean_std(torch.tensor(test_accs))
    test_matrix_mean = torch.stack(test_matrices).float().mean(dim=0)
    test_per_class_t = torch.stack(test_per_class_accs)
    test_per_class_mean = test_per_class_t.mean(dim=0)
    test_per_class_std = (
        test_per_class_t.std(dim=0, unbiased=True)
        if len(seeds) > 1
        else torch.zeros_like(test_per_class_mean)
    )
    if len(seeds) > 1:
        print(f"Val acc:  {val_mean:.4f} +/- {val_std:.4f}")
        print(f"Test acc: {test_mean:.4f} +/- {test_std:.4f}")
        print_tables(CLASSES, test_per_class_mean, test_matrix_mean, test_per_class_std)
    total_secs = sum(sum(h["seconds"]) for h in histories)
    print(f"Total training time: {total_secs:.1f}s")
    run_info = {
        **config,
        "val_acc_mean": val_mean,
        "val_acc_std": val_std,
        "test_acc_mean": test_mean,
        "test_acc_std": test_std,
        "test_confusion_matrix": {
            "classes": list(CLASSES),
            "rows_true_columns_predicted": test_matrix_mean.tolist(),
        },
        "test_per_class_accuracy": {
            cls: {
                "mean": mean.item(),
                "std": std.item(),
            }
            for cls, mean, std in zip(CLASSES, test_per_class_mean, test_per_class_std)
        },
        "total_seconds": total_secs,
        "runs": [
            {
                "seed": seed,
                **history,
                "best_val_acc": val,
                "test_acc": test,
                "test_confusion_matrix": matrix.tolist(),
                "test_per_class_accuracy": {
                    cls: value.item() for cls, value in zip(CLASSES, per_class)
                },
            }
            for seed, history, val, test, matrix, per_class in zip(
                seeds,
                histories,
                val_accs,
                test_accs,
                test_matrices,
                test_per_class_accs,
            )
        ],
    }
    output_dir = (
        Path("output/classify") / f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_results(histories, output_dir / "plot.png")
    (output_dir / "results.json").write_text(
        json.dumps(run_info, indent=2, default=str)
    )
    torch.save(model, output_dir / "model.pt")
    print(f"Saved results to: {output_dir}")

    return model


EXPERIMENTS = {
    "logreg": {
        "name": "LogisticRegression",
        "make_model": lambda: MLP([3 * 64**2, 10]),
        "make_optimizer": lambda m: torch.optim.SGD(
            m.parameters(), lr=0.001, momentum=0.5, weight_decay=0.1
        ),
        "make_scheduler": None,
        "epochs": 50,
        "patience": 10,
        "seeds": (64, 65, 66),
    },
    "mlp": {
        "name": "MLP",
        "make_model": lambda: MLP(
            [3 * 64**2, 256, 256, 10], activation=nn.ReLU, dropout=0.2
        ),
        "make_optimizer": lambda m: torch.optim.AdamW(
            m.parameters(), lr=2e-5, weight_decay=1e-4
        ),
        "make_scheduler": lambda opt: torch.optim.lr_scheduler.StepLR(
            opt, step_size=10, gamma=0.7
        ),
        "epochs": 100,
        "patience": None,
        "seeds": (64, 65, 66),
    },
    "cnn": {
        "name": "CNN",
        "make_model": lambda: CNN(dropout=0.1),
        "make_optimizer": lambda m: torch.optim.AdamW(
            m.parameters(), lr=1e-3, weight_decay=1e-4
        ),
        "make_scheduler": lambda opt: make_warmup_cosine_scheduler(
            opt, warmup_epochs=10, epochs=100
        ),
        "epochs": 100,
        "patience": 20,
        "seeds": (64, 65, 66),
    },
}


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--view":
        run_dir = Path(sys.argv[2])
        ckpt = run_dir / "model.pt"
        if not ckpt.is_file():
            sys.exit(f"Model checkpoint not found: {ckpt}")
        model = torch.load(ckpt, map_location="cpu", weights_only=False)
        visualize_model_weights(
            model,
            class_names=CLASSES
            if run_dir.name.startswith("LogisticRegression")
            else None,
        )
        sys.exit(0)

    selected = set(sys.argv[1:]) or set(EXPERIMENTS)
    if unknown := selected - set(EXPERIMENTS):
        raise ValueError(
            f"Unknown experiment(s): {', '.join(sorted(unknown))}; choose from {', '.join(sorted(EXPERIMENTS))}"
        )

    device = get_device()
    print(f"Device: {device}")
    loaders = load_classification_data(batch_size=256, flip=True, device=device)

    for key in ("logreg", "mlp", "cnn"):
        if key in selected:
            run_experiment(**EXPERIMENTS[key], loaders=loaders, device=device)
