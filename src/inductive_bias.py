import argparse
import json
from pathlib import Path

import torch

from classify import (
    CNN,
    EXPERIMENTS,
    MLP,
    load_classification_data,
    predict,
    run_experiment,
)
from load_data import CLASSES
from metrics import accuracy
from train import get_device
from utils import plot_shifts, visualize_model_weights


def shift_images(images, shift):
    """Shift (B, C, H, W) images right and down by `shift` pixels, zero-filling the border."""
    if shift == 0:
        return images
    out = torch.zeros_like(images)
    out[:, :, shift:, shift:] = images[:, :, :-shift, :-shift]
    return out


def permute_pixels(images, perm):
    """Apply a fixed spatial permutation `perm` of length H*W to (N, C, H, W) images."""
    n, c, h, w = images.shape
    return images.reshape(n, c, h * w)[:, :, perm].reshape(n, c, h, w)


def evaluate_shifts(model, test_loader, shifts):
    """Evaluate `model` on test images shifted by each value in `shifts`."""
    model.eval()
    orig = test_loader.dataset.images
    results = {}
    try:
        for s in shifts:
            test_loader.dataset.images = shift_images(orig, s)
            acc = accuracy(*predict(model, test_loader))
            results[s] = acc
            print(f"Shift {s:2d} px | test acc: {acc:.4f}")
    finally:
        test_loader.dataset.images = orig
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "tasks", nargs="*", choices=("viz", "shift", "perm"), default=[]
    )
    parser.add_argument("--model", choices=("mlp", "cnn"), default="mlp")
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=None,
        help="Trained model.pt for shift eval & weight viz",
    )
    parser.add_argument(
        "--logreg-ckpt",
        type=Path,
        default=None,
        help="Trained LogisticRegression model.pt for template viz",
    )
    parser.add_argument(
        "--shifts", type=int, nargs="+", default=[0, 1, 2, 3, 4, 6, 8, 12, 16]
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--perm-seed", type=int, default=0)
    args = parser.parse_args()

    tasks = set(args.tasks) or {"viz", "shift", "perm"}
    device = get_device()
    loaders = load_classification_data(batch_size=256, flip=True, device=device)

    model = None
    if "shift" in tasks or ("viz" in tasks and args.model == "mlp"):
        if args.ckpt is not None:
            model = torch.load(args.ckpt, map_location=device, weights_only=False)
        elif "shift" in tasks or args.logreg_ckpt is None:
            exp = dict(EXPERIMENTS[args.model])
            if args.seeds is not None:
                exp["seeds"] = tuple(args.seeds)
            exp["name"] = f"{exp['name']}_baseline"
            model = run_experiment(**exp, loaders=loaders, device=device)

    model_name = args.model
    if isinstance(model, MLP):
        model_name = "mlp"
    elif isinstance(model, CNN):
        model_name = "cnn"

    out_dir = Path("output/inductive_bias") / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    exp = dict(EXPERIMENTS[model_name])
    if args.seeds is not None:
        exp["seeds"] = tuple(args.seeds)

    if "viz" in tasks:
        if args.logreg_ckpt is not None:
            logreg = torch.load(
                args.logreg_ckpt, map_location="cpu", weights_only=False
            )
            visualize_model_weights(
                logreg, class_names=CLASSES, save_path=out_dir / "logreg_templates.png"
            )
        if isinstance(model, MLP):
            visualize_model_weights(
                model, max_items=10, save_path=out_dir / "mlp_first_layer.png"
            )

    if "shift" in tasks:
        print("\n--- Experiment (i): Shifted test images ---")
        shift_results = evaluate_shifts(model, loaders[2], args.shifts)
        plot_shifts(
            shift_results,
            f"{model_name.upper()} accuracy under image shift",
            out_dir / f"{model_name}_shift.png",
        )
        (out_dir / "shift_results.json").write_text(json.dumps(shift_results, indent=2))

    if "perm" in tasks:
        print("\n--- Experiment (ii): Retraining on fixed pixel permutation ---")
        perm = torch.randperm(
            64 * 64, generator=torch.Generator().manual_seed(args.perm_seed)
        )
        for loader in loaders:
            loader.dataset.images = permute_pixels(
                loader.dataset.images, perm.to(loader.dataset.images.device)
            )
        exp["name"] = f"{exp['name']}_permuted"
        run_experiment(**exp, loaders=loaders, device=device)


if __name__ == "__main__":
    main()
