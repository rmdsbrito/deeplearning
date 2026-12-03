from load_data import load_coco_dominant10
from data import SPLITS, channel_stats, image_loaders
from train import get_device, set_seed, count_parameters, train
from metrics import accuracy

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.autograd import Variable
from torch.utils.data.sampler import SubsetRandomSampler
import time
import copy


# TODO:
# test with F1 score, or per-class accuracy
# compare with cosine scheduler
# implement tqdm, with verbose=False
# clip gradient test


class LogisticRegression(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.linear = nn.Linear(input_size, num_classes)

    def forward(self, x):
        x = x.flatten(start_dim=1)
        return self.linear(x)


def validation_score(model, val_loader) -> float:
    device = next(model.parameters()).device
    predictions = []
    labels = []
    with torch.no_grad():
        for images, batch_labels in val_loader:
            predictions.append(model(images.to(device)).argmax(dim=1).cpu())
            labels.append(batch_labels.cpu())
    return accuracy(torch.cat(predictions), torch.cat(labels))


def classify():
    device = get_device()
    print(f"Device: {device}")

    set_seed(0)
    # Define model
    model = LogisticRegression(input_size=3 * 64**2, num_classes=10).to(device)

    print(f"Number of parameters: {count_parameters(model)}")
    # Define the loss function and optimizer
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.5)

    # Load data
    data = load_coco_dominant10()
    # data["train"]["images"][i].shape = (3, 64, 64)

    mean, std = channel_stats(data["train"]["images"])
    dataset_loaders = image_loaders(data, 64, mean, std)
    print(f"Normalization with mean: {mean}, std: {std} (train set)")

    # Data statistics
    for i, split in enumerate(SPLITS):
        d = dataset_loaders[i]
        labels = d.dataset.labels
        counts = torch.bincount(labels, minlength=10)
        print(f"{split:>10}: Class distribution {counts}")
        print(f"{split:>10}: Number of examples {len(d.dataset)}, number of batches: {len(d)}")

    # Train
    # Output: history = {"train_loss": [], "val_score": [], "seconds": [], "best_epoch": 0}
    loss_fn = lambda model, batch: F.cross_entropy(model(batch[0]), batch[1])
    history = train(model, optimizer, loss_fn,
                    dataset_loaders[SPLITS.index("train")],
                    lambda model: validation_score(model, dataset_loaders[SPLITS.index("validation")]),
                    50, patience=20, device=device, verbose=True)

    print(f"Best epoch: {history['best_epoch']}")
    print(f"Best validation score: {history['val_score'][history['best_epoch'] - 1]:.4f}")

    test_accuracy = validation_score(model, dataset_loaders[SPLITS.index("test")])
    print(f"Test accuracy (for best validation checkpoint): {test_accuracy:.4f}")

    # plot losses
    plt.plot(history["train_loss"], '-b', label='Train')
    plt.plot(history["val_score"], '--r', label='Validation')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.show()


if __name__ == "__main__":
    classify()
