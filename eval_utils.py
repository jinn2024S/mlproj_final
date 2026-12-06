"""
Shared helpers for the evaluation scripts
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader
from torchvision import models, transforms
from lesion_dataset import LesionDataset

RUNS = Path("runs") # runs/seed1, seed2, seed3
SPLITS = Path("splits") # test.csv
SEEDS = [1, 2, 3]
BATCH_SIZE = 32
NUM_WORKERS = 4
IMAGE_SIZE = 224 # images are 224x224 pixels
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
MALIGNANT_TYPES = ["mel", "bcc", "akiec"] # three cancer types in HAM10000
TARGET_SPECIFICITY = 0.78 # human readers' specificity from Tschandl et al. (2019)


def eval_transform(extra=None):
    """
    resize the image, crop the center to 224x224 pixels, convert to numbers, and scale the numbers the way ResNet-50 expects.
    Use extra for optional change to the image like blurring or darkening
    """
    steps = [transforms.Resize(256), transforms.CenterCrop(IMAGE_SIZE)]
    if extra is not None:
        steps.append(extra)
    steps += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(steps)


def make_loader(df, transform):
    """Make a loader that feeds the images in df to the model 32 at a time and keeps the images in the same order as the rows of df"""
    return DataLoader(LesionDataset(df, transform), batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model(seed, device):
    """Load one of the trained models. Returns (model, cutoff chosen on validation)."""
    checkpoint = torch.load(RUNS / f"seed{seed}" / "best_model.pt", map_location="cpu") # open saved file
    model = models.resnet50(weights=None) # empty ResNet-50
    model.fc = nn.Linear(model.fc.in_features, 1) # 1-output last layer 
    model.load_state_dict(checkpoint["model"]) # fill in trained weights
    model.to(device)
    model.eval()
    return model, float(checkpoint["cutoff"]) # cutoff chosen on validation


def predict(model, loader, device):
    """Scores every image in the loader. Return the probabilities."""
    model.eval()
    all_probs = []

    with torch.no_grad():
        for images, _ in loader:
            outputs = model(images.to(device)).squeeze(1)
            all_probs.append(torch.sigmoid(outputs).cpu())
            
    return torch.cat(all_probs).numpy()


def sens_spec(labels, probs, cutoff):
    """
    Sensitivity and specificity when scores at or above the cutoff are called malignant. 
    Return a value between 0 and 1 for each. NaN if group has no malignant or benign images.
    """
    predicted_malignant = probs >= cutoff
    is_malignant = labels == 1
    is_benign = labels == 0
    sensitivity = (predicted_malignant & is_malignant).sum() / is_malignant.sum() if is_malignant.any() else np.nan
    specificity = (~predicted_malignant & is_benign).sum() / is_benign.sum() if is_malignant.any() else np.nan
    return float(sensitivity), float(specificity)


def safe_auroc(labels, probs):
    """Returns AUROC or NaN if only one class is present."""
    return float(roc_auc_score(labels, probs)) if len(np.unique(labels)) == 2 else np.nan


def matched_sensitivity(labels, probs, target=TARGET_SPECIFICITY):
    """Sensitivity at the lowest cutoff that keeps specificity >= target."""
    fpr, tpr, _ = roc_curve(labels, probs)
    i = np.where(1 - fpr >= target)[0][-1]
    return float(tpr[i])


def per_type_sensitivity(dx, probs, cutoff, types=MALIGNANT_TYPES):
    """For each cancer type, return the fraction of those lesions flagged as malignant."""
    out = {}
    for t in types:
        mask = (dx == t)
        out[f"sens_{t}"] = float((probs[mask] >= cutoff).mean()) if mask.any() else np.nan
    return out


def bootstrap_ci(labels, probs, cutoff, n_boot=1000, seed=42, with_matched=False):
    """
    95% confidence intervals from resampling the images with replacement.
    Returns dictionary {"specificity": (low, high), ...}
    """
    rng = np.random.default_rng(seed) # random number gen from a fixed seed

    # check labels and probs are numpy arrays
    labels = np.asarray(labels)
    probs = np.asarray(probs)
    n = len(labels) # number of test images

    # empty list for each result with each holding 1000 values
    results = {"auroc": [], "sensitivity": [], "specificity": []}
    if with_matched:
        results["matched_sensitivity"] = []

    # loop 1000 times
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n) # pick n rows with repeats allowed
        l, p = labels[idx], probs[idx] # get the true answer and probability of the picked images

        if len(np.unique(l)) < 2: # skip set if it doesn't have both classes (1 = cancer and 0 = harmless)
            continue

        # score the set and save them to the list
        s, sp = sens_spec(l, p, cutoff)
        results["auroc"].append(roc_auc_score(l, p))
        results["sensitivity"].append(s)
        results["specificity"].append(sp)
        if with_matched:
            results["matched_sensitivity"].append(matched_sensitivity(l, p)) # cutoff is repicked

    # Turn each list of 1000 values into a range then finds the values that are 2.5% below and above to get middle 95% 
    return {k: tuple(np.percentile(v, [2.5, 97.5])) for k, v in results.items()}


def bootstrap_difference(labels_a, probs_a, labels_b, probs_b, cutoff, n_boot=1000, seed=42):
    """
    95% interval for (sensitivity of group A) - (sensitivity of group B) at a fixed cutoff.
    Returns the gap and its range as (low, high)
    """
    rng = np.random.default_rng(seed) # random number gen from a fixed seed

    # Keep only malignant images and mark as True if model score >= cutoff, false otherwise
    # True = model caught, false = model missed
    pos_a = np.asarray(probs_a)[np.asarray(labels_a) == 1] >= cutoff
    pos_b = np.asarray(probs_b)[np.asarray(labels_b) == 1] >= cutoff

    diffs = [] # holds gaps from each resampled pair of groups

    # loop 1000 times
    for _ in range(n_boot):
        # make random subset with repeats allowed and take mean to get the sensitivity
        a = rng.choice(pos_a, size=len(pos_a), replace=True).mean()
        b = rng.choice(pos_b, size=len(pos_b), replace=True).mean()
        diffs.append(a - b)

    # the gap with the middle 95% of the 1,000 resampled gaps
    return float(pos_a.mean() - pos_b.mean()), tuple(np.percentile(diffs, [2.5, 97.5]))