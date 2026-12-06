"""
Image quality stress test by blurring, darkening, or brightening the ISIC 2018 test images at three levels each, 
scores them with the three saved models, and compares with the original images.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter

# helper function
from eval_utils import (RUNS, SEEDS, SPLITS, eval_transform, load_model, make_loader,
                        per_type_sensitivity, pick_device, predict, safe_auroc, sens_spec)

FIGURES = Path("figures") # folder to save charts in

# the changes and their three levels
CORRUPTIONS = {
    "blur":     [1, 2, 4],
    "darker":   [0.7, 0.5, 0.3],
    "brighter": [1.2, 1.4, 1.6],
}
REVISION_DROP = 0.10 # thesis narrows if sensitivity drops by 10+ points


class Corrupt:
    """Applies one change (blur, darken, brighten) to a PIL image."""

    def __init__(self, kind, value):
        self.kind, self.value = kind, value

    def __call__(self, img):
        if self.kind == "blur":
            return img.filter(ImageFilter.GaussianBlur(radius=self.value)) # apply blur
        if self.kind in ("darker", "brighter"):
            return ImageEnhance.Brightness(img).enhance(self.value) # multiply the brightness
        raise ValueError(f"Unknown corruption: {self.kind}")


def conditions():
    """Returns every condition to test given as (change, level, value)"""
    yield "none", 0, None # the original image
    for kind, values in CORRUPTIONS.items():
        for level, value in enumerate(values, start=1):
            yield kind, level, value


def setting_label(kind, value):
    """Return a readable translation for the given version of an image"""
    if kind == "none":
        return "original"
    return f"radius {value} px" if kind == "blur" else f"brightness x{value}"


def save_preview(test_df):
    """Grid of example test images at every level to check the levels look are still recognizable."""
    FIGURES.mkdir(exist_ok=True) # make folder if doesnt exist yet

    # pick first image of each diagnosis for example
    examples = test_df.groupby("dx").head(1)
    examples = examples[examples["dx"].isin(["mel", "bcc", "nv"])].head(3)

    conds = list(conditions()) # get all image versions in a list

    # make empty grid of small pictures with one column per version
    fig, axes = plt.subplots(len(examples), len(conds), figsize=(1.35 * len(conds), 1.5 * len(examples)))
    axes = np.atleast_2d(axes)
    crop = eval_transform().transforms[:2] # resize to 256 then crop the middle 224x224

    # go through each example image where r is row num
    for r, (_, row) in enumerate(examples.iterrows()):
        base = Image.open(row["path"]).convert("RGB")
        for t in crop:
            base = t(base) # resize and crop image

        # go through each version of the image where c is col num
        for c, (kind, level, value) in enumerate(conds):
            # Use the original for the first column
            img = base if kind == "none" else Corrupt(kind, value)(base)
            ax = axes[r, c] # the picture at this row and column
            ax.imshow(img) # draw the image
            ax.set_xticks([]); ax.set_yticks([]) # hide axis numbers
            if r == 0:
                ax.set_title("original" if kind == "none" else f"{kind} {level}\n({setting_label(kind, value)})", fontsize=7) # put a title above each column
            if c == 0:
                ax.set_ylabel(row["dx"], fontsize=8) # put the diagnosis on each row
    fig.tight_layout()
    out = FIGURES / "corruption_examples.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out}.")


def run(test_df):
    """Score every version of the test images with every model"""
    device = pick_device()
    labels = test_df["label"].to_numpy() # 1 = cancer, 0 = harmless
    dx = test_df["dx"].to_numpy()
    rows = [] # list for each result

    # loop for each model
    for seed in SEEDS:
        model, cutoff = load_model(seed, device) # load the model and its cutoff from the validation set

        # loop for each version to test
        for kind, level, value in conditions():
            extra = None if kind == "none" else Corrupt(kind, value) # the change to make to image
            probs = predict(model, make_loader(test_df, eval_transform(extra)), device) # prepare the images with that change and score every test image
            sens, spec = sens_spec(labels, probs, cutoff) # sensitivity and specificity with the same cutoff from validation

            # save results about this version
            row = {"seed": seed, "corruption": kind, "level": level,
                   "setting": setting_label(kind, value), "cutoff": cutoff,
                   "auroc": safe_auroc(labels, probs), "sensitivity": sens, "specificity": spec,
                   **per_type_sensitivity(dx, probs, cutoff)}
            rows.append(row)

            pd.DataFrame(rows).to_csv(RUNS / "image_quality_results.csv", index=False) # save as we go

            print(f"seed {seed}  {kind:8s} level {level}: AUROC {row['auroc']:.3f} sens {sens:.3f}  spec {spec:.3f}") # show progress
    return pd.DataFrame(rows)


def summarize(results):
    """Average the 3 models for each version and determine how much each result dropped"""
    metrics = ["auroc", "sensitivity", "specificity", "sens_mel", "sens_bcc", "sens_akiec"]

     # put the 3 rows for the same version together, then get the average and standard deviation.
    summary = results.groupby(["corruption", "level", "setting"], sort=False)[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns] # join column names into one
    summary = summary.reset_index() # turn corruption, level, and setting back into normal columns

    # Drop from the original images, in percentage points (negative = worse)
    clean = summary[summary["corruption"] == "none"].iloc[0] # row for the original images
    for m in ["auroc", "sensitivity", "specificity"]:
        summary[f"{m}_change_pts"] = (summary[f"{m}_mean"] - clean[f"{m}_mean"]) * 100
    summary["revision_triggered"] = summary["sensitivity_change_pts"] <= -REVISION_DROP * 100 # true if sensitivity dropped by 10 or more points
    summary.to_csv(RUNS / "image_quality_summary.csv", index=False)

    # print a summary and if any version dropped sensitivity by 10+ points
    print("\nMean across seeds (change from original images in points):")
    for _, r in summary.iterrows():
        flag = "  <- sensitivity dropped 10+ points" if r["revision_triggered"] else ""
        print(f"  {r['corruption']:8s} {r['setting']:16s} AUROC {r['auroc_mean']:.3f}"
              f"sens {r['sensitivity_mean']:.3f} ({r['sensitivity_change_pts']:+.1f})"
              f"spec {r['specificity_mean']:.3f} ({r['specificity_change_pts']:+.1f}){flag}")
    return summary


def plot(summary):
    """Draw the chart with sensitivity (left) and specificity (right) at each level"""
    FIGURES.mkdir(exist_ok=True)
    colors = {"blur": "#2a78d6", "darker": "#eb6834", "brighter": "#1baf7a"} # color and a point shape for each change
    markers = {"blur": "o", "darker": "s", "brighter": "^"}

    clean = summary[summary["corruption"] == "none"].iloc[0] # results on the original images

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#b8c4bd", "axes.linewidth": 0.7})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))

    # draw left chart for sensitivity and right chart for specificity
    for ax, metric, title in [(axes[0], "sensitivity", "Sensitivity (cancers caught)"), (axes[1], "specificity", "Specificity (benign called benign)")]:
        lows, highs = [], [] # lowest and highest points to set the y-axis range
        
        for kind in CORRUPTIONS:
            d = pd.concat([summary[summary["corruption"] == "none"], summary[summary["corruption"] == kind]])
            y = d[f"{metric}_mean"] * 100 # average over 3 models as percentage
            sd = d[f"{metric}_std"].fillna(0) * 100 # disagreement between models (0 if missing)

            # draw the line with points and error bars
            ax.errorbar(d["level"], y, yerr=sd, color=colors[kind], marker=markers[kind], ms=5, w=1.8, capsize=2.5, label=kind)
            lows.append((y - sd).min()); highs.append((y + sd).max())

        # scale y-axis enough to show everything
        low, high = min(lows), max(highs)

        # ensures 10 point drop line fits on the chart
        if metric == "sensitivity":
            low = min(low, (clean["sensitivity_mean"] - REVISION_DROP) * 100)

        ax.set_ylim(max(0, low - 4), min(100, high + 4)) # keep the axis inside 0-100%

        # draw dashed line 10 points below the original sensitivity.
        if metric == "sensitivity":
            limit = (clean["sensitivity_mean"] - REVISION_DROP) * 100
            ax.axhline(limit, color="#606f6b", lw=0.8, ls=(0, (3, 3)))
            ax.text(0.02, limit, " 10-point drop (revision rule)", va="bottom", fontsize=7, color="#606f6b", transform=ax.get_yaxis_transform())

        # titles, axis labels, and light grid
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xticks([0, 1, 2, 3]); ax.set_xticklabels(["original", "mild", "moderate", "strong"])
        ax.set_xlim(-0.2, 3.2)
        ax.set_ylabel("%")
        ax.grid(axis="y", color="#e3e8e5", lw=0.6); ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].legend(frameon=False, fontsize=7.5, loc="lower left") # draw legend
    fig.tight_layout()
    fig.savefig(FIGURES / f"image_quality.pdf", dpi=200)
    print(f"Saved {FIGURES / 'image_quality.pdf'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()

    test_df = pd.read_csv(SPLITS / "test.csv") # test images and their true answers

    if args.preview:
        # only make the example grid
        save_preview(test_df)
        return

    # run full test
    results = run(test_df)
    plot(summarize(results))


if __name__ == "__main__":
    main()