"""
Scores the Fitzpatrick17k images with the three saved models and compares lighter (types I-II) with darker (types V-VI) skin.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# helper functions
from eval_utils import (RUNS, SEEDS, SPLITS, bootstrap_ci, bootstrap_difference, eval_transform,
                        load_model, make_loader, pick_device, predict, safe_auroc, sens_spec)

FIGURES = Path("figures")
GROUPS = ["I-II", "III-IV", "V-VI"]
REVISION_DROP = 0.10 # thesis narrows if sensitivity drops by 10+ points on darker skin
MIN_COUNT = 20 # mininmum malignant or benign images to report sensitivity or specificity


def score_all(fitz):
    """Score every Fitzpatrick17k image once per seed and save the scores."""
    device = pick_device()
    loader = make_loader(fitz, eval_transform()) # feed the photos in without changes
    cutoffs = {} # holds each model's cutoff

    for seed in SEEDS:
        out = RUNS / f"seed{seed}" / "fitzpatrick_predictions.csv"
        model, cutoffs[seed] = load_model(seed, device) # load the model

        # skip if model's scores already saved
        if out.exists():
            print(f"seed {seed}: using saved predictions ({out})")
            continue

        probs = predict(model, loader, device) # score every photo
        # save table of the photo info and each photo's score.
        preds = fitz[["image_id", "diagnosis", "dx", "ham_matched", "label", "skin_group"]].copy()
        preds["prob_malignant"] = probs
        preds.to_csv(out, index=False)
        print(f"seed {seed}: scored {len(preds)} images")
    return cutoffs


def evaluate(cutoffs):
    """Determine results for every model, photo set, and skin group."""
    rows, gaps = [], [] # holds results

    for seed in SEEDS:
        preds = pd.read_csv(RUNS / f"seed{seed}" / "fitzpatrick_predictions.csv") # read scores saved by score_all
        cutoff = cutoffs[seed] # this model's cutoff from the validation set

        # loop once for all photos and once for HAM10000 matched diagnoses
        for subset, part in [("all", preds), ("matched", preds[preds["ham_matched"]])]:
            # loop for each skin group and all groups together
            for group in GROUPS + ["all groups"]:
                # keep the photos in this skin group
                g = part if group == "all groups" else part[part["skin_group"] == group]
                labels, probs = g["label"].to_numpy(), g["prob_malignant"].to_numpy()

                n_mal, n_ben = int(labels.sum()), int((labels == 0).sum()) # count the malignant and benign lesions in this group

                # results at the fixed cutoff and their 95% ranges from bootstrapping
                sens, spec = sens_spec(labels, probs, cutoff)
                ci = bootstrap_ci(labels, probs, cutoff)

                # save this group information as one row
                row = {"seed": seed, "subset": subset, "skin_group": group,
                       "n": len(g), "n_malignant": n_mal, "n_benign": n_ben,
                       "auroc": safe_auroc(labels, probs), "sensitivity": sens, "specificity": spec,
                       "sens_ci_low": ci["sensitivity"][0], "sens_ci_high": ci["sensitivity"][1],
                       "spec_ci_low": ci["specificity"][0], "spec_ci_high": ci["specificity"][1],
                       "auroc_ci_low": ci["auroc"][0], "auroc_ci_high": ci["auroc"][1]}
                
                # if a group has too few photos of one kind then leave the number blank
                if n_mal < MIN_COUNT:
                    row.update(sensitivity=np.nan, sens_ci_low=np.nan, sens_ci_high=np.nan)
                if n_ben < MIN_COUNT:
                    row.update(specificity=np.nan, spec_ci_low=np.nan, spec_ci_high=np.nan)
                if min(n_mal, n_ben) < MIN_COUNT:
                    row.update(auroc=np.nan, auroc_ci_low=np.nan, auroc_ci_high=np.nan)
                rows.append(row)

            # light (I-II) minus dark (V-VI) sensitivity with a 95% interval
            light, dark = part[part["skin_group"] == "I-II"], part[part["skin_group"] == "V-VI"]
            diff, (lo, hi) = bootstrap_difference(light["label"], light["prob_malignant"],
                                                  dark["label"], dark["prob_malignant"], cutoff)
            gaps.append({"seed": seed, "subset": subset, "sens_gap_light_minus_dark": diff,
                         "ci_low": lo, "ci_high": hi})
        print(f"seed {seed} evaluated")
    return pd.DataFrame(rows), pd.DataFrame(gaps)


def summarize(results, gaps):
    """Save the tables, average the 3 models, and print the results."""
    # save full results for every model
    results.to_csv(RUNS / "fitzpatrick_results.csv", index=False)
    gaps.to_csv(RUNS / "fitzpatrick_gap.csv", index=False)

    # average the 3 models for each photo set and skin group
    cols = ["n", "n_malignant", "n_benign", "auroc", "sensitivity", "specificity",
            "sens_ci_low", "sens_ci_high", "spec_ci_low", "spec_ci_high"]
    summary = results.groupby(["subset", "skin_group"], sort=False)[cols].mean()
    summary["sensitivity_sd"] = results.groupby(["subset", "skin_group"], sort=False)["sensitivity"].std() # standard deviation
    # covert subset and skin_group back into normal columns and save
    summary = summary.reset_index()
    summary.to_csv(RUNS / "fitzpatrick_summary.csv", index=False)

    # print results for each image set
    for subset in ["all", "matched"]:
        print(f"\n{'All benign/malignant' if subset == 'all' else 'HAM10000 matched diagnoses'} (mean of 3 seeds; 95% CI over images):")

        # helper function that writes a result with its range ("0.856 (0.810-0.900)") or "too few images" if the result was blanked out
        def fmt(est, lo, hi):
            return "too few images" if pd.isna(est) else f"{est:.3f} ({lo:.3f}-{hi:.3f})"

        # print one line for each skin group
        for _, r in summary[summary["subset"] == subset].iterrows():
            auroc = "too few" if pd.isna(r["auroc"]) else f"{r['auroc']:.3f}"
            print(f"  {r['skin_group']:10s} n={int(r['n']):5d} ({int(r['n_malignant'])} malignant, "
                  f"{int(r['n_benign'])} benign)  AUROC {auroc}  "
                  f"sens {fmt(r['sensitivity'], r['sens_ci_low'], r['sens_ci_high'])}  "
                  f"spec {fmt(r['specificity'], r['spec_ci_low'], r['spec_ci_high'])}")

        # sensitivity gap averaged over the 3 models
        g = gaps[gaps["subset"] == subset][["sens_gap_light_minus_dark", "ci_low", "ci_high"]].mean()
        # check if gap broke 10 point rule
        verdict = ("10+ point drop on darker skin -> revision rule triggered"
                   if g["sens_gap_light_minus_dark"] >= REVISION_DROP else "below the 10 point revision threshold")
        excludes_zero = g["ci_low"] > 0 or g["ci_high"] < 0 # check if range leaves out 0, if it includes 0 gap may be chance

        print(f"  Sensitivity gap, I-II minus V-VI: {g['sens_gap_light_minus_dark'] * 100:+.1f} points "
              f"(95% CI {g['ci_low'] * 100:+.1f} to {g['ci_high'] * 100:+.1f}); {verdict}; "
              f"{'interval excludes 0' if excludes_zero else 'interval includes 0, so the gap may be chance'}")
    return summary


def plot(summary):
    """Draw the chart with sensitivity (left) and specificity (right) for each skin group"""
    FIGURES.mkdir(exist_ok=True)

    # color, point shape, and legend name for each photo set
    colors = {"all": "#2a78d6", "matched": "#eb6834"}
    markers = {"all": "o", "matched": "s"}
    labels = {"all": "All benign/malignant", "matched": "HAM10000-matched diagnoses"}


    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#b8c4bd", "axes.linewidth": 0.7})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=False)
    x = np.arange(len(GROUPS))

    # draw left chart for sensitivity and right chart for specificity
    for ax, metric, title in [(axes[0], "sensitivity", "Sensitivity (cancers caught)"), (axes[1], "specificity", "Specificity (benign called benign)")]:
        short = "sens" if metric == "sensitivity" else "spec" # start of the range column names

        for k, subset in enumerate(["all", "matched"]): # 0 = "all", 1 = "matched"
            d = summary[(summary["subset"] == subset) & summary["skin_group"].isin(GROUPS)].set_index("skin_group").loc[GROUPS] # rows for this photo set with one per skin group
            y = d[metric] * 100
            err = np.vstack([y - d[f"{short}_ci_low"] * 100, d[f"{short}_ci_high"] * 100 - y])
            ax.errorbar(x + (k - 0.5) * 0.18, y, yerr=err, fmt=markers[subset], ms=6, color=colors[subset], capsize=3, lw=1.4, label=labels[subset])

        # label x-axis with the skin groups
        ax.set_xticks(x)
        ax.set_xticklabels([f"{g}\n" + ("lighter" if g == "I-II" else "darker" if g == "V-VI" else "") for g in GROUPS])
        # title, axis label, and light grid
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_ylabel("%")
        ax.grid(axis="y", color="#e3e8e5", lw=0.6); ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower left") # draw legend
    # add footnote
    fig.text(0.01, 0.01, "Fitzpatrick skin type group. Points: mean of 3 models; lines: 95% CI over images.", fontsize=7, color="#606f6b")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    
    fig.savefig(FIGURES / f"fitzpatrick.pdf", dpi=200)
    print(f"\nSaved {FIGURES / 'fitzpatrick.pdf'}")


def main():
    fitz = pd.read_csv(SPLITS / "fitzpatrick.csv")

    cutoffs = score_all(fitz) # score every photo with each model
    results, gaps = evaluate(cutoffs) # determine results for each skin group
    plot(summarize(results, gaps)) # average the models then print and draw the chart


if __name__ == "__main__":
    main()