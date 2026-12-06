"""
95% confidence intervals for the clean test set results from runs/seed/test_predictions.csv files.
"""
import pandas as pd
import torch

# helper functions
from eval_utils import RUNS, SEEDS, bootstrap_ci, matched_sensitivity, safe_auroc, sens_spec


def saved_cutoff(seed):
    """Get the cutoff chosen on validation for this seed"""
    checkpoint = torch.load(RUNS / f"seed{seed}" / "best_model.pt", map_location="cpu") # open saved model file
    return float(checkpoint["cutoff"]) # get the cutoff


def main():
    rows = [] # list to hold each result (seed, metric, value, range)

    # do for each of the three seeds
    for seed in SEEDS:
        preds = pd.read_csv(RUNS / f"seed{seed}" / "test_predictions.csv")
        labels = preds["label"].to_numpy()
        probs = preds["prob_malignant"].to_numpy()
        cutoff = saved_cutoff(seed)

        # get auroc, sensitivity, specificity, and matched sensitivity
        sens, spec = sens_spec(labels, probs, cutoff)
        estimates = {"auroc": safe_auroc(labels, probs), "sensitivity": sens, "specificity": spec, "matched_sensitivity": matched_sensitivity(labels, probs)}
        
        # perform bootstrap confidence interval
        ci = bootstrap_ci(labels, probs, cutoff, with_matched=True)

        # put every result and its range in one row
        for metric, value in estimates.items():
            low, high = ci[metric]
            rows.append({"seed": seed, "metric": metric, "estimate": value, "ci_low": low, "ci_high": high})
        print(f"seed {seed} done")

    # convert list of rows to table
    results = pd.DataFrame(rows)
    results.to_csv(RUNS / "bootstrap_ci.csv", index=False)

    # average seeds together getting mean estimate and mean interval bounds
    summary = results.groupby("metric")[["estimate", "ci_low", "ci_high"]].mean()
    order = ["auroc", "sensitivity", "specificity", "matched_sensitivity"]
    names = {"auroc": "AUROC", "sensitivity": "Sensitivity (fixed cutoff)", "specificity": "Specificity (fixed cutoff)", "matched_sensitivity": "Sensitivity at readers' 78% specificity"}
    print("\n95% confidence intervals over test images (averaged across seeds):")
    for m in order:
        r = summary.loc[m]
        print(f"    {names[m]:40s} {r['estimate']:.3f} (95% CI {r['ci_low']:.3f}-{r['ci_high']:.3f})")

if __name__ == "__main__":
    main()