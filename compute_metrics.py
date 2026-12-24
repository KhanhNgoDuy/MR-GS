import os
import json
import glob
import numpy as np
import argparse

def collect_metrics(exp_name, base_dir="output*"):
    """
    Collect metrics for a given experiment (ignoring run index -v1, -v2, -v3).
    """
    # Match all quantitative.json files under base_dir/**/evaluation/
    files = glob.glob(os.path.join(base_dir, "**", "evaluation", "quantitative.json"),
                      recursive=True)

    runs = []
    for f in files:
        exp_dir = os.path.dirname(os.path.dirname(f))  # go up two levels
        exp_base = os.path.basename(exp_dir)           # e.g. lwp-projection_dim-64-lambda_ray_jittering-0.0-v1

        # Remove run suffix (-v1, -v2, -v3)
        if exp_base.endswith(("-v1", "-v2", "-v3")):
            exp_group = exp_base.rsplit("-", 1)[0]
        else:
            exp_group = exp_base

        # Only collect if it matches requested experiment
        if exp_group != exp_name:
            continue

        with open(f, "r") as jf:
            data = json.load(jf)

        avg_metrics = {k: v for k, v in data.items() if k.startswith("avg_")}
        runs.append(avg_metrics)

    if not runs:
        raise ValueError(f"No runs found for experiment: {exp_name} in {base_dir}")

    # Compute mean across runs
    keys = runs[0].keys()
    mean_metrics = {k: float(np.mean([r[k] for r in runs])) for k in keys}

    return mean_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", help="Experiment name (without -v1, -v2, ...)")
    parser.add_argument("--base_dir", default="output*",
                        help="Base directory for searching (will recurse inside)")
    args = parser.parse_args()

    results = collect_metrics(args.experiment, args.base_dir)

    print(f"=== Mean metrics for {args.experiment} ===")
    for k, v in results.items():
        print(f"{k}: {v:.4f}")
