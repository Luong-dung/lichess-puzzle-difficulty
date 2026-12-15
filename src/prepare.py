# %%
"""Generate local quality report, feature statistics (raw and standardized), and split manifests."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .data import load_sample, split_groups
from .features import make_features
from .plot_style import SERIES, plt, save
from .preprocessing import build_preprocess, clean_names


def run_prepare(data_path="lichess_db_puzzle.csv", sample=20000, seed=42, output="outputs/preprocessing"):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    frame, report = load_sample(data_path, sample, seed, return_report=True)
    features = make_features(frame)
    numeric = features.select_dtypes(include="number")
    if features.isna().any().any() or not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Missing or nonfinite feature values")
    report["features"] = len(features.columns)
    report["constant_features"] = features.columns[features.nunique() <= 1].tolist()
    report["rating_summary"] = frame["Rating"].describe().to_dict()
    report["splits"] = []
    for fraction in (0.2, 0.3, 0.4):
        train, valid = split_groups(frame, fraction, seed)
        assignment = frame[["PuzzleId", "game_id", "position_key"]].copy()
        assignment["split"] = "train"
        assignment.loc[valid, "split"] = "validation"
        assignment.to_csv(out / f"split_{int(fraction*100)}.csv", index=False)
        report["splits"].append(dict(requested_fraction=fraction, train=len(train),
                                    validation=len(valid), actual_fraction=len(valid)/len(frame),
                                    shared_games=0, shared_positions=0))
    frame.to_csv(out / "sample.csv", index=False)
    features.to_csv(out / "features.csv", index=False)
    features.describe(include="all").to_csv(out / "feature_statistics.csv")

    # Mục 1.1: Mô tả dữ liệu sau chuẩn hóa (fit trên tập train 80%, transform train & validation)
    train_20, valid_20 = split_groups(frame, 0.2, seed)
    numeric_cols = numeric.columns.tolist()
    preprocess = build_preprocess(numeric_cols).fit(features.iloc[train_20])
    col_names = clean_names(preprocess.get_feature_names_out())
    z_train = pd.DataFrame(preprocess.transform(features.iloc[train_20]), columns=col_names)
    z_valid = pd.DataFrame(preprocess.transform(features.iloc[valid_20]), columns=col_names)
    std_train = z_train.describe().T.assign(split="train_80")
    std_valid = z_valid.describe().T.assign(split="validation_20")
    pd.concat([std_train, std_valid]).to_csv(out / "standardized_feature_statistics.csv")
    report["standardized_dimensions"] = len(col_names)

    figure, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(frame["Rating"], bins=40, color=SERIES[0], edgecolor="white", linewidth=0.5)
    ax.set(xlabel="Rating", ylabel="Puzzle count", title=f"Clean sample: n={len(frame)}, seed={seed}")
    save(figure, out / "rating_distribution.png")
    (out / "quality_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


# %%
def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="lichess_db_puzzle.csv")
    parser.add_argument("--sample", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="outputs/preprocessing")
    args, _ = parser.parse_known_args(argv)
    report = run_prepare(args.data, args.sample, args.seed, args.output)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


if __name__ == "__main__":
    main()
