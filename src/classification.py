# %%
"""Chia khoảng điểm Rating theo phân vị kết hợp đối chiếu phân cụm đầu ra và phân loại bằng Gaussian Naive Bayes.
Cung cấp các hàm xử lý nhãn dùng chung cho cả Naive Bayes và Logistic Regression
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline

from .data import split_groups
from .features import make_features
from .models.naive_bayes import build_model as build_nb_model
from .preprocessing import build_preprocess, reduced_dimensions
from .plot_style import MUTED, SERIES, TEXT, plt, save
from .sample_cache import load_frame

# Tính threshold từ tập train và gán nhãn cho y_train
def fit_rating_bins(y_train, n_bins=3):
    if n_bins < 2:
        raise ValueError(f"n_bins phải >= 2")
    # Tính các mốc phân vị
    quantile_steps = [i / n_bins for i in range(1, n_bins)]
    thresholds = y_train.quantile(quantile_steps).tolist()
    # Đảm bảo các ngưỡng không bị trùng nhau
    if len(set(thresholds)) < len(thresholds):
        raise ValueError(
            f"Các ngưỡng thresholds không duy nhất ({thresholds})"
        )
    y_train_binned = apply_rating_bins(y_train, thresholds)
    return thresholds, y_train_binned

# Ánh xạ điểm Rating sang nhãn số nguyên dựa vào các ngưỡng đã học
def apply_rating_bins(y, thresholds):
    # Cắt dữ liệu thành các khoảng
    binned = pd.cut(y, bins=[-np.inf] + list(thresholds) + [np.inf], labels=False, right=True)
    if binned.isna().any():
        raise ValueError("Giá trị Rating bị thiếu")
    return binned.astype("int64")



def evaluate_classification(y_true, y_pred, labels=None):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }

# Vẽ biểu đồ cho ma trận nhầm lẫn
def _plot_confusion_matrix(cm, n_bins, title, path):
    figure, ax = plt.subplots(figsize=(4.5, 3.8))
    image = ax.imshow(cm, cmap="Blues", aspect="auto")
    figure.colorbar(image, ax=ax, label="Số bài")
    ax.grid(False)
    ticks = range(n_bins)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([f"Dự đoán {i}" for i in ticks], rotation=30, ha="right", fontsize=7)
    ax.set_yticklabels([f"Thực tế {i}" for i in ticks], fontsize=7)
    thresh = cm.max() / 2.0
    for i in range(n_bins):
        for j in range(n_bins):
            text_color = "white" if cm[i, j] > thresh else "#1f2937"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color=text_color, fontsize=9, fontweight="medium")
    ax.set(xlabel="Nhãn dự đoán", ylabel="Nhãn thực tế", title=title)
    save(figure, path)

# Xây dựng pipeline
def _build_pipeline(numeric, build_fn, representation="original", seed=42):
    steps = [("preprocess", build_preprocess(numeric))]
    if representation == "pca":
        steps.append(("reduce", PCA(n_components=reduced_dimensions(numeric), random_state=seed)))
    steps.append(("model", build_fn(seed=seed)))
    return Pipeline(steps)


def _build_nb_pipeline(numeric, representation="original", seed=42):
    return _build_pipeline(numeric, build_nb_model, representation, seed)


# Huấn luyện và đánh giá một bộ phân loại bất kỳ trên nhãn khoảng Rating
def run_classification(frame, features, out, build_fn, model_name, prefix, seed=42, n_bins_list=(3, 4)):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    X = features
    y = frame["Rating"]
    numeric = X.select_dtypes(include="number").columns.tolist()

    rows = []
    best_configs = {}

    for fraction in (0.2, 0.3, 0.4):
        train_idx, valid_idx = split_groups(frame, fraction, seed)
        X_train, X_valid = X.iloc[train_idx], X.iloc[valid_idx]
        y_train, y_valid = y.iloc[train_idx], y.iloc[valid_idx]

        for n_bins in n_bins_list:
            labels = list(range(n_bins))
            thresholds, y_train_binned = fit_rating_bins(y_train, n_bins)
            y_valid_binned = apply_rating_bins(y_valid, thresholds)

            for representation in ("original", "pca"):
                pipeline = _build_pipeline(numeric, build_fn, representation, seed)
                pipeline.fit(X_train, y_train_binned)

                for split, X_s, y_s in (
                    ("train", X_train, y_train_binned),
                    ("validation", X_valid, y_valid_binned),
                ):
                    y_pred = pipeline.predict(X_s)
                    metrics = evaluate_classification(y_s, y_pred, labels=labels)
                    rows.append(
                        dict(
                            model=model_name,
                            representation=representation,
                            n_bins=n_bins,
                            validation_fraction=fraction,
                            split=split,
                            n=len(y_s),
                            accuracy=metrics["accuracy"],
                            macro_f1=metrics["macro_f1"],
                        )
                    )

                if fraction == 0.2:
                    cfg_key = f"{prefix}_{representation}_{n_bins}bins"
                    y_pred_valid = pipeline.predict(X_valid)
                    val_metrics = evaluate_classification(y_valid_binned, y_pred_valid, labels=labels)
                    best_configs[cfg_key] = {
                        "representation": representation,
                        "n_bins": n_bins,
                        "n_components": (reduced_dimensions(numeric) if representation == "pca" else None),
                        "validation_fraction": fraction,
                        "thresholds": thresholds,
                        "validation_accuracy": val_metrics["accuracy"],
                        "validation_macro_f1": val_metrics["macro_f1"],
                    }
                    cm = np.array(val_metrics["confusion_matrix"])
                    _plot_confusion_matrix(
                        cm,
                        n_bins,
                        title=f"{model_name} - {representation} - {n_bins} khoảng (val frac=0.2)",
                        path=out / f"{prefix}_confusion_{representation}_{n_bins}bins.png",
                    )
                    print(
                        f"classification {prefix} {representation} {n_bins}bins frac={fraction}"
                        f"  acc={val_metrics['accuracy']:.4f}"
                        f"  f1={val_metrics['macro_f1']:.4f}",
                        flush=True,
                    )

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(out / f"{prefix}_metrics.csv", index=False)

    summary = dict(
        seed=seed,
        n_bins_evaluated=list(n_bins_list),
        best_configs=best_configs,
        validation=metrics_df[metrics_df["split"] == "validation"]
        .round(4)
        .to_dict("records"),
    )
    (out / f"{prefix}_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def analyze_output_clustering_and_bins(y_train, n_bins_list=(3, 4), seed=42, out=None):
    """Mục 1.4(c): đối chiếu phân cụm 1D trên đầu ra Rating (K-Means, GMM) với chia khoảng cân bằng số lượng mẫu."""
    y_arr = np.asarray(y_train, float).reshape(-1, 1)
    y_series = pd.Series(y_arr.ravel())
    rows = []

    figure, axes = plt.subplots(1, len(n_bins_list), figsize=(6.2 * len(n_bins_list), 3.8), sharey=True)
    axes_list = list(np.atleast_1d(axes).flat)

    for ax, n_bins in zip(axes_list, n_bins_list):
        if y_series.nunique() < n_bins:
            continue
        # 1. Phân vị cân bằng số mẫu
        q_thresh, q_labels = fit_rating_bins(y_series, n_bins)
        q_counts = q_labels.value_counts().sort_index().tolist()

        # 2. K-Means 1D trên Rating train
        km = KMeans(n_clusters=n_bins, n_init=10, random_state=seed).fit(y_arr)
        km_centers = np.sort(km.cluster_centers_.ravel())
        km_thresh = [float((km_centers[i] + km_centers[i + 1]) / 2.0) for i in range(n_bins - 1)]
        km_counts = apply_rating_bins(y_series, km_thresh).value_counts().reindex(range(n_bins), fill_value=0).tolist()

        # 3. GMM 1D trên Rating train
        gmm = GaussianMixture(n_components=n_bins, n_init=5, random_state=seed).fit(y_arr)
        gmm_centers = np.sort(gmm.means_.ravel())
        gmm_thresh = [float((gmm_centers[i] + gmm_centers[i + 1]) / 2.0) for i in range(n_bins - 1)]
        gmm_counts = apply_rating_bins(y_series, gmm_thresh).value_counts().reindex(range(n_bins), fill_value=0).tolist()

        for method, thresh, counts in (
            ("quantile_balanced", q_thresh, q_counts),
            ("kmeans_1d", km_thresh, km_counts),
            ("gmm_1d", gmm_thresh, gmm_counts),
        ):
            total = max(1, sum(counts))
            shares = [round(c / total, 4) for c in counts]
            rows.append(dict(
                n_bins=n_bins,
                method=method,
                thresholds=json.dumps([round(t, 2) for t in thresh]),
                counts=json.dumps(counts),
                shares=json.dumps(shares),
                min_to_max_ratio=round(min(counts) / max(1, max(counts)), 4),
            ))

        ax.hist(y_arr.ravel(), bins=40, color=SERIES[0], alpha=0.45, edgecolor="white", linewidth=0.4)
        for idx_t, t in enumerate(q_thresh):
            ax.axvline(t, color=SERIES[1], linewidth=1.8, linestyle="-",
                       label="Ngưỡng cân bằng mẫu (chọn)" if idx_t == 0 else None)
        for idx_t, t in enumerate(km_thresh):
            ax.axvline(t, color=TEXT, linewidth=1.3, linestyle="--",
                       label="Ranh giới K-Means 1D" if idx_t == 0 else None)
        for idx_t, t in enumerate(gmm_thresh):
            ax.axvline(t, color=SERIES[2], linewidth=1.3, linestyle=":",
                       label="Ranh giới GMM 1D" if idx_t == 0 else None)
        ax.set(xlabel="Rating (train)", title=f"Chia {n_bins} khoảng Rating")
        ax.legend(loc="upper right", fontsize=7)

    axes_list[0].set_ylabel("Số bài")
    figure.suptitle("Đối chiếu phân cụm 1D đầu ra và ngưỡng chia khoảng cân bằng mẫu (train 80%)", color=TEXT, fontsize=11)
    df = pd.DataFrame(rows)
    if out is not None:
        out = Path(out)
        df.to_csv(out / "rating_binning_analysis.csv", index=False)
        save(figure, out / "rating_binning_clustering.png")
    else:
        plt.close(figure)
    return df


# Naive Bayes
def run_classification_nb(frame, features, out, seed=42, n_bins_list=(3, 4)):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    train_20, _ = split_groups(frame, 0.2, seed)
    binning_df = analyze_output_clustering_and_bins(
        frame["Rating"].iloc[train_20], n_bins_list=n_bins_list, seed=seed, out=out
    )
    summary = run_classification(frame, features, out, build_nb_model, "naive_bayes", "nb", seed, n_bins_list)
    summary["rating_binning_comparison"] = binning_df.to_dict("records")
    (out / "nb_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


# Logistic Regression
def run_classification_logistic(frame, features, out, seed=42, n_bins_list=(3, 4)):
    from .models.logistic_regression import build_model as build_lr_model
    return run_classification(frame, features, out, build_lr_model, "logistic_regression", "lr", seed, n_bins_list)


# %%
def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="Phân loại độ khó bài cờ vua bằng Naive Bayes."
    )
    parser.add_argument("--data", default="lichess_db_puzzle.csv")
    parser.add_argument("--cache", default="outputs/features_v2/sample.csv")
    parser.add_argument("--sample", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="outputs/classification")
    parser.add_argument("--model", choices=["nb", "logistic", "both"], default="nb")
    args, _ = parser.parse_known_args(argv)

    frame = load_frame(args.data, args.cache, args.sample, args.seed)
    features = make_features(frame)
    summary = {}
    if args.model in ("nb", "both"):
        summary["nb"] = run_classification_nb(frame, features, Path(args.output), seed=args.seed)
    if args.model in ("logistic", "both"):
        summary["logistic"] = run_classification_logistic(frame, features, Path(args.output), seed=args.seed)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    main()