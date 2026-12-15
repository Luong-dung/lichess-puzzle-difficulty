"""Shared evaluation metrics, residual-vs-input analysis, and clustering quantitative metrics."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)
from .plot_style import MUTED, SEQUENTIAL, SERIES, TEXT, plt, save


def regression_metrics(y_true, prediction):
    return {"mae": mean_absolute_error(y_true, prediction),
            "rmse": float(np.sqrt(mean_squared_error(y_true, prediction))),
            "r2": r2_score(y_true, prediction)}


def _encode_inputs_numeric(X):
    """Convert raw feature frame (including turn w/b) into numeric columns."""
    frame = X.copy()
    if "turn" in frame.columns:
        frame["turn_w"] = (frame["turn"] == "w").astype(float)
        frame = frame.drop(columns=["turn"])
    return frame.select_dtypes(include="number")


def _safe_corr(x, y):
    x_arr, y_arr = np.asarray(x, float), np.asarray(y, float)
    if np.std(x_arr) < 1e-12 or np.std(y_arr) < 1e-12:
        return 0.0, 1.0, 0.0, 1.0
    pr, pp = stats.pearsonr(x_arr, y_arr)
    sr, sp = stats.spearmanr(x_arr, y_arr)
    return (0.0 if np.isnan(pr) else float(pr),
            1.0 if np.isnan(pp) else float(pp),
            0.0 if np.isnan(sr) else float(sr),
            1.0 if np.isnan(sp) else float(sp))


def residual_vs_inputs_analysis(X_valid, y_true, y_pred, out_csv, out_png, model_name):
    """Evaluate and plot correlation between residuals (y_true - y_pred) and input features.

    Supports requirement 1.4(b): checking whether residuals remain correlated with
    individual inputs (linearly via Pearson r or nonlinearly via Spearman rho / binned mean).
    """
    y_true_arr = np.asarray(y_true, float)
    y_pred_arr = np.asarray(y_pred, float)
    residual = y_true_arr - y_pred_arr
    numeric_X = _encode_inputs_numeric(X_valid)

    rows = []
    for col in numeric_X.columns:
        vals = numeric_X[col].to_numpy(float)
        pr, pp, sr, sp = _safe_corr(vals, residual)
        # Binned mean residual spread captures nonlinear dependence even when Pearson r ~ 0.
        try:
            if pd.Series(vals).nunique() <= 8:
                groups = pd.Series(residual).groupby(vals)
            else:
                bins = pd.qcut(vals, 8, duplicates="drop")
                groups = pd.Series(residual).groupby(bins, observed=True)
            bin_means = groups.mean()
            bin_spread = float(bin_means.max() - bin_means.min()) if len(bin_means) > 1 else 0.0
        except Exception:
            bin_spread = 0.0
        rows.append(dict(
            feature=col,
            pearson_r=pr,
            pearson_p=pp,
            spearman_rho=sr,
            spearman_p=sp,
            abs_max_corr=max(abs(pr), abs(sr)),
            binned_mean_spread=bin_spread,
        ))
    corr_df = pd.DataFrame(rows).sort_values("abs_max_corr", ascending=False).reset_index(drop=True)
    corr_df.to_csv(out_csv, index=False)

    # Plot top 6 features (prioritizing strongest residual association or key tactical inputs).
    top_feats = corr_df["feature"].head(6).tolist()
    n_plots = len(top_feats)
    cols = 3
    rows_n = max(1, int(np.ceil(n_plots / cols)))
    figure, axes = plt.subplots(rows_n, cols, figsize=(13, 3.6 * rows_n), sharey=True)
    axes_flat = list(np.atleast_1d(axes).flat)

    for ax, feat in zip(axes_flat, top_feats):
        x_vals = numeric_X[feat].to_numpy(float)
        row_stat = corr_df.loc[corr_df["feature"] == feat].iloc[0]
        if pd.Series(x_vals).nunique() <= 8:
            summary = pd.DataFrame({"x": x_vals, "res": residual}).groupby("x")["res"].agg(["mean", "sem", "count"])
            ax.errorbar(summary.index, summary["mean"], yerr=summary["sem"].fillna(0),
                        fmt="o-", color=SERIES[1], capsize=3, label="TB ± SE")
        else:
            x_clip = np.clip(x_vals, np.quantile(x_vals, 0.01), np.quantile(x_vals, 0.99))
            ax.hexbin(x_clip, residual, gridsize=22, cmap=SEQUENTIAL, mincnt=1, bins="log", linewidths=0)
            bins = pd.qcut(x_vals, min(10, pd.Series(x_vals).nunique()), duplicates="drop")
            summary = pd.DataFrame({"bin": bins, "x": x_vals, "res": residual}).groupby("bin", observed=True).agg(
                x_mid=("x", "mean"), res_mean=("res", "mean"))
            ax.plot(summary["x_mid"], summary["res_mean"], "o-", color=SERIES[1], markersize=4, label="TB theo nhóm")
        ax.axhline(0, color=MUTED, linewidth=0.9, linestyle="--")
        ax.set_title(f"{feat}\nr={row_stat['pearson_r']:+.3f}, ρ={row_stat['spearman_rho']:+.3f}", fontsize=9)
        ax.set_xlabel(feat)
    for ax in axes_flat[:rows_n * cols:cols]:
        ax.set_ylabel("Phần dư (thực tế − dự đoán)")
    for ax in axes_flat[n_plots:]:
        ax.set_visible(False)
    figure.suptitle(f"{model_name}: tương quan phần dư với các đặc trưng đầu vào (validation)", color=TEXT, fontsize=11)
    save(figure, out_png)
    return corr_df


def clustering_quantitative_metrics(X_scaled, cluster_labels, rating, seed=42, max_silhouette=5000):
    """Compute quantitative input-space and output-space clustering metrics."""
    X_arr = np.asarray(X_scaled, float)
    labels = np.asarray(cluster_labels, int)
    rating_arr = np.asarray(rating, float)
    unique_clusters = np.unique(labels)

    if len(unique_clusters) < 2:
        return dict(
            silhouette=float("nan"), davies_bouldin=float("nan"), calinski_harabasz=float("nan"),
            eta2_rating=0.0, anova_f=float("nan"), anova_p=float("nan"),
            kruskal_h=float("nan"), kruskal_p=float("nan"),
        )

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X_arr), size=max_silhouette, replace=False) if len(X_arr) > max_silhouette else np.arange(len(X_arr))
    sil = float(silhouette_score(X_arr[idx], labels[idx])) if len(np.unique(labels[idx])) >= 2 else float("nan")
    db = float(davies_bouldin_score(X_arr, labels))
    ch = float(calinski_harabasz_score(X_arr, labels))

    rating_s = pd.Series(rating_arr)
    means = rating_s.groupby(labels).transform("mean")
    total_ss = float(((rating_s - rating_s.mean()) ** 2).sum())
    eta2 = float(((means - rating_s.mean()) ** 2).sum() / total_ss) if total_ss > 0 else float("nan")

    groups = [rating_arr[labels == c] for c in unique_clusters if (labels == c).sum() > 0]
    if len(groups) >= 2:
        f_stat, f_p = stats.f_oneway(*groups)
        kw_h, kw_p = stats.kruskal(*groups)
    else:
        f_stat, f_p, kw_h, kw_p = float("nan"), float("nan"), float("nan"), float("nan")

    return dict(
        silhouette=round(sil, 4),
        davies_bouldin=round(db, 4),
        calinski_harabasz=round(ch, 2),
        eta2_rating=round(eta2, 4),
        anova_f=round(float(f_stat), 4),
        anova_p=float(f_p),
        kruskal_h=round(float(kw_h), 4),
        kruskal_p=float(kw_p),
    )
