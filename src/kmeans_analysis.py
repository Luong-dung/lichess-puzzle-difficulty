# %%
"""Thành viên 2: K-Means trên đặc trưng chuẩn hóa (fit trên train), đối chiếu Rating.

Chạy:  python -m src.kmeans_analysis            (tự chọn k theo silhouette)
       python -m src.kmeans_analysis --k 4      (chọn k cố định)
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from .classification import apply_rating_bins, fit_rating_bins
from .data import split_groups
from .evaluation import clustering_quantitative_metrics
from .features import make_features
from .plot_style import plt, save
from .sample_cache import load_frame


def run_kmeans(frame, features, out, seed=42, validation=0.2, k_max=10, k=None, silhouette_sample=5000):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    X = pd.get_dummies(features, columns=["turn"], dtype=float)
    train, valid = split_groups(frame, validation, seed)
    X = X.loc[:, X.iloc[train].nunique() > 1]  # cột hằng xác định trên train
    scaler = StandardScaler().fit(X.iloc[train])
    Z_train, Z_valid = scaler.transform(X.iloc[train]), scaler.transform(X.iloc[valid])
    rating_train, rating_valid = frame["Rating"].iloc[train], frame["Rating"].iloc[valid]
    print(f"{X.shape[1]} đặc trưng; train {len(train)}, validation {len(valid)}", flush=True)

    rows = []
    for cand_k in range(2, k_max + 1):
        km = KMeans(n_clusters=cand_k, n_init=10, random_state=seed).fit(Z_train)
        sil = silhouette_score(Z_train, km.labels_, sample_size=min(silhouette_sample, len(train)),
                               random_state=seed)
        rows.append(dict(k=cand_k, inertia=km.inertia_, silhouette=sil))
        print(f"k={cand_k} inertia={km.inertia_:.0f} silhouette={sil:.3f}", flush=True)
    scores = pd.DataFrame(rows)
    scores.to_csv(out / "kmeans_scores.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(scores.k, scores.inertia, "o-")
    axes[0].set(xlabel="k", ylabel="Inertia", title="Elbow")
    axes[1].plot(scores.k, scores.silhouette, "o-")
    axes[1].set(xlabel="k", ylabel="Silhouette", title="Silhouette")
    save(fig, out / "kmeans_elbow_silhouette.png")

    chosen_k = k or int(scores.loc[scores.silhouette.idxmax(), "k"])
    if chosen_k not in set(scores.k):  # --k nằm ngoài khoảng đã quét
        km = KMeans(n_clusters=chosen_k, n_init=10, random_state=seed).fit(Z_train)
        sil = silhouette_score(Z_train, km.labels_, sample_size=min(silhouette_sample, len(train)),
                               random_state=seed)
        scores = pd.concat([scores, pd.DataFrame([dict(k=chosen_k, inertia=km.inertia_, silhouette=sil)])],
                           ignore_index=True)
    km = KMeans(n_clusters=chosen_k, n_init=10, random_state=seed).fit(Z_train)
    label_train, label_valid = km.labels_, km.predict(Z_valid)
    # Nhãn cho toàn bộ mẫu để clustering_gmm (thành viên 3) so sánh GMM với K-Means.
    labels = pd.DataFrame({"PuzzleId": frame["PuzzleId"].to_numpy(), "split": "train", "kmeans_cluster": -1})
    labels.loc[train, "kmeans_cluster"] = label_train
    labels.loc[valid, "split"] = "validation"
    labels.loc[valid, "kmeans_cluster"] = label_valid
    labels.to_csv(out / "kmeans_labels.csv", index=False, encoding="utf-8")

    def rating_by_cluster(lbls, rating):
        return rating.groupby(lbls).agg(["count", "mean", "std", "median"]).rename_axis("cluster")
    stats = pd.concat({"train": rating_by_cluster(label_train, rating_train),
                       "validation": rating_by_cluster(label_valid, rating_valid)}, names=["split"])
    stats.to_csv(out / f"kmeans_k{chosen_k}_rating_by_cluster.csv")
    centers = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=X.columns).rename_axis("cluster")
    centers.to_csv(out / f"kmeans_k{chosen_k}_centers.csv")

    # Đánh giá định lượng cả đầu vào (Silhouette, DB, CH) và đầu ra (eta², ANOVA, Kruskal, ARI, NMI)
    q_train = clustering_quantitative_metrics(Z_train, label_train, rating_train, seed=seed,
                                            max_silhouette=silhouette_sample)
    q_valid = clustering_quantitative_metrics(Z_valid, label_valid, rating_valid, seed=seed,
                                            max_silhouette=silhouette_sample)
    thresholds, _ = fit_rating_bins(rating_train, 3)
    bins_valid = apply_rating_bins(rating_valid, thresholds).to_numpy()
    ari_valid = round(float(adjusted_rand_score(bins_valid, label_valid)), 4)
    nmi_valid = round(float(normalized_mutual_info_score(bins_valid, label_valid)), 4)
    eta2 = q_valid["eta2_rating"]

    pca = PCA(n_components=2, random_state=seed).fit(Z_train)
    P_train = pca.transform(Z_train)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sc = axes[0].scatter(P_train[:, 0], P_train[:, 1], c=label_train, cmap="tab10", s=3, alpha=0.4)
    axes[0].legend(*sc.legend_elements(), title="Cụm", fontsize=8)
    axes[0].set(xlabel="PC1", ylabel="PC2", title=f"K-Means k={chosen_k} trên PC1–PC2 (train)")
    sc = axes[1].scatter(P_train[:, 0], P_train[:, 1], c=rating_train, cmap="viridis", s=3, alpha=0.4)
    plt.colorbar(sc, ax=axes[1], label="Rating")
    axes[1].set(xlabel="PC1", ylabel="PC2", title="Rating trên PC1–PC2 (train)")
    save(fig, out / f"kmeans_k{chosen_k}_pca.png")

    P_valid = pca.transform(Z_valid)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sc = axes[0].scatter(P_valid[:, 0], P_valid[:, 1], c=label_valid, cmap="tab10", s=6, alpha=0.55)
    axes[0].legend(*sc.legend_elements(), title="Cụm", fontsize=8)
    axes[0].set(xlabel="PC1", ylabel="PC2", title=f"K-Means k={chosen_k} trên PC1–PC2 (validation)")
    sc = axes[1].scatter(P_valid[:, 0], P_valid[:, 1], c=rating_valid, cmap="viridis", s=6, alpha=0.55)
    plt.colorbar(sc, ax=axes[1], label="Rating")
    axes[1].set(xlabel="PC1", ylabel="PC2", title="Rating trên PC1–PC2 (validation)")
    save(fig, out / f"kmeans_k{chosen_k}_pca_validation.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot([rating_valid[label_valid == c] for c in range(chosen_k)], showfliers=False)
    ax.set_xticks(range(1, chosen_k + 1), range(chosen_k))
    ax.set(xlabel="Cụm", ylabel="Rating", title=f"Rating theo cụm (validation), eta² = {eta2:.4f}")
    save(fig, out / f"kmeans_k{chosen_k}_rating_boxplot.png")

    summary = dict(
        k=chosen_k,
        chosen_by="--k" if k else "max silhouette",
        silhouette=float(scores.set_index("k").loc[chosen_k, "silhouette"]),
        silhouette_validation=q_valid["silhouette"],
        davies_bouldin_train=q_train["davies_bouldin"],
        davies_bouldin_validation=q_valid["davies_bouldin"],
        calinski_harabasz_train=q_train["calinski_harabasz"],
        calinski_harabasz_validation=q_valid["calinski_harabasz"],
        ari_vs_rating_validation=ari_valid,
        nmi_vs_rating_validation=nmi_valid,
        eta2_rating_validation=eta2,
        anova_f_validation=q_valid["anova_f"],
        anova_p_validation=q_valid["anova_p"],
        kruskal_h_validation=q_valid["kruskal_h"],
        kruskal_p_validation=q_valid["kruskal_p"],
        n_features=X.shape[1],
        pca_explained_variance=pca.explained_variance_ratio_.tolist(),
        seed=seed,
    )
    (out / f"kmeans_k{chosen_k}_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(stats)
    return summary


# %%
def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="lichess_db_puzzle.csv")
    parser.add_argument("--cache", default="outputs/features_v2/sample.csv")
    parser.add_argument("--sample", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation", type=float, default=0.2)
    parser.add_argument("--k-max", type=int, default=10)
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--silhouette-sample", type=int, default=5000)
    parser.add_argument("--output", default="outputs/clustering_v3")
    args, _ = parser.parse_known_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    frame = load_frame(args.data, args.cache, args.sample, args.seed)
    return run_kmeans(frame, make_features(frame), args.output, args.seed,
                      args.validation, args.k_max, args.k, args.silhouette_sample)


if __name__ == "__main__":
    main()
