"""Vẽ lại hình cho slide thuyết trình: nhãn tiếng Việt, cùng một kiểu biểu đồ, tên tệp theo số slide.

Đọc kết quả đã có trong outputs/ (không huấn luyện lại mô hình hồi quy). Riêng ma trận nhầm lẫn
Naive Bayes và nhãn cụm K-Means được fit lại trên đúng mẫu, seed và phép chia như các script gốc.

Chạy:  python -m src.slide_figures            (ghi vào outputs/slides/)
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler

from .classification import _build_nb_pipeline, apply_rating_bins, fit_rating_bins
from .data import split_groups
from .features import make_features
from .plot_style import DIVERGING, MUTED, SERIES, TEXT, plt, save
from .sample_cache import load_frame

FEATURE_NAMES = {
    "white_p": "Số tốt trắng", "white_n": "Số mã trắng", "white_b": "Số tượng trắng",
    "white_r": "Số xe trắng", "white_q": "Số hậu trắng", "white_material": "Vật chất trắng",
    "white_pinned": "Quân trắng bị ghim", "white_hanging": "Quân trắng không được bảo vệ",
    "white_attacked_squares": "Số ô quân trắng tấn công",
    "white_king_zone_attacked": "Ô quanh vua trắng bị tấn công",
    "black_p": "Số tốt đen", "black_n": "Số mã đen", "black_b": "Số tượng đen",
    "black_r": "Số xe đen", "black_q": "Số hậu đen", "black_material": "Vật chất đen",
    "black_pinned": "Quân đen bị ghim", "black_hanging": "Quân đen không được bảo vệ",
    "black_attacked_squares": "Số ô quân đen tấn công",
    "black_king_zone_attacked": "Ô quanh vua đen bị tấn công",
    "castle_K": "Quyền nhập thành cánh vua (trắng)", "castle_Q": "Quyền nhập thành cánh hậu (trắng)",
    "castle_k": "Quyền nhập thành cánh vua (đen)", "castle_q": "Quyền nhập thành cánh hậu (đen)",
    "en_passant": "Có nước bắt tốt qua đường", "halfmove": "Bộ đếm nửa nước",
    "fullmove": "Số nước của ván", "material_difference": "Chênh lệch vật chất (trắng − đen)",
    "material_balance_to_move": "Chênh lệch vật chất (bên tới lượt)",
    "legal_moves": "Số nước hợp lệ", "checking_moves": "Số nước hợp lệ gây chiếu",
    "in_check": "Bên tới lượt đang bị chiếu", "phase_material": "Chỉ số giai đoạn ván",
    "turn_w": "Trắng đi", "turn_b": "Đen đi",
}
MODEL_NAMES = {"mean_baseline": "Dự đoán trung bình", "ols": "OLS", "ridge_tuned": "Ridge",
               "random_forest_tuned": "Random Forest", "mlp_tuned": "MLP"}
REPRESENTATION_NAMES = {"original": "Đặc trưng gốc", "pca": "PCA k = 11", "svd": "SVD k = 11"}
BIN_NAMES = {3: ["Dễ", "Vừa", "Khó"], 4: ["Dễ", "Trung bình dễ", "Trung bình khó", "Khó"]}
KMEANS_NAMES = {0: "Cụm 0\nTrung cuộc", 1: "Cụm 1\nKhai cuộc", 2: "Cụm 2\nTàn cuộc"}


def feature_name(name):
    return FEATURE_NAMES.get(name.split("__", 1)[-1], name)


def confusion(cm, n_bins, title, path):
    cm = np.asarray(cm)
    names = BIN_NAMES[n_bins]
    figure, ax = plt.subplots(figsize=(4.8 if n_bins == 3 else 5.4, 4.0))
    image = ax.imshow(cm, cmap="Blues", aspect="auto")
    figure.colorbar(image, ax=ax, label="Số bài")
    ax.grid(False)
    ax.set_xticks(range(n_bins), names, rotation=20 if n_bins == 4 else 0, ha="right" if n_bins == 4 else "center")
    ax.set_yticks(range(n_bins), names)
    for i in range(n_bins):
        for j in range(n_bins):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=9,
                    color="white" if cm[i, j] > cm.max() / 2 else TEXT)
    ax.set(xlabel="Mức dự đoán", ylabel="Mức thực tế", title=title)
    save(figure, path)


def slide02(out):
    shutil.copy("outputs/eda/rating_distribution.png", out / "slide02_phan_bo_rating.png")


def slide03(out):
    corr = pd.read_csv("outputs/eda/spearman_correlation.csv", index_col=0)["Rating"].drop("Rating")
    corr = corr.sort_values()
    figure, ax = plt.subplots(figsize=(6.2, 8.0))
    ax.barh([feature_name(n) for n in corr.index], corr.values,
            color=[SERIES[1] if v > 0 else SERIES[0] for v in corr.values])
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.set(xlabel="Hệ số Spearman với Rating",
           title="Tương quan Spearman với Rating")
    save(figure, out / "slide03_tuong_quan_dac_trung_rating.png")


def slide04(out):
    table = pd.read_csv("outputs/linear/ridge_residuals_by_rating.csv")
    figure, ax = plt.subplots(figsize=(7.0, 3.8))
    values = table["mean_residual"].to_numpy()
    ax.bar(table["rating_bin"].str.replace("â€“", "–"), values,
           color=[SERIES[1] if v > 0 else SERIES[0] for v in values])
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.tick_params(axis="x", rotation=35)
    ax.set(xlabel="Khoảng Rating thực tế (10 nhóm bằng nhau)",
           ylabel="Phần dư trung bình (thực tế − dự đoán)",
           title="Ridge: phần dư theo mức Rating trên validation")
    save(figure, out / "slide04_ridge_phan_du_theo_rating.png")


def slide05(out):
    lr = json.loads(Path("outputs/logistic/lr_summary.json").read_text(encoding="utf-8"))
    cm = lr["details_validation_0_2"]["original_3bins"]["confusion_matrix_validation"]
    confusion(cm, 3, "Logistic Regression, 3 mức, đặc trưng gốc",
              out / "slide05_logistic_ma_tran_nham_lan_3_muc.png")


def slide06(out):
    perm = pd.read_csv("outputs/random_forest_v4/permutation_importance.csv").head(10).iloc[::-1]
    figure, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.barh([feature_name(n) for n in perm["feature"]], perm["permutation_mean"],
            xerr=perm["permutation_std"], color=SERIES[0], error_kw=dict(ecolor=MUTED, lw=0.8))
    ax.set(xlabel="RMSE validation tăng thêm khi xáo trộn đặc trưng",
           title="Random Forest: 10 đặc trưng quan trọng nhất")
    save(figure, out / "slide06_rf_do_quan_trong_dac_trung.png")


def slide07(out):
    sweep = pd.read_csv("outputs/rf_reduction_v2/rf_k_sweep.csv")
    original = pd.read_csv("outputs/rf_reduction_v2/rf_by_representation.csv")
    base = original.query("validation_fraction == 0.2 and representation == 'original' "
                          "and split == 'validation'")["rmse"].iloc[0]
    labels = {"pca": "PCA (có tâm hóa)", "svd": "SVD (chưa tâm hóa)"}
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for (method, part), color in zip(sweep.groupby("method"), SERIES):
        axes[0].plot(part["k"], part["explained_variance_train"], "o-", color=color, label=labels[method])
        axes[1].plot(part["k"], part["val_rmse"], "o-", color=color, label=labels[method])
    axes[1].axhline(base, color=MUTED, ls="--", lw=1, label=f"Đặc trưng gốc ({base:.1f})")
    for ax in axes:
        ax.axvline(11, color=MUTED, ls=":", lw=1)
        ax.set_xlabel("Số chiều giữ lại k")
        ax.legend()
    axes[0].set(ylabel="Tỷ lệ phương sai giữ lại (train)", title="Phương sai giữ lại")
    axes[1].set(ylabel="RMSE validation", title="Random Forest theo số chiều")
    save(figure, out / "slide07_rf_pca_svd_theo_so_chieu.png")


def slide08_and_11(out, seed=42, fraction=0.2):
    frame = load_frame("lichess_db_puzzle.csv", "outputs/features_v2/sample.csv", 20000, seed)
    features = make_features(frame)
    train, valid = split_groups(frame, fraction, seed)
    rating = frame["Rating"]

    # Slide 8: K-Means k = 3, giống hệt src.kmeans_analysis.
    X = pd.get_dummies(features, columns=["turn"], dtype=float)
    X = X.loc[:, X.iloc[train].nunique() > 1]
    scaler = StandardScaler().fit(X.iloc[train])
    km = KMeans(n_clusters=3, n_init=10, random_state=seed).fit(scaler.transform(X.iloc[train]))
    label_valid = km.predict(scaler.transform(X.iloc[valid]))
    rating_valid = rating.iloc[valid].to_numpy()
    thresholds, _ = fit_rating_bins(rating.iloc[train], 3)
    bins_valid = apply_rating_bins(rating.iloc[valid], thresholds)
    check = dict(ari=adjusted_rand_score(bins_valid, label_valid),
                 nmi=normalized_mutual_info_score(bins_valid, label_valid))
    figure, ax = plt.subplots(figsize=(6.4, 4.0))
    groups = [rating_valid[label_valid == c] for c in range(3)]
    parts = ax.boxplot(groups, showfliers=False, patch_artist=True, widths=0.5,
                       medianprops=dict(color=TEXT))
    for patch, color in zip(parts["boxes"], SERIES):
        patch.set(facecolor=color, alpha=0.55, edgecolor=MUTED)
    ax.set_xticks(range(1, 4), [f"{KMEANS_NAMES[c]}\n(n = {len(g)})" for c, g in enumerate(groups)])
    ax.set(ylabel="Rating", title="Phân bố Rating trong 3 cụm K-Means (validation)")
    save(figure, out / "slide08_kmeans_rating_theo_cum.png")

    # Slide 11: ma trận nhầm lẫn Naive Bayes 4 mức, gốc và PCA, giống hệt src.classification.
    numeric = features.select_dtypes(include="number").columns.tolist()
    thresholds, y_train = fit_rating_bins(rating.iloc[train], 4)
    y_valid = apply_rating_bins(rating.iloc[valid], thresholds)
    for representation, title in (("original", "Naive Bayes, 4 mức, đặc trưng gốc"),
                                  ("pca", "Naive Bayes, 4 mức, PCA k = 11")):
        model = _build_nb_pipeline(numeric, representation, seed).fit(features.iloc[train], y_train)
        cm = pd.crosstab(pd.Series(np.asarray(y_valid)), pd.Series(model.predict(features.iloc[valid])))
        cm = cm.reindex(index=range(4), columns=range(4), fill_value=0).to_numpy()
        name = "goc" if representation == "original" else "pca"
        confusion(cm, 4, title, out / f"slide11_naive_bayes_4_muc_{name}.png")
    return check


def slide09_and_10(out):
    shutil.copy("outputs/mlp/mlp_residuals.png", out / "slide09_mlp_phan_du.png")
    shutil.copy("outputs/clustering/gmm_rating_by_cluster.png", out / "slide10_gmm_rating_theo_cum.png")


def slide12(out):
    table = pd.read_csv("outputs/comparison/regression.csv").query("validation_fraction == 0.2")
    pivot = table.pivot_table(index="model", columns="representation", values="rmse_validation")
    pivot = pivot.reindex(list(MODEL_NAMES)).rename(index=MODEL_NAMES)
    figure, ax = plt.subplots(figsize=(7.2, 4.4))
    # Biểu đồ điểm: trục không bắt đầu từ 0 mà không phóng đại chênh lệch như cột.
    offset = 0.22
    positions = np.arange(len(pivot))
    for i, (column, color) in enumerate(zip(["original", "pca", "svd"], SERIES)):
        y = positions + (i - 1) * offset
        ax.plot(pivot[column], y, "o", color=color, markersize=7, label=REPRESENTATION_NAMES[column])
        for value, yy in zip(pivot[column], y):
            ax.annotate(f"{value:.1f}", (value, yy), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=7, color=MUTED)
    ax.set_yticks(positions, pivot.index)
    ax.invert_yaxis()
    ax.set_xlim(495, 550)
    ax.set(xlabel="RMSE validation 20% (điểm Rating, thấp hơn là tốt hơn)",
           title="So sánh RMSE các mô hình hồi quy")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    save(figure, out / "slide12_so_sanh_rmse_hoi_quy.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="outputs/slides")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    for step in (slide02, slide03, slide04, slide05, slide06, slide07, slide09_and_10, slide12):
        step(out)
    check = slide08_and_11(out)
    print(f"K-Means k=3 so với 3 mức Rating (validation): ARI={check['ari']:.4f}, NMI={check['nmi']:.4f}")
    print(f"Đã ghi hình vào {out}")


if __name__ == "__main__":
    main()
