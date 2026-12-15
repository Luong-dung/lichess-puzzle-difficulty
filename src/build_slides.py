# %%
"""Tạo bộ 13 slide thuyết trình chuẩn 16:9 (vector PDF) đồng bộ toàn bộ kết quả thực nghiệm cuối kỳ.

Xuất ra:
- nop_bai/NguyenQuocDoanh_3_presentation.pdf
- slide_ml.pdf (bản đồng bộ ở thư mục gốc)
- outputs/slides_preview/slide_01..13.png (để kiểm tra bố cục từng trang)
"""
import argparse
import shutil
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, Rectangle

NAVY = "#164488"
BLUE_HDR = "#2b5c9f"
BLUE_BG = "#edf3fa"
RED_HDR = "#b3342c"
RED_BG = "#fbf0ef"
GREEN = "#0f7640"
TEXT = "#111827"
MUTED = "#4b5563"
BORDER = "#cbd5e1"
SHADOW = "#d1d5db"


def _new_slide(title, page_num, total=13, is_cover=False):
    fig = plt.figure(figsize=(13.333, 7.5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 1, 1, facecolor="#ffffff", edgecolor="none", zorder=0))

    if not is_cover:
        # Header bar
        ax.add_patch(Rectangle((0, 0.90), 1, 0.10, facecolor=NAVY, edgecolor="none", zorder=1))
        ax.text(0.025, 0.948, title, color="white", fontsize=20, fontweight="bold", va="center", zorder=2)
        # Footer bar
        ax.add_patch(Rectangle((0, 0), 1, 0.036, facecolor=NAVY, edgecolor="none", zorder=1))
        ax.text(0.015, 0.018, "Dự đoán độ khó bài tập cờ vua (Lichess) — Nhóm 3",
                color="white", fontsize=9.5, va="center", zorder=2)
        ax.text(0.985, 0.018, f"{page_num}/{total}",
                color="white", fontsize=9.5, ha="right", va="center", zorder=2)
    return fig, ax


def _card(ax, x, y, w, h, title, tone="blue"):
    """Vẽ card bo góc với thanh tiêu đề và bóng mờ."""
    hdr_color = BLUE_HDR if tone == "blue" else RED_HDR
    body_color = BLUE_BG if tone == "blue" else RED_BG
    hdr_h = 0.056

    # Shadow
    ax.add_patch(FancyBboxPatch((x + 0.004, y - 0.006), w, h,
                                boxstyle="round,pad=0.0,rounding_size=0.012",
                                facecolor=SHADOW, edgecolor="none", alpha=0.55, zorder=1))
    # Body
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.0,rounding_size=0.012",
                                facecolor=body_color, edgecolor="#b8c7dc" if tone == "blue" else "#dfb7b4",
                                linewidth=0.8, zorder=2))
    # Header strip
    ax.add_patch(FancyBboxPatch((x, y + h - hdr_h), w, hdr_h,
                                boxstyle="round,pad=0.0,rounding_size=0.012",
                                facecolor=hdr_color, edgecolor="none", zorder=3))
    ax.add_patch(Rectangle((x, y + h - hdr_h), w, hdr_h * 0.4,
                           facecolor=hdr_color, edgecolor="none", zorder=3))
    ax.text(x + 0.014, y + h - hdr_h / 2, title, color="white",
            fontsize=13.5, fontweight="bold", va="center", zorder=4)
    return x + 0.014, y + h - hdr_h - 0.018, w - 0.028


def _bullets(ax, x, y_top, w, items, fontsize=10.8, line_step=0.027, item_gap=0.010, wrap_chars=None):
    """Vẽ danh sách gạch đầu dòng tự xuống dòng."""
    if wrap_chars is None:
        wrap_chars = max(28, int(w * 118))
    y = y_top
    for text in items:
        wrapped = textwrap.wrap(text, width=wrap_chars)
        for i, line in enumerate(wrapped):
            prefix = "•  " if i == 0 else "   "
            ax.text(x, y, prefix + line, color=TEXT, fontsize=fontsize, va="top", zorder=5)
            y -= line_step
        y -= item_gap
    return y


def _table(ax, x, y_top, w, headers, rows, col_widths=None, row_h=0.036, fontsize=9.8, aligns=None, highlights=None):
    """Vẽ bảng học thuật gọn kiểu booktabs."""
    n_cols = len(headers)
    if col_widths is None:
        col_widths = [w / n_cols] * n_cols
    if aligns is None:
        aligns = ["left"] + ["right"] * (n_cols - 1)
    highlights = highlights or {}

    # Top rule
    ax.plot([x, x + w], [y_top, y_top], color=TEXT, linewidth=1.3, zorder=5)
    y = y_top - row_h * 0.55
    cx = x
    for j, (hdr, cw, al) in enumerate(zip(headers, col_widths, aligns)):
        tx = cx + 0.006 if al == "left" else (cx + cw - 0.006 if al == "right" else cx + cw / 2)
        ax.text(tx, y, hdr, color=TEXT, fontsize=fontsize, fontweight="bold", ha=al, va="center", zorder=5)
        cx += cw
    y -= row_h * 0.45
    ax.plot([x, x + w], [y, y], color=TEXT, linewidth=0.9, zorder=5)

    for r_idx, row in enumerate(rows):
        if r_idx % 2 == 1:
            ax.add_patch(Rectangle((x, y - row_h), w, row_h, facecolor="#e4ebf5", edgecolor="none", alpha=0.55, zorder=4))
        cy = y - row_h / 2
        cx = x
        for c_idx, (val, cw, al) in enumerate(zip(row, col_widths, aligns)):
            tx = cx + 0.006 if al == "left" else (cx + cw - 0.006 if al == "right" else cx + cw / 2)
            color = highlights.get((r_idx, c_idx), TEXT)
            weight = "bold" if (r_idx, c_idx) in highlights else "normal"
            ax.text(tx, cy, str(val), color=color, fontsize=fontsize, fontweight=weight, ha=al, va="center", zorder=5)
            cx += cw
        y -= row_h
    ax.plot([x, x + w], [y, y], color=TEXT, linewidth=1.3, zorder=5)
    return y


def _image(fig, ax, path, x, y, w, h, caption=None):
    """Nhúng ảnh PNG đúng tỷ lệ vào khung (x, y, w, h)."""
    img = mpimg.imread(str(path))
    ih, iw = img.shape[:2]
    fig_w, fig_h = fig.get_size_inches()
    box_w_in, box_h_in = w * fig_w, h * fig_h
    img_aspect = iw / ih
    box_aspect = box_w_in / box_h_in
    if img_aspect > box_aspect:
        draw_w = w
        draw_h = (w * fig_w / img_aspect) / fig_h
    else:
        draw_h = h
        draw_w = (h * fig_h * img_aspect) / fig_w
    ox = x + (w - draw_w) / 2
    oy = y + (h - draw_h) / 2
    sub = fig.add_axes([ox, oy, draw_w, draw_h], zorder=4)
    sub.imshow(img)
    sub.axis("off")
    if caption:
        ax.text(x + w / 2, y - 0.016, caption, color=TEXT, fontsize=9.8,
                fontstyle="italic", ha="center", va="top", zorder=5)


def _pill(ax, x, y, w, h, text, bg="#dce9f9", edge=NAVY):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.008",
                                facecolor=bg, edgecolor=edge, linewidth=0.9, zorder=3))
    ax.text(x + w / 2, y + h / 2, text, color=TEXT, fontsize=10.5, ha="center", va="center", zorder=4)


def build_all_slides(pdf_paths, preview_dir):
    preview_dir = Path(preview_dir)
    preview_dir.mkdir(parents=True, exist_ok=True)
    slides = []

    # ------------------------------------------------------------------
    # SLIDE 1: Trang bìa (Doanh)
    # ------------------------------------------------------------------
    fig, ax = _new_slide("", 1, is_cover=True)
    ax.add_patch(FancyBboxPatch((0.035, 0.54), 0.93, 0.34,
                                boxstyle="round,pad=0.0,rounding_size=0.015",
                                facecolor=SHADOW, edgecolor="none", alpha=0.55, zorder=1))
    ax.add_patch(FancyBboxPatch((0.03, 0.55), 0.93, 0.34,
                                boxstyle="round,pad=0.0,rounding_size=0.015",
                                facecolor=NAVY, edgecolor="none", zorder=2))
    ax.text(0.495, 0.79, "Dự đoán độ khó bài tập cờ vua trên Lichess",
            color="white", fontsize=25, fontweight="bold", ha="center", va="center", zorder=3)
    ax.text(0.495, 0.69, "Phân tích đặc trưng thế cờ và đánh giá toàn diện các phương pháp Học máy",
            color="#e5eef9", fontsize=15.5, ha="center", va="center", zorder=3)
    ax.text(0.495, 0.61, "Báo cáo Bài tập lớn môn Machine Learning (Nhóm 1 — Bài toán Hồi quy)",
            color="#cfe0f7", fontsize=13.5, ha="center", va="center", zorder=3)

    ax.text(0.495, 0.43, "Nguyễn Quốc Doanh (24001656)     •     Lường Tiến Dũng (24001657)     •     Trần Bảo Ngọc (24001691)",
            color=TEXT, fontsize=13.5, fontweight="bold", ha="center", va="center")
    ax.text(0.495, 0.33, "Nhóm 3 — Lớp K96A5 Khoa học dữ liệu\nGiảng viên hướng dẫn: Cao Văn Chung",
            color=MUTED, fontsize=12.5, ha="center", va="center", linespacing=1.6)
    ax.text(0.495, 0.19, "Tháng 12 năm 2026", color=TEXT, fontsize=13, ha="center", va="center")
    ax.add_patch(Rectangle((0, 0), 1, 0.036, facecolor=NAVY, edgecolor="none"))
    ax.text(0.015, 0.018, "Dự đoán độ khó bài tập cờ vua (Lichess) — Nhóm 3", color="white", fontsize=9.5, va="center")
    ax.text(0.985, 0.018, "1/13", color="white", fontsize=9.5, ha="right", va="center")
    slides.append(fig)

    # ------------------------------------------------------------------
    # SLIDE 2: Bài toán, Dữ liệu & Tiền xử lý (Mục 1.1) - Doanh
    # ------------------------------------------------------------------
    fig, ax = _new_slide("Dữ liệu, tiền xử lý và chống rò rỉ (Mục 1.1)", 2)
    cx, cy, cw = _card(ax, 0.025, 0.50, 0.46, 0.37, "Mẫu dữ liệu & chuẩn hóa (34 → 35 chiều)", "blue")
    _bullets(ax, cx, cy, cw, [
        "Nguồn 6.157.341 bài (Lichess CC0) → lấy mẫu ngẫu nhiên đều 20.000 bài (seed 42), làm sạch 6 bước còn nguyên 20.000 dòng sạch.",
        "Rating: 399–3.065 (TB 1.465, ĐLC 547); 34 đặc trưng số/phân loại → 35 cột sau One-Hot (turn).",
        "Chuẩn hóa Z-score học trên train (TB = 0, ĐLC = 1); lưu bảng thống kê trước/sau chuẩn hóa."
    ], fontsize=10.2, line_step=0.025, item_gap=0.008)

    cx, cy, cw = _card(ax, 0.025, 0.06, 0.46, 0.40, "Chống rò rỉ dữ liệu 3 lớp", "red")
    _bullets(ax, cx, cy, cw, [
        "Đúng thế cờ: đẩy đúng nước thiết lập đầu tiên trong Moves để lấy PuzzleFEN; bỏ toàn bộ lời giải, Themes, NbPlays, Popularity.",
        "Chia nhóm theo ván gốc (GameUrl): 80/20 (16k/4k), 70/30 (14k/6k), 60/40 (12k/8k); giao mã ván và thế cờ = 0.",
        "Mọi phép biến đổi (Scaler, PCA/SVD, ngưỡng chia lớp, tuning 5-fold GroupKFold) chỉ fit trên train."
    ], fontsize=10.2, line_step=0.025, item_gap=0.008)

    _pill(ax, 0.53, 0.815, 0.43, 0.048, "FEN gốc + nước 1 của Moves  →  PuzzleFEN (thế cờ người giải)")
    _pill(ax, 0.53, 0.748, 0.43, 0.048, "Trích 34 đặc trưng (python-chess)  →  35 cột chuẩn hóa Z-score")
    _pill(ax, 0.53, 0.681, 0.43, 0.048, "Dự đoán Rating (Hồi quy)  |  Chia 3–4 khoảng (Phân loại)", bg="#e2f3ea", edge=GREEN)
    ax.annotate("", xy=(0.745, 0.798), xytext=(0.745, 0.814), arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.5))
    ax.annotate("", xy=(0.745, 0.731), xytext=(0.745, 0.747), arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.5))

    _image(fig, ax, "outputs/eda/rating_distribution.png", 0.505, 0.11, 0.475, 0.54,
           "Phân bố Rating mẫu 20.000 bài theo bên tới lượt")
    slides.append(fig)

    # ------------------------------------------------------------------
    # SLIDE 3: EDA, PCA vs SVD & Tương quan tuyến tính (Mục 1.2) - Doanh
    # ------------------------------------------------------------------
    fig, ax = _new_slide("EDA, giảm chiều PCA vs SVD chưa tâm hóa (Mục 1.2)", 3)
    cx, cy, cw = _card(ax, 0.025, 0.48, 0.455, 0.39, "PCA vs TruncatedSVD (chưa tâm hóa)", "blue")
    _table(ax, cx, cy, cw,
           ["Chỉ số (fit trên train)", "PCA", "SVD chưa tâm"],
           [
               ["Phương sai ở k=1 / k=4", "31,5% / 49,6%", "19,4% / 46,5%"],
               ["Phương sai ở k=11 (1/3)", "73,0%", "71,0%"],
               ["Không tái tạo ở k=11 (val)", "26,9%", "29,1%"],
               ["Cần số chiều để khớp PCA k=11", "11", "12"],
           ],
           col_widths=[cw * 0.54, cw * 0.23, cw * 0.23], row_h=0.036, fontsize=9.6,
           highlights={(1, 1): GREEN, (2, 1): GREEN})
    _bullets(ax, cx, cy - 0.19, cw, [
        "Lưu ý: 73,0% là phương sai đầu vào, không phải thông tin Rating; SVD chưa tâm hóa dành trục đầu cho vector trung bình."
    ], fontsize=9.8, line_step=0.024, item_gap=0.004)

    cx, cy, cw = _card(ax, 0.025, 0.06, 0.455, 0.39, "Tương quan với đầu ra Rating (val 20%)", "red")
    _bullets(ax, cx, cy, cw, [
        "Đơn biến gốc yếu: |Spearman ρ| ≤ 0,10 (cao nhất: material_balance_to_move +0,093, in_check +0,071).",
        "Quan hệ tuyến tính theo 6 thành phần đầu gần phẳng: PC1 (31,5% var) có Pearson r = −0,009 (p = 0,57); SV1–SV6 có |r| ≤ 0,041.",
        "PC6 (chỉ 3,6% var) lại có r = +0,123 (p = 6e−15) → giảm chiều không giám sát bỏ sót tín hiệu dự đoán."
    ], fontsize=9.9, line_step=0.024, item_gap=0.008)

    _image(fig, ax, "outputs/eda/pc_rating_linear_relation.png", 0.50, 0.47, 0.48, 0.40,
           "Quan hệ tuyến tính PC1–PC6 với Rating (validation)")
    _image(fig, ax, "outputs/eda/pca_components_by_rating.png", 0.50, 0.08, 0.48, 0.35,
           "Chiếu 6 thành phần PC1–PC6: các mức Rating đan xen")
    slides.append(fig)

    # ------------------------------------------------------------------
    # SLIDE 4: OLS/Ridge & Tương quan phần dư (Mục 1.4a, 1.4b) - Doanh
    # ------------------------------------------------------------------
    fig, ax = _new_slide("OLS & Ridge: Hồi quy tuyến tính và phần dư theo đầu vào", 4)
    cx, cy, cw = _card(ax, 0.025, 0.49, 0.455, 0.38, "Hiệu năng OLS & Ridge (3 tỷ lệ & giảm chiều)", "blue")
    _table(ax, cx, cy, cw,
           ["Cấu hình", "RMSE val", "R² val"],
           [
               ["Baseline trung bình (val 20%)", "540,8", "0,000"],
               ["OLS / Ridge gốc (val 20%)", "524,2", "0,061"],
               ["Ridge + PCA / SVD k=11 (val 20%)", "532,8", "0,029 / 0,030"],
               ["Ridge gốc (val 30% / 40%)", "526,2 / 529,5", "0,054 / 0,052"],
           ],
           col_widths=[cw * 0.56, cw * 0.22, cw * 0.22], row_h=0.036, fontsize=9.6,
           highlights={(1, 1): GREEN, (1, 2): GREEN})
    _bullets(ax, cx, cy - 0.19, cw, [
        "Underfit (RMSE train 532,2 ≈ val 524,2; CV phẳng khi α ≤ 10²); hệ số lớn nhất chỉ mang ý nghĩa xu hướng."
    ], fontsize=9.8, line_step=0.024, item_gap=0.004)

    cx, cy, cw = _card(ax, 0.025, 0.06, 0.455, 0.40, "Mục 1.4(b): Phần dư vs Đầu vào (val 20%)", "red")
    _bullets(ax, cx, cy, cw, [
        "Phần dư co về trung bình: nhóm Rating thấp bị đoán cao hơn 762 điểm; nhóm cao bị đoán thấp hơn 936 điểm.",
        "Pearson r với từng biến đầu vào gần 0 (|r| ≤ 0,042), NHƯNG Spearman ρ còn có ý nghĩa ở white_attacked_squares (ρ = +0,056, p = 0,0004) & phase_material (ρ = +0,046).",
        "Kết luận: mô hình tuyến tính chưa phù hợp vì còn sót cấu trúc phi tuyến trong phần dư."
    ], fontsize=9.8, line_step=0.024, item_gap=0.008)

    _image(fig, ax, "outputs/slides/slide04_ridge_phan_du_theo_rating.png", 0.50, 0.49, 0.48, 0.38,
           "Phần dư Ridge theo mức Rating thực tế")
    _image(fig, ax, "outputs/linear/ridge_residuals_vs_inputs.png", 0.50, 0.09, 0.48, 0.36,
           "Tương quan phần dư Ridge với 6 đầu vào nổi bật (biên độ TB nhóm ~205)")
    slides.append(fig)

    # ------------------------------------------------------------------
    # SLIDE 5: Chia nhãn Rating & Logistic Regression (Mục 1.4c) - Doanh
    # ------------------------------------------------------------------
    fig, ax = _new_slide("Chuyển bài toán phân loại & Logistic Regression (Mục 1.4c)", 5)
    cx, cy, cw = _card(ax, 0.025, 0.50, 0.47, 0.37, "Phân cụm 1D đầu ra vs Chia khoảng cân bằng", "blue")
    _table(ax, cx, cy, cw,
           ["Cách chia (train 80%)", "Ngưỡng cắt", "Tỷ lệ min/max"],
           [
               ["3 lớp: K-Means / GMM 1D", "[1234; 1881] / [1264; 1862]", "0,619 / 0,611"],
               ["3 lớp: Phân vị cân bằng", "[1154; 1699]", "0,999 (~5.333/lớp)"],
               ["4 lớp: K-Means / GMM 1D", "[1027; 1507; 2045]", "0,547 / 0,644"],
               ["4 lớp: Phân vị cân bằng", "[1036; 1409; 1865]", "0,995 (~4.000/lớp)"],
           ],
           col_widths=[cw * 0.42, cw * 0.34, cw * 0.24], row_h=0.036, fontsize=9.2,
           highlights={(1, 2): GREEN, (3, 2): GREEN})
    _bullets(ax, cx, cy - 0.19, cw, [
        "Phân cụm 1D bị lệch cỡ do Rating lệch phải; kết hợp ngưỡng phân vị trên train giúp cân bằng mẫu giữa các lớp."
    ], fontsize=9.6, line_step=0.023)

    cx, cy, cw = _card(ax, 0.025, 0.06, 0.47, 0.41, "Logistic Regression (Softmax, GroupKFold)", "blue")
    _table(ax, cx, cy, cw,
           ["Bài toán (val 20%)", "Lớp đông nhất", "Acc (gốc/PCA)", "Macro-F1 (gốc/PCA)"],
           [
               ["3 khoảng", "0,329", "0,405 / 0,380", "0,396 / 0,375"],
               ["4 khoảng", "0,248", "0,323 / 0,310", "0,316 / 0,306"],
           ],
           col_widths=[cw * 0.26, cw * 0.20, cw * 0.27, cw * 0.27], row_h=0.038, fontsize=9.5,
           highlights={(0, 2): GREEN, (0, 3): GREEN, (1, 3): GREEN})
    _bullets(ax, cx, cy - 0.135, cw, [
        "Ổn định qua cả 3 tỷ lệ 20/30/40% (F1 0,396–0,399 ở 3 lớp; 0,316–0,317 ở 4 lớp), hơn baseline ~7,5 điểm phần trăm và không overfit.",
        "Lớp Vừa khó nhất (chỉ đúng 24%: 321/1.336 bài), dễ bị đẩy sang Dễ hoặc Khó."
    ], fontsize=9.7, line_step=0.023, item_gap=0.006)

    _image(fig, ax, "outputs/classification/rating_binning_clustering.png", 0.515, 0.51, 0.46, 0.36,
           "Đối chiếu ranh giới phân cụm 1D và ngưỡng cân bằng mẫu")
    _image(fig, ax, "outputs/slides/slide05_logistic_ma_tran_nham_lan_3_muc.png", 0.54, 0.09, 0.41, 0.38,
           "Ma trận nhầm lẫn Logistic 3 mức (val 20%)")
    slides.append(fig)

    # ------------------------------------------------------------------
    # SLIDE 6: Random Forest Tuning 1-SE & Feature Importance (Dũng)
    # ------------------------------------------------------------------
    fig, ax = _new_slide("Random Forest: Hiệu chỉnh 1-SE và đặc trưng quan trọng", 6)
    cx, cy, cw = _card(ax, 0.025, 0.52, 0.42, 0.35, "Tuning GroupKFold 5 fold & Regularization", "blue")
    _bullets(ax, cx, cy, cw, [
        "Thử 20 cấu hình trên train; cây sâu không giới hạn bị overfit nặng (train RMSE 188,4 vs CV 508,2).",
        "Quy tắc 1-SE chọn cấu hình hiệu chỉnh: 100 cây, max_depth = 8, min_samples_leaf = 20, max_features = 1.0.",
        "Giảm gap train–val cuối xuống chỉ còn 9,7 điểm RMSE (490,5 vs 500,2)."
    ], fontsize=10.1, line_step=0.025, item_gap=0.008)

    cx, cy, cw = _card(ax, 0.025, 0.06, 0.42, 0.43, "Hiệu năng qua 3 tỷ lệ chia", "blue")
    _table(ax, cx, cy, cw,
           ["Mô hình / Tỷ lệ", "RMSE train", "RMSE val", "R² val"],
           [
               ["Baseline trung bình (20%)", "547,9", "540,8", "0,000"],
               ["Ridge gốc (20%)", "532,2", "524,2", "0,061"],
               ["RF 1-SE (val 20%)", "490,5", "500,2", "0,145"],
               ["RF 1-SE (val 30%)", "489,3", "501,8", "0,140"],
               ["RF 1-SE (val 40%)", "487,0", "505,5", "0,136"],
           ],
           col_widths=[cw * 0.46, cw * 0.18, cw * 0.18, cw * 0.18], row_h=0.038, fontsize=9.6,
           highlights={(2, 2): GREEN, (2, 3): GREEN})
    _bullets(ax, cx, cy - 0.24, cw, [
        "R² = 0,145 (gấp 2,4 lần Ridge): giải thích ~14,5% phương sai Rating; MAE val = 413,0."
    ], fontsize=9.8, line_step=0.024)

    _image(fig, ax, "outputs/slides/slide06_rf_do_quan_trong_dac_trung.png", 0.47, 0.14, 0.505, 0.72,
           "Permutation importance (validation): số nước chiếu hợp lệ (checking_moves) dẫn đầu")
    slides.append(fig)

    # ------------------------------------------------------------------
    # SLIDE 7: RF trên PCA/SVD & Phần dư theo đầu vào (Dũng)
    # ------------------------------------------------------------------
    fig, ax = _new_slide("Random Forest: Ảnh hưởng PCA/SVD & phần dư theo đầu vào", 7)
    cx, cy, cw = _card(ax, 0.025, 0.50, 0.44, 0.37, "So sánh biểu diễn (Validation 20%)", "blue")
    _table(ax, cx, cy, cw,
           ["Biểu diễn", "RMSE val", "R² val"],
           [
               ["Đặc trưng gốc (35 chiều)", "500,2", "0,145"],
               ["PCA (k = 11, 1/3 chiều)", "516,0", "0,090"],
               ["SVD chưa tâm (k = 11)", "513,9", "0,097"],
               ["PCA (k = 34, ~100% var)", "512,3", "0,103"],
           ],
           col_widths=[cw * 0.54, cw * 0.23, cw * 0.23], row_h=0.036, fontsize=9.7,
           highlights={(0, 1): GREEN, (0, 2): GREEN})
    _bullets(ax, cx, cy - 0.19, cw, [
        "Tại val 30%/40%, gốc vẫn dẫn đầu (501,8 / 505,5) so với PCA k=11 (516,0 / 519,0) và SVD k=11 (516,3 / 519,8)."
    ], fontsize=9.7, line_step=0.023)

    cx, cy, cw = _card(ax, 0.025, 0.06, 0.44, 0.41, "Vì sao thua & Tương quan phần dư (1.4b)", "red")
    _bullets(ax, cx, cy, cw, [
        "Cây quyết định cắt song song từng trục gốc; PCA xoay trộn biến làm mất ngưỡng trực tiếp trên checking_moves (kết luận cho cấu hình RF 1-SE hiện tại).",
        "Phần dư vs đầu vào: biên độ lệch theo phase_material giảm gần một nửa so với Ridge (từ 203 xuống 118 điểm), |r| ≤ 0,041 và |ρ| ≤ 0,044.",
        "RF nắm bắt tốt tương tác phi tuyến, phần dư còn lại chủ yếu do thiếu chiều sâu lời giải."
    ], fontsize=9.7, line_step=0.0235, item_gap=0.007)

    _image(fig, ax, "outputs/slides/slide07_rf_pca_svd_theo_so_chieu.png", 0.485, 0.48, 0.495, 0.39,
           "Phương sai giữ lại và RMSE validation theo số chiều k")
    _image(fig, ax, "outputs/random_forest_v4/rf_residuals_vs_inputs.png", 0.485, 0.09, 0.495, 0.35,
           "Tương quan phần dư Random Forest với các đầu vào nổi bật")
    slides.append(fig)

    # ------------------------------------------------------------------
    # SLIDE 8: K-Means Phân nhóm thế cờ (Mục 1.3) - Dũng
    # ------------------------------------------------------------------
    fig, ax = _new_slide("K-Means: Phân cụm thế cờ và đối chiếu độ khó (Mục 1.3)", 8)
    cx, cy, cw = _card(ax, 0.025, 0.49, 0.44, 0.38, "Chọn k = 3 (Silhouette & cấu trúc đầu vào)", "blue")
    _table(ax, cx, cy, cw,
           ["Cụm", "Giai đoạn ván", "Số bài train", "Rating TB (val)"],
           [
               ["0", "Trung cuộc", "9.965", "1.479"],
               ["1", "Khai cuộc", "1.253", "1.400"],
               ["2", "Tàn cuộc", "4.782", "1.450"],
           ],
           col_widths=[cw * 0.14, cw * 0.32, cw * 0.27, cw * 0.27], row_h=0.036, fontsize=9.6)
    _bullets(ax, cx, cy - 0.16, cw, [
        "Độ đo đầu vào (val): Silhouette = 0,210 (train 0,217), Davies-Bouldin = 1,665, Calinski-Harabasz = 786,5.",
        "Độ đo đầu ra Rating: η² = 0,0018, ARI = 0,0014, NMI = 0,0019 (ANOVA p = 0,029)."
    ], fontsize=9.7, line_step=0.024, item_gap=0.006)

    cx, cy, cw = _card(ax, 0.025, 0.06, 0.44, 0.40, "Ý nghĩa tâm cụm & nhận xét", "blue")
    _bullets(ax, cx, cy, cw, [
        "Khai cuộc nhiều quân (vật chất trắng ≈34, fullmove ≈13), tàn cuộc ít quân (≈10, fullmove ≈44), trung cuộc nhiều nước chiếu nhất (≈2,3).",
        "Rating trung bình giữa 3 cụm chỉ lệch ~80 điểm trong khi độ lệch chuẩn trong cụm tới 490–585.",
        "Cụm K-Means chỉ phản ánh giai đoạn ván, không tách được độ khó bài tập."
    ], fontsize=9.9, line_step=0.025, item_gap=0.008)

    _image(fig, ax, "outputs/clustering_v3/kmeans_k3_pca_validation.png", 0.485, 0.48, 0.495, 0.39,
           "K-Means k=3 vs Rating trên PC1–PC2 (validation)")
    _image(fig, ax, "outputs/slides/slide08_kmeans_rating_theo_cum.png", 0.515, 0.09, 0.435, 0.35,
           "Phân bố Rating theo 3 cụm trên validation (η² = 0,0018)")
    slides.append(fig)

    # ------------------------------------------------------------------
    # SLIDE 9: MLP & Tương quan phần dư (Mục 1.4a, 1.4b) - Ngọc
    # ------------------------------------------------------------------
    fig, ax = _new_slide("MLP: Mạng nơ-ron đa lớp và phần dư theo đầu vào", 9)
    cx, cy, cw = _card(ax, 0.025, 0.50, 0.44, 0.37, "Kiến trúc & Hiệu năng (3 tỷ lệ chia)", "blue")
    _table(ax, cx, cy, cw,
           ["Cấu hình MLP (128,64,32)", "RMSE train", "RMSE val", "R² val"],
           [
               ["Gốc (val 20%)", "472,7", "507,4", "0,120"],
               ["PCA / SVD k=11 (val 20%)", "504,3 / 505,5", "513,5 / 514,6", "0,099 / 0,095"],
               ["Gốc (val 30% / 40%)", "506,2 / 501,2", "514,0 / 517,9", "0,098 / 0,093"],
           ],
           col_widths=[cw * 0.37, cw * 0.20, cw * 0.23, cw * 0.20], row_h=0.036, fontsize=9.1,
           highlights={(0, 2): GREEN, (0, 3): GREEN})
    _bullets(ax, cx, cy - 0.16, cw, [
        "Hiệu chỉnh L2 (α = 10⁻⁴) + early_stopping; R² gần gấp đôi Ridge (0,120 vs 0,061) nhưng sau RF (0,145).",
        "Gap train–val 34,7 điểm ở val 20%; đường học vẫn giảm đều 528,9 → 507,4 khi tăng mẫu train."
    ], fontsize=9.6, line_step=0.0235, item_gap=0.005)

    cx, cy, cw = _card(ax, 0.025, 0.06, 0.44, 0.41, "Mục 1.4(b): Phần dư MLP vs Đầu vào", "blue")
    _bullets(ax, cx, cy, cw, [
        "Tương quan với Rating thực tế còn co về trung bình (−655 nhóm dễ / +836 nhóm khó, nhẹ hơn Ridge).",
        "Trên toàn bộ 35 biến đầu vào, mọi hệ số tương quan với phần dư đều không có ý nghĩa thống kê (p > 0,05): max |r| = 0,0242 (p = 0,13), max |ρ| = 0,0303 (p = 0,055).",
        "MLP khai thác cạn thông tin đơn biến từ đầu vào tĩnh."
    ], fontsize=9.7, line_step=0.0235, item_gap=0.007)

    _image(fig, ax, "outputs/mlp/mlp_learning_curve.png", 0.485, 0.48, 0.495, 0.39,
           "Đường học MLP: lỗi vẫn giảm đều từ 1.600 → 16.000 mẫu")
    _image(fig, ax, "outputs/mlp/mlp_residuals_vs_inputs.png", 0.485, 0.09, 0.495, 0.35,
           "Phần dư MLP vs 6 đầu vào hàng đầu (p > 0,05 cho mọi biến)")
    slides.append(fig)

    # ------------------------------------------------------------------
    # SLIDE 10: GMM & So sánh định lượng với K-Means (Mục 1.3) - Ngọc
    # ------------------------------------------------------------------
    fig, ax = _new_slide("GMM: Mô hình hỗn hợp Gaussian và đối chiếu K-Means", 10)
    cx, cy, cw = _card(ax, 0.025, 0.56, 0.44, 0.31, "Cấu hình GMM tối ưu theo BIC", "blue")
    _bullets(ax, cx, cy, cw, [
        "Thử k = 2..8 × 4 dạng hiệp phương sai (full, tied, diag, spherical). Dạng full vượt trội nhờ nắm bắt tương quan chặt giữa các biến.",
        "Chọn k = 8, full (BIC = −1.568.550) — thấp nhất trong khoảng 2–8, nằm tại biên nên chưa khẳng định tối ưu toàn cục."
    ], fontsize=9.9, line_step=0.024, item_gap=0.008)

    cx, cy, cw = _card(ax, 0.025, 0.06, 0.44, 0.47, "Đối chiếu định lượng trên validation 20%", "blue")
    _table(ax, cx, cy, cw,
           ["Chỉ số (Validation 20%)", "K-Means (k=3)", "GMM (k=8)"],
           [
               ["Silhouette (đầu vào, cao tốt hơn)", "0,2097", "0,0705"],
               ["Davies-Bouldin (thấp tốt hơn)", "1,6647", "2,3852"],
               ["Calinski-Harabasz (cao tốt hơn)", "786,45", "338,31"],
               ["ARI (vs 3 khoảng Rating)", "0,0014", "0,0018"],
               ["NMI (vs 3 khoảng Rating)", "0,0019", "0,0041"],
               ["η² Rating (tỷ lệ phương sai)", "0,0018", "0,0098"],
               ["ANOVA p-value (Rating theo cụm)", "0,0290", "1,7e−6"],
           ],
           col_widths=[cw * 0.56, cw * 0.22, cw * 0.22], row_h=0.036, fontsize=9.3,
           highlights={(0, 1): GREEN, (1, 1): GREEN, (2, 1): GREEN})
    _bullets(ax, cx, cy - 0.305, cw, [
        "Cả hai đều phân cụm theo hình thái bàn cờ (đám mây liên tục), giải thích < 1% phương sai Rating."
    ], fontsize=9.6, line_step=0.023)

    _image(fig, ax, "outputs/clustering/gmm_clusters_pc_validation.png", 0.485, 0.48, 0.495, 0.39,
           "GMM 8 cụm trên PC1–PC2 (validation)")
    _image(fig, ax, "outputs/slides/slide10_gmm_rating_theo_cum.png", 0.485, 0.09, 0.495, 0.35,
           "Phân bố Rating theo 8 cụm GMM (cụm 7 chỉ có 15 bài)")
    slides.append(fig)

    # ------------------------------------------------------------------
    # SLIDE 11: Gaussian Naive Bayes & Tác động ngược PCA (Ngọc)
    # ------------------------------------------------------------------
    fig, ax = _new_slide("Gaussian Naive Bayes & tác động của giảm chiều (Mục 1.4c)", 11)
    cx, cy, cw = _card(ax, 0.025, 0.49, 0.44, 0.38, "So sánh Naive Bayes vs Logistic (Val 20%)", "blue")
    _table(ax, cx, cy, cw,
           ["Mức", "Mô hình", "Acc (20%)", "Macro-F1 (20% / 30% / 40%)"],
           [
               ["3", "NB (gốc)", "0,390", "0,387 / 0,383 / 0,386"],
               ["3", "NB (PCA 11)", "0,362", "0,317 / 0,266 / 0,286"],
               ["3", "Logistic (gốc)", "0,405", "0,396 / 0,399 / 0,396"],
               ["4", "NB (gốc)", "0,248", "0,102 / 0,104 / 0,103"],
               ["4", "NB (PCA 11)", "0,280", "0,223 / 0,203 / 0,175"],
               ["4", "Logistic (gốc)", "0,323", "0,316 / 0,316 / 0,317"],
           ],
           col_widths=[cw * 0.11, cw * 0.28, cw * 0.19, cw * 0.42], row_h=0.036, fontsize=9.3,
           highlights={(2, 3): GREEN, (3, 3): RED_HDR, (4, 3): GREEN, (5, 3): GREEN})

    cx, cy, cw = _card(ax, 0.025, 0.06, 0.44, 0.40, "Giải thích hiện tượng sụp đổ & bước nhảy PCA", "red")
    _bullets(ax, cx, cy, cw, [
        "GaussianNB giả định các đặc trưng độc lập có điều kiện và chuẩn theo từng lớp. Thực tế các biến đếm quân/ô kiểm soát lệch và tương quan mạnh.",
        "Ở 4 khoảng gốc, NB dồn dự đoán về một lớp (Macro-F1 tụt còn 0,102).",
        "Sau PCA k = 11, các thành phần trực giao khử tương quan tuyến tính giúp F1 tăng hơn gấp đôi lên 0,223 (tuy không tương quan toàn cục chưa đồng nghĩa độc lập có điều kiện)."
    ], fontsize=9.8, line_step=0.024, item_gap=0.007)

    _image(fig, ax, "outputs/slides/slide11_naive_bayes_4_muc_goc.png", 0.48, 0.29, 0.245, 0.45,
           "NB gốc (4 mức):\ndồn về 1 lớp")
    _image(fig, ax, "outputs/slides/slide11_naive_bayes_4_muc_pca.png", 0.735, 0.29, 0.245, 0.45,
           "NB + PCA 11 (4 mức):\ndự đoán phân bố đều hơn")
    slides.append(fig)

    # ------------------------------------------------------------------
    # SLIDE 12: Tổng hợp kết quả & Bộ Notebook thực nghiệm (Ngọc)
    # ------------------------------------------------------------------
    fig, ax = _new_slide("Tổng hợp kết quả thực nghiệm & tái lập Notebook", 12)
    cx, cy, cw = _card(ax, 0.025, 0.50, 0.455, 0.37, "Kết quả tốt nhất trên 3 nhánh (Val 20%)", "blue")
    _table(ax, cx, cy, cw,
           ["Nhánh bài toán", "Mô hình tốt nhất", "Chỉ số chính"],
           [
               ["Hồi quy", "Random Forest (1-SE)", "RMSE 500,2 | R² = 0,145"],
               ["Phân loại (3/4 lớp)", "Logistic Regression", "F1 = 0,396 / 0,316"],
               ["Phân cụm", "K-Means / GMM", "Sil 0,210 / η² < 1%"],
           ],
           col_widths=[cw * 0.30, cw * 0.34, cw * 0.36], row_h=0.039, fontsize=9.6,
           highlights={(0, 2): GREEN, (1, 2): GREEN})
    _bullets(ax, cx, cy - 0.18, cw, [
        "Kiểm định phần dư theo đầu vào: MLP và RF loại bỏ hầu hết cấu trúc phi tuyến mà Ridge bỏ sót."
    ], fontsize=9.8, line_step=0.024)

    cx, cy, cw = _card(ax, 0.025, 0.06, 0.455, 0.41, "Mã nguồn chuẩn hóa & 4 Jupyter Notebooks", "blue")
    _bullets(ax, cx, cy, cw, [
        "01_tien_xu_ly_eda_giam_chieu.ipynb: chuẩn hóa, PC1–PC6, SV1–SV6, tương quan Rating.",
        "02_phan_cum_kmeans_gmm.ipynb: K-Means, GMM, đầy đủ chỉ số Silhouette/DB/CH/η²/ANOVA.",
        "03_hoi_quy_va_phan_du.ipynb: OLS/Ridge, RF, MLP (3 tỷ lệ) & phần dư theo đầu vào.",
        "04_phan_loai_va_tong_hop.ipynb: phân cụm 1D đầu ra, NB/Logistic & bảng tổng hợp (28/28 unit tests OK)."
    ], fontsize=9.6, line_step=0.023, item_gap=0.006)

    _image(fig, ax, "outputs/slides/slide12_so_sanh_rmse_hoi_quy.png", 0.50, 0.18, 0.48, 0.66,
           "So sánh RMSE validation 20% giữa các mô hình hồi quy và biểu diễn")
    slides.append(fig)

    # ------------------------------------------------------------------
    # SLIDE 13: Kết luận, Hạn chế & Hướng phát triển (Ngọc)
    # ------------------------------------------------------------------
    fig, ax = _new_slide("Kết luận, hạn chế và hướng phát triển", 13)
    cx, cy, cw = _card(ax, 0.04, 0.50, 0.92, 0.36, "Kết luận cốt lõi (phạm vi 34 đặc trưng tĩnh, mẫu 20.000)", "blue")
    _bullets(ax, cx, cy, cw, [
        "Quy trình chuẩn chống rò rỉ (PuzzleFEN, chia theo GameUrl, fit trên train) cho phép đánh giá công bằng 3 họ hồi quy, 2 họ phân loại và 2 họ phân cụm.",
        "Mô hình phi tuyến (RF R² = 0,145; MLP R² = 0,120) vượt trội mô hình tuyến tính (Ridge R² = 0,061) và triệt tiêu gần như hoàn toàn tương quan phần dư theo các đầu vào tĩnh.",
        "Giảm chiều không giám sát (PCA/SVD 1/3 chiều) làm giảm hiệu năng hầu hết mô hình vì phương sai đầu vào phản ánh giai đoạn ván, không phản ánh độ khó — ngoại trừ Naive Bayes 4 lớp."
    ], fontsize=11.5, line_step=0.032, item_gap=0.014, wrap_chars=96)

    cx, cy, cw = _card(ax, 0.04, 0.16, 0.92, 0.31, "Hạn chế & Hướng phát triển", "red")
    _bullets(ax, cx, cy, cw, [
        "Hạn chế: đặc trưng đếm quân tĩnh chưa phản ánh chiều sâu tính toán lời giải (nước yên lặng, hy sinh); mẫu 20.000 bài chưa tách tập test độc lập riêng.",
        "Hướng tới: biểu diễn lưới bàn cờ 8×8×12 kết hợp mạng CNN; thêm chênh lệch đánh giá giữa nước tốt nhất và nước thứ hai từ chess engine trên thế cờ người giải."
    ], fontsize=11.5, line_step=0.032, item_gap=0.014, wrap_chars=96)

    ax.text(0.5, 0.095, "Cảm ơn thầy và các bạn đã lắng nghe!  —  Nhóm em xin phép nhận câu hỏi.",
            color=NAVY, fontsize=15, fontweight="bold", ha="center", va="center")
    slides.append(fig)

    # Save previews & PDFs
    for idx, fig in enumerate(slides, 1):
        fig.savefig(preview_dir / f"slide_{idx:02d}.png", dpi=140)

    first_pdf = Path(pdf_paths[0])
    first_pdf.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(first_pdf) as pdf:
        for fig in slides:
            pdf.savefig(fig, dpi=180)
    for fig in slides:
        plt.close(fig)

    written = [str(first_pdf)]
    for extra_path in pdf_paths[1:]:
        extra = Path(extra_path)
        extra.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copy2(first_pdf, extra)
            written.append(str(extra))
        except PermissionError:
            fallback = extra.with_name(f"{extra.stem}_new{extra.suffix}")
            shutil.copy2(first_pdf, fallback)
            print(f"CẢNH BÁO: {extra} đang mở nên không ghi đè trực tiếp; đã lưu bản mới tại {fallback}")
            written.append(str(fallback))

    print(f"Đã tạo {len(slides)} slide vào: {', '.join(written)}")
    return len(slides)


# %%
def main(argv=None):
    parser = argparse.ArgumentParser(description="Tạo bộ slide PDF mới từ kết quả thực nghiệm.")
    parser.add_argument("--outputs", nargs="+",
                        default=["nop_bai/NguyenQuocDoanh_3_presentation.pdf", "slide_ml.pdf"])
    parser.add_argument("--preview-dir", default="outputs/slides_preview")
    args, _ = parser.parse_known_args(argv)
    return build_all_slides(args.outputs, args.preview_dir)


if __name__ == "__main__":
    main()
