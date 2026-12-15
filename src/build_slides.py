# %%
"""Tạo bộ 13 slide thuyết trình chuẩn 16:9 (vector PDF) với kiểu chữ hiện đại.

Quy trình:
1. Sinh tệp HTML/CSS 16:9 tại nop_bai/build/presentation.html (font Be Vietnam Pro + JetBrains Mono,
   fallback Segoe UI Variable / Segoe UI).
2. Kết xuất sang vector PDF bằng Microsoft Edge headless:
   - nop_bai/NguyenQuocDoanh_3_presentation.pdf
   - slide_ml.pdf (bản đồng bộ ở thư mục gốc)
"""
import argparse
import html
import os
import shutil
import subprocess
import tempfile
from pathlib import Path


EDGE_CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    "msedge",
]

CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:ital,wght@0,400;0,500;0,600;0,700;0,800;1,400&family=JetBrains+Mono:wght@500;600&display=swap');

@page {
  size: 13.333in 7.5in;
  margin: 0;
}

* {
  box-sizing: border-box;
  margin: 0;
  padding: 0;
  -webkit-print-color-adjust: exact !important;
  print-color-adjust: exact !important;
}

html, body {
  width: 1280px;
  background: #e2e8f0;
  font-family: 'Be Vietnam Pro', 'Segoe UI Variable', 'Segoe UI', -apple-system, BlinkMacSystemFont, sans-serif;
  color: #0f172a;
  font-variant-numeric: tabular-nums;
}

@media print {
  html, body {
    width: 13.333in;
    background: #ffffff;
  }
}

.slide {
  position: relative;
  width: 1280px;
  height: 720px;
  background: #ffffff;
  overflow: hidden;
  display: flex;
  flex-direction: column;
  page-break-after: always;
  break-after: page;
}

.slide:last-child {
  page-break-after: auto;
  break-after: auto;
}

/* Top gradient accent bar */
.top-stripe {
  height: 5px;
  width: 100%;
  background: linear-gradient(90deg, #1e3a8a 0%, #0284c7 62%, #059669 100%);
  flex-shrink: 0;
}

/* Standard slide header */
.slide-hdr {
  padding: 16px 40px 10px;
  display: flex;
  justify-content: space-between;
  align-items: flex-end;
  border-bottom: 1px solid #e2e8f0;
  flex-shrink: 0;
}

.hdr-left {
  display: flex;
  flex-direction: column;
  gap: 3px;
}

.eyebrow {
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  color: #0284c7;
}

.slide-title {
  font-size: 23px;
  font-weight: 800;
  letter-spacing: -0.015em;
  color: #0f172a;
  line-height: 1.18;
}

.speaker-pill {
  font-size: 11px;
  font-weight: 600;
  color: #334155;
  background: #f1f5f9;
  border: 1px solid #cbd5e1;
  border-radius: 999px;
  padding: 4px 12px;
  white-space: nowrap;
}

/* Body grid area */
.slide-body {
  flex: 1;
  min-height: 0;
  padding: 14px 40px 10px;
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.cols {
  flex: 1;
  min-height: 0;
  display: grid;
  gap: 18px;
}

.cols-48-52 { grid-template-columns: 47fr 53fr; }
.cols-46-54 { grid-template-columns: 46fr 54fr; }
.cols-50-50 { grid-template-columns: 1fr 1fr; }
.cols-45-55 { grid-template-columns: 45fr 55fr; }

.stack {
  display: flex;
  flex-direction: column;
  gap: 10px;
  min-height: 0;
}

/* Cards */
.card {
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  border-radius: 10px;
  padding: 12px 15px;
  display: flex;
  flex-direction: column;
  gap: 7px;
}

.card.blue { border-top: 3px solid #1d4ed8; }
.card.cyan { border-top: 3px solid #0284c7; }
.card.green { background: #f2fbf6; border-color: #bbf7d0; border-top: 3px solid #059669; }
.card.rose { background: #fff7f7; border-color: #fecaca; border-top: 3px solid #dc2626; }
.card.amber { background: #fffbeb; border-color: #fde68a; border-top: 3px solid #d97706; }

.card-title {
  font-size: 13.5px;
  font-weight: 700;
  color: #0f172a;
  letter-spacing: -0.01em;
  display: flex;
  align-items: center;
  gap: 7px;
}

.dot {
  width: 8px;
  height: 8px;
  border-radius: 2px;
  display: inline-block;
  flex-shrink: 0;
}
.blue .dot { background: #1d4ed8; }
.cyan .dot { background: #0284c7; }
.green .dot { background: #059669; }
.rose .dot { background: #dc2626; }
.amber .dot { background: #d97706; }

/* Bullet lists */
ul.clean {
  list-style: none;
  display: flex;
  flex-direction: column;
  gap: 7px;
}

ul.clean li {
  position: relative;
  padding-left: 15px;
  font-size: 12px;
  line-height: 1.48;
  color: #1e293b;
}

ul.clean li::before {
  content: "";
  position: absolute;
  left: 0;
  top: 7px;
  width: 5px;
  height: 5px;
  border-radius: 50%;
  background: #0284c7;
}

.rose ul.clean li::before { background: #dc2626; }
.green ul.clean li::before { background: #059669; }
.amber ul.clean li::before { background: #d97706; }

ul.clean.lg li {
  font-size: 13.4px;
  line-height: 1.54;
}

strong.k {
  color: #0f172a;
  font-weight: 700;
}

code {
  font-family: 'JetBrains Mono', 'Consolas', monospace;
  font-size: 0.91em;
  background: #e2e8f0;
  color: #0f172a;
  padding: 1px 4px;
  border-radius: 4px;
}

/* KPI strip */
.kpis {
  display: grid;
  gap: 8px;
}
.kpis-2 { grid-template-columns: repeat(2, 1fr); }
.kpis-3 { grid-template-columns: repeat(3, 1fr); }
.kpis-4 { grid-template-columns: repeat(4, 1fr); }

.kpi {
  background: #ffffff;
  border: 1px solid #e2e8f0;
  border-radius: 8px;
  padding: 8px 11px;
}

.kpi-val {
  font-size: 18px;
  font-weight: 800;
  color: #1e3a8a;
  letter-spacing: -0.02em;
  line-height: 1.15;
}
.kpi-val.emerald { color: #047857; }
.kpi-val.crimson { color: #b91c1c; }

.kpi-lbl {
  margin-top: 2px;
  font-size: 10px;
  font-weight: 500;
  color: #475569;
  line-height: 1.25;
}

/* Tables */
table.data {
  width: 100%;
  border-collapse: collapse;
  font-size: 11px;
  background: #ffffff;
  border: 1px solid #e2e8f0;
  border-radius: 8px;
  overflow: hidden;
}

table.data th {
  background: #f1f5f9;
  color: #0f172a;
  font-weight: 700;
  text-align: left;
  padding: 6px 9px;
  border-bottom: 1.5px solid #cbd5e1;
  font-size: 10.6px;
}

table.data td {
  padding: 5.5px 9px;
  border-bottom: 1px solid #f1f5f9;
  color: #1e293b;
  vertical-align: middle;
}

table.data tr:last-child td {
  border-bottom: none;
}

table.data tr:nth-child(even) td {
  background: #f8fafc;
}

table.data th.num, table.data td.num {
  text-align: right;
  font-variant-numeric: tabular-nums;
}

table.data td.best {
  color: #047857;
  font-weight: 700;
  background: #ecfdf5 !important;
}

table.data td.warn {
  color: #b91c1c;
  font-weight: 700;
  background: #fef2f2 !important;
}

.note-line {
  font-size: 10.6px;
  color: #334155;
  line-height: 1.4;
}

/* Pipeline steps */
.pipeline {
  display: grid;
  grid-template-columns: 1fr auto 1fr auto 1fr;
  align-items: center;
  gap: 8px;
  flex-shrink: 0;
}

.pipe-step {
  background: #f8fafc;
  border: 1px solid #cbd5e1;
  border-left: 4px solid #1d4ed8;
  border-radius: 8px;
  padding: 7px 12px;
  font-size: 11px;
  font-weight: 600;
  color: #0f172a;
  line-height: 1.3;
}

.pipe-step.final {
  background: #ecfdf5;
  border-color: #86efac;
  border-left-color: #059669;
}

.pipe-arrow {
  font-size: 16px;
  font-weight: 800;
  color: #0284c7;
}

/* Figure containers */
.fig-card {
  background: #ffffff;
  border: 1px solid #e2e8f0;
  border-radius: 10px;
  padding: 8px 10px 7px;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  min-height: 0;
  flex: 1;
}

.fig-card img {
  max-width: 100%;
  max-height: 100%;
  min-height: 0;
  object-fit: contain;
  display: block;
}

.fig-cap {
  margin-top: 4px;
  font-size: 10.3px;
  font-weight: 500;
  font-style: italic;
  color: #475569;
  text-align: center;
  flex-shrink: 0;
}

.fig-pair {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 10px;
  flex: 1;
  min-height: 0;
}

/* Footer */
.slide-ftr {
  height: 32px;
  padding: 0 40px;
  border-top: 1px solid #e2e8f0;
  background: #f8fafc;
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 10px;
  color: #64748b;
  flex-shrink: 0;
}

.page-num {
  font-weight: 700;
  color: #1e3a8a;
  font-size: 10.5px;
}

/* Cover slide */
.cover {
  background: linear-gradient(135deg, #0b132b 0%, #162447 52%, #1d3b8b 100%);
  color: #ffffff;
  justify-content: space-between;
}

.chess-grid {
  position: absolute;
  right: -40px;
  top: -40px;
  width: 520px;
  height: 520px;
  opacity: 0.06;
  background-image:
    linear-gradient(45deg, #ffffff 25%, transparent 25%),
    linear-gradient(-45deg, #ffffff 25%, transparent 25%),
    linear-gradient(45deg, transparent 75%, #ffffff 75%),
    linear-gradient(-45deg, transparent 75%, #ffffff 75%);
  background-size: 80px 80px;
  background-position: 0 0, 0 40px, 40px -40px, -40px 0;
  transform: rotate(12deg);
  pointer-events: none;
}

.cover-top {
  padding: 48px 64px 0;
  display: flex;
  justify-content: space-between;
  align-items: center;
  z-index: 2;
}

.course-badge {
  display: inline-block;
  font-size: 11.5px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #7dd3fc;
  background: rgba(56, 189, 248, 0.14);
  border: 1px solid rgba(125, 211, 252, 0.35);
  border-radius: 999px;
  padding: 6px 16px;
}

.cover-main {
  padding: 0 64px;
  z-index: 2;
  max-width: 1050px;
}

.cover-title {
  font-size: 42px;
  font-weight: 800;
  letter-spacing: -0.015em;
  line-height: 1.16;
  color: #ffffff;
  margin-bottom: 16px;
}

.cover code {
  background: rgba(56, 189, 248, 0.16);
  color: #bae6fd;
  border: 1px solid rgba(125, 211, 252, 0.28);
  padding: 1px 7px;
}

.cover-sub {
  font-size: 18px;
  font-weight: 400;
  line-height: 1.45;
  color: #cbd5e1;
  max-width: 820px;
}

.cover-accent {
  width: 76px;
  height: 5px;
  border-radius: 3px;
  background: linear-gradient(90deg, #38bdf8, #34d399);
  margin: 24px 0 0;
}

.cover-members {
  padding: 0 64px;
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 18px;
  z-index: 2;
}

.member-card {
  background: rgba(255, 255, 255, 0.08);
  border: 1px solid rgba(255, 255, 255, 0.18);
  border-radius: 12px;
  padding: 14px 18px;
}

.member-role {
  font-size: 10.5px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: #7dd3fc;
  margin-bottom: 4px;
}

.member-name {
  font-size: 16px;
  font-weight: 700;
  color: #ffffff;
}

.member-id {
  font-size: 12px;
  color: #cbd5e1;
  margin-top: 2px;
}

.cover-ftr {
  padding: 18px 64px;
  background: rgba(11, 19, 43, 0.55);
  border-top: 1px solid rgba(255, 255, 255, 0.12);
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 12.5px;
  color: #cbd5e1;
  z-index: 2;
}
"""


def _esc(text):
    return html.escape(str(text), quote=True)


def _img_uri(path: Path) -> str:
    return path.resolve().as_uri()


def _slide_wrap(num, total, eyebrow, title, speaker, body_html):
    return f"""
<section class="slide">
  <div class="top-stripe"></div>
  <header class="slide-hdr">
    <div class="hdr-left">
      <div class="eyebrow">{_esc(eyebrow)}</div>
      <h1 class="slide-title">{_esc(title)}</h1>
    </div>
    <div class="speaker-pill">{_esc(speaker)}</div>
  </header>
  <main class="slide-body">
    {body_html}
  </main>
  <footer class="slide-ftr">
    <span>Dự đoán độ khó bài tập cờ vua (Lichess) — Bài tập lớn Học máy · Nhóm 3</span>
    <span class="page-num">{num:02d} / {total:02d}</span>
  </footer>
</section>
"""


def _fig_card(img_path: Path, caption: str, max_img_h: int = 235) -> str:
    return (
        f'<div class="fig-card">'
        f'<img src="{_img_uri(img_path)}" alt="{_esc(caption)}" style="max-height:{max_img_h}px;" />'
        f'<div class="fig-cap">{_esc(caption)}</div>'
        f"</div>"
    )


def build_presentation_html(root: Path, html_path: Path) -> Path:
    total = 13
    slides = []

    # ------------------------------------------------------------------
    # SLIDE 1: Bìa (Doanh)
    # ------------------------------------------------------------------
    slides.append(f"""
<section class="slide cover">
  <div class="chess-grid"></div>
  <div class="cover-top">
    <span class="course-badge">Bài tập lớn môn Machine Learning · Nhóm 1 — Bài toán Hồi quy</span>
    <span style="font-size:12.5px;color:#cbd5e1;font-weight:600;">Lớp K96A5 Khoa học dữ liệu</span>
  </div>

  <div class="cover-main">
    <h1 class="cover-title">Dự đoán độ khó bài tập cờ vua<br/>trên nền tảng Lichess</h1>
    <p class="cover-sub">
      Phân tích 34 đặc trưng thế cờ trích xuất từ <code>PuzzleFEN</code>, giảm chiều dữ liệu, phân cụm không giám sát và đối chiếu toàn diện các mô hình hồi quy &amp; phân loại không rò rỉ.
    </p>
    <div class="cover-accent"></div>
  </div>

  <div class="cover-members">
    <div class="member-card">
      <div class="member-role">Nhóm trưởng · Slide 1–5</div>
      <div class="member-name">Nguyễn Quốc Doanh</div>
      <div class="member-id">MSV: 24001656 · Tiền xử lý, EDA, Ridge, Logistic</div>
    </div>
    <div class="member-card">
      <div class="member-role">Thành viên · Slide 6–8</div>
      <div class="member-name">Lường Tiến Dũng</div>
      <div class="member-id">MSV: 24001657 · Random Forest 1-SE, K-Means</div>
    </div>
    <div class="member-card">
      <div class="member-role">Thành viên · Slide 9–13</div>
      <div class="member-name">Trần Bảo Ngọc</div>
      <div class="member-id">MSV: 24001691 · MLP, GMM, Naive Bayes</div>
    </div>
  </div>

  <footer class="cover-ftr">
    <span>Giảng viên hướng dẫn: <strong>Cao Văn Chung</strong> · Nhóm 3</span>
    <span>Tháng 12 năm 2026 · 01 / 13</span>
  </footer>
</section>
""")

    # ------------------------------------------------------------------
    # SLIDE 2: Dữ liệu, tiền xử lý và chống rò rỉ (Mục 1.1) - Doanh
    # ------------------------------------------------------------------
    s2 = f"""
<div class="pipeline">
  <div class="pipe-step"><strong>1.</strong> FEN gốc + nước 1 của <code>Moves</code> &rarr; <code>PuzzleFEN</code> (đúng thế cờ giải)</div>
  <div class="pipe-arrow">&rarr;</div>
  <div class="pipe-step"><strong>2.</strong> Trích <strong>34</strong> đặc trưng (<code>python-chess</code>) &rarr; <strong>35 cột</strong> Z-score</div>
  <div class="pipe-arrow">&rarr;</div>
  <div class="pipe-step final"><strong>3.</strong> Dự đoán <code>Rating</code> (Hồi quy) &amp; Chia 3–4 mức (Phân loại)</div>
</div>
<div class="cols cols-48-52">
  <div class="stack">
    <div class="kpis kpis-3">
      <div class="kpi"><div class="kpi-val">20.000</div><div class="kpi-lbl">Mẫu sạch (từ 6,15M bài gốc)</div></div>
      <div class="kpi"><div class="kpi-val">34 &rarr; 35</div><div class="kpi-lbl">Đặc trưng &rarr; sau One-Hot</div></div>
      <div class="kpi"><div class="kpi-val">399–3.065</div><div class="kpi-lbl">Rating (TB 1.465, ĐLC 547)</div></div>
    </div>
    <div class="card blue">
      <div class="card-title"><span class="dot"></span>Tiền xử lý &amp; chuẩn hóa (Mục 1.1)</div>
      <ul class="clean">
        <li>Lấy mẫu ngẫu nhiên đều 20.000 dòng (<code>seed = 42</code>), làm sạch 6 bước còn nguyên <strong>20.000 dòng hợp lệ</strong>.</li>
        <li>Đầu vào gồm biến đếm quân, chỉ số giai đoạn ván, nước chiếu/bắt quân, an toàn vua và bên tới lượt (<code>turn</code>).</li>
        <li>Chuẩn hóa Z-score (TB = 0, ĐLC = 1) fit trên train; lưu bảng thống kê trước và sau chuẩn hóa.</li>
      </ul>
    </div>
    <div class="card rose" style="flex:1;">
      <div class="card-title"><span class="dot"></span>Chống rò rỉ dữ liệu 3 lớp</div>
      <ul class="clean">
        <li>Đẩy đúng nước thiết lập đầu tiên để lấy <code>PuzzleFEN</code>; loại bỏ lời giải, <code>Themes</code>, <code>NbPlays</code>, <code>Popularity</code>.</li>
        <li>Chia nhóm theo ván gốc <code>GameUrl</code> (80/20, 70/30, 60/40): <strong class="k">giao mã ván và thế cờ = 0</strong>.</li>
        <li>Mọi phép fit (Scaler, PCA/SVD, ngưỡng phân lớp, 5-fold <code>GroupKFold</code>) chỉ thực hiện trên train.</li>
      </ul>
    </div>
  </div>
  <div class="stack">
    {_fig_card(root / "outputs/eda/rating_distribution.png", "Phân bố Rating mẫu 20.000 bài theo bên tới lượt (trắng / đen)", max_img_h=470)}
  </div>
</div>
"""
    slides.append(_slide_wrap(2, total, "Phần 1 · Dữ liệu & Tiền xử lý — Mục 1.1",
                              "Dữ liệu đầu vào, chuẩn hóa và quy trình chống rò rỉ", "Nguyễn Quốc Doanh", s2))

    # ------------------------------------------------------------------
    # SLIDE 3: EDA, PCA vs SVD chưa tâm hóa (Mục 1.2) - Doanh
    # ------------------------------------------------------------------
    s3 = f"""
<div class="cols cols-46-54">
  <div class="stack">
    <div class="kpis kpis-2">
      <div class="kpi"><div class="kpi-val">73,0%</div><div class="kpi-lbl">Phương sai giữ lại PCA (k=11)</div></div>
      <div class="kpi"><div class="kpi-val">71,0%</div><div class="kpi-lbl">Phương sai giữ lại SVD (k=11)</div></div>
    </div>
    <div class="card blue">
      <div class="card-title"><span class="dot"></span>So sánh PCA vs TruncatedSVD (chưa tâm hóa)</div>
      <table class="data">
        <thead><tr><th>Chỉ số (fit trên train)</th><th class="num">PCA</th><th class="num">SVD chưa tâm</th></tr></thead>
        <tbody>
          <tr><td>Phương sai ở k=1 / k=4</td><td class="num">31,5% / 49,6%</td><td class="num">19,4% / 46,5%</td></tr>
          <tr><td>Phương sai ở k=11 (1/3 chiều)</td><td class="num best">73,0%</td><td class="num">71,0%</td></tr>
          <tr><td>Không tái tạo ở k=11 (val)</td><td class="num best">26,9%</td><td class="num">29,1%</td></tr>
          <tr><td>Số chiều để khớp PCA k=11</td><td class="num">11</td><td class="num">12</td></tr>
        </tbody>
      </table>
      <p class="note-line">73,0% là phương sai <strong>đầu vào</strong>, không phải thông tin Rating; SVD chưa tâm hóa dành trục đầu cho vector trung bình.</p>
    </div>
    <div class="card rose" style="flex:1;">
      <div class="card-title"><span class="dot"></span>Tương quan với đầu ra Rating (Validation 20%)</div>
      <ul class="clean">
        <li>Đơn biến gốc rất yếu: |Spearman &rho;| &le; 0,10 (cao nhất: <code>material_balance_to_move</code> +0,093; <code>in_check</code> +0,071).</li>
        <li>6 thành phần đầu gần phẳng theo Rating: PC1 (31,5% var) chỉ đạt Pearson r = &minus;0,009 (p = 0,57); SV1–SV6 có |r| &le; 0,041.</li>
        <li>PC6 (chỉ 3,6% var) lại có r = +0,123 (p = 6e&minus;15) &rarr; giảm chiều không giám sát bỏ sót tín hiệu dự đoán.</li>
      </ul>
    </div>
  </div>
  <div class="stack">
    {_fig_card(root / "outputs/eda/pc_rating_linear_relation.png", "Quan hệ tuyến tính của PC1–PC6 với Rating trên tập validation", max_img_h=228)}
    {_fig_card(root / "outputs/eda/pca_components_by_rating.png", "Chiếu 6 thành phần PC1–PC6: các mức độ khó đan xen", max_img_h=205)}
  </div>
</div>
"""
    slides.append(_slide_wrap(3, total, "Phần 1 · Phân tích & Giảm chiều — Mục 1.2",
                              "EDA, giảm chiều PCA vs SVD chưa tâm hóa", "Nguyễn Quốc Doanh", s3))

    # ------------------------------------------------------------------
    # SLIDE 4: OLS & Ridge + Phần dư theo đầu vào (Mục 1.4a, 1.4b) - Doanh
    # ------------------------------------------------------------------
    s4 = f"""
<div class="cols cols-46-54">
  <div class="stack">
    <div class="kpis kpis-2">
      <div class="kpi"><div class="kpi-val emerald">524,2</div><div class="kpi-lbl">RMSE tốt nhất OLS/Ridge (val 20%)</div></div>
      <div class="kpi"><div class="kpi-val">0,061</div><div class="kpi-lbl">R² cao nhất của mô hình tuyến tính</div></div>
    </div>
    <div class="card blue">
      <div class="card-title"><span class="dot"></span>Hiệu năng OLS &amp; Ridge (3 tỷ lệ &amp; giảm chiều)</div>
      <table class="data">
        <thead><tr><th>Cấu hình</th><th class="num">RMSE val</th><th class="num">R² val</th></tr></thead>
        <tbody>
          <tr><td>Baseline trung bình (val 20%)</td><td class="num">540,8</td><td class="num">0,000</td></tr>
          <tr><td>OLS / Ridge gốc (val 20%)</td><td class="num best">524,2</td><td class="num best">0,061</td></tr>
          <tr><td>Ridge + PCA / SVD k=11 (val 20%)</td><td class="num">532,8</td><td class="num">0,029 / 0,030</td></tr>
          <tr><td>Ridge gốc (val 30% / 40%)</td><td class="num">526,2 / 529,5</td><td class="num">0,054 / 0,052</td></tr>
        </tbody>
      </table>
      <p class="note-line">Underfit rõ rệt (RMSE train 532,2 &approx; val 524,2; CV phẳng khi &alpha; &le; 10²); hệ số lớn nhất chỉ mang ý nghĩa xu hướng.</p>
    </div>
    <div class="card rose" style="flex:1;">
      <div class="card-title"><span class="dot"></span>Mục 1.4(b): Phần dư vs Đầu vào (Validation 20%)</div>
      <ul class="clean">
        <li>Phần dư co mạnh về trung bình: nhóm Rating thấp bị đoán cao hơn <strong>762 điểm</strong>; nhóm cao bị đoán thấp hơn <strong>936 điểm</strong>.</li>
        <li>Pearson r gần 0 (|r| &le; 0,042), NHƯNG Spearman &rho; vẫn có ý nghĩa ở <code>white_attacked_squares</code> (&rho; = +0,056, p = 0,0004) &amp; <code>phase_material</code> (&rho; = +0,046).</li>
        <li><strong>Kết luận:</strong> mô hình tuyến tính chưa phù hợp vì còn sót cấu trúc phi tuyến trong phần dư.</li>
      </ul>
    </div>
  </div>
  <div class="stack">
    {_fig_card(root / "outputs/slides/slide04_ridge_phan_du_theo_rating.png", "Phần dư Ridge theo 10 nhóm Rating thực tế trên validation", max_img_h=228)}
    {_fig_card(root / "outputs/linear/ridge_residuals_vs_inputs.png", "Tương quan phần dư Ridge với 6 đầu vào nổi bật (biên độ TB nhóm ~205)", max_img_h=205)}
  </div>
</div>
"""
    slides.append(_slide_wrap(4, total, "Phần 1 · Hồi quy tuyến tính — Mục 1.4(a) & 1.4(b)",
                              "OLS & Ridge: hiệu năng và kiểm định phần dư theo đầu vào", "Nguyễn Quốc Doanh", s4))

    # ------------------------------------------------------------------
    # SLIDE 5: Chia nhãn Rating & Logistic Regression (Mục 1.4c) - Doanh
    # ------------------------------------------------------------------
    s5 = f"""
<div class="cols cols-48-52">
  <div class="stack">
    <div class="card blue">
      <div class="card-title"><span class="dot"></span>Phân cụm 1D đầu ra vs Chia khoảng cân bằng (Train 80%)</div>
      <table class="data">
        <thead><tr><th>Cách chia</th><th>Ngưỡng cắt</th><th class="num">Tỷ lệ min/max</th></tr></thead>
        <tbody>
          <tr><td>3 lớp: K-Means / GMM 1D</td><td>[1234; 1881] / [1264; 1862]</td><td class="num">0,619 / 0,611</td></tr>
          <tr><td>3 lớp: Phân vị cân bằng</td><td>[1154; 1699]</td><td class="num best">0,999 (~5.333/lớp)</td></tr>
          <tr><td>4 lớp: K-Means / GMM 1D</td><td>[1027; 1507; 2045]</td><td class="num">0,547 / 0,644</td></tr>
          <tr><td>4 lớp: Phân vị cân bằng</td><td>[1036; 1409; 1865]</td><td class="num best">0,995 (~4.000/lớp)</td></tr>
        </tbody>
      </table>
      <p class="note-line">Phân cụm 1D bị lệch cỡ do Rating lệch phải; kết hợp ngưỡng phân vị trên train giúp cân bằng mẫu giữa các lớp.</p>
    </div>
    <div class="card cyan" style="flex:1;">
      <div class="card-title"><span class="dot"></span>Logistic Regression (Softmax, GroupKFold)</div>
      <table class="data">
        <thead><tr><th>Bài toán (val 20%)</th><th class="num">Lớp đông nhất</th><th class="num">Acc (gốc / PCA)</th><th class="num">Macro-F1 (gốc / PCA)</th></tr></thead>
        <tbody>
          <tr><td>3 khoảng</td><td class="num">0,329</td><td class="num best">0,405 / 0,380</td><td class="num best">0,396 / 0,375</td></tr>
          <tr><td>4 khoảng</td><td class="num">0,248</td><td class="num">0,323 / 0,310</td><td class="num best">0,316 / 0,306</td></tr>
        </tbody>
      </table>
      <ul class="clean" style="margin-top:4px;">
        <li>Ổn định qua cả 3 tỷ lệ 20/30/40% (F1 0,396–0,399 ở 3 lớp; 0,316–0,317 ở 4 lớp), hơn baseline ~7,5 điểm phần trăm và <strong>không overfit</strong>.</li>
        <li>Lớp <em>Vừa</em> khó nhận diện nhất (đúng 24%: 321/1.336 bài), dễ bị đẩy sang Dễ hoặc Khó.</li>
      </ul>
    </div>
  </div>
  <div class="stack">
    {_fig_card(root / "outputs/classification/rating_binning_clustering.png", "Đối chiếu ranh giới phân cụm 1D (K-Means/GMM) và ngưỡng cân bằng mẫu", max_img_h=228)}
    {_fig_card(root / "outputs/slides/slide05_logistic_ma_tran_nham_lan_3_muc.png", "Ma trận nhầm lẫn Logistic 3 mức trên tập validation 20%", max_img_h=205)}
  </div>
</div>
"""
    slides.append(_slide_wrap(5, total, "Phần 1 · Phân loại Logistic — Mục 1.4(c)",
                              "Chuyển bài toán phân loại & Logistic Regression", "Nguyễn Quốc Doanh", s5))

    # ------------------------------------------------------------------
    # SLIDE 6: Random Forest Tuning 1-SE & Feature Importance - Dũng
    # ------------------------------------------------------------------
    s6 = f"""
<div class="cols cols-46-54">
  <div class="stack">
    <div class="kpis kpis-3">
      <div class="kpi"><div class="kpi-val emerald">500,2</div><div class="kpi-lbl">RMSE val (tốt nhất)</div></div>
      <div class="kpi"><div class="kpi-val emerald">0,145</div><div class="kpi-lbl">R² val (gấp 2,4× Ridge)</div></div>
      <div class="kpi"><div class="kpi-val">9,7</div><div class="kpi-lbl">Gap Train–Val sau 1-SE</div></div>
    </div>
    <div class="card blue">
      <div class="card-title"><span class="dot"></span>Tuning GroupKFold 5 fold &amp; Quy tắc 1-SE</div>
      <ul class="clean">
        <li>Thử 20 cấu hình trên train; cây sâu không giới hạn bị overfit nặng (RMSE train 188,4 vs CV 508,2).</li>
        <li>Quy tắc 1-SE chọn cấu hình hiệu chỉnh: <code>100 cây</code>, <code>max_depth = 8</code>, <code>min_samples_leaf = 20</code>, <code>max_features = 1.0</code>.</li>
        <li>Giảm chênh lệch train–val xuống chỉ còn <strong>9,7 điểm RMSE</strong> (490,5 vs 500,2); MAE val = 413,0.</li>
      </ul>
    </div>
    <div class="card green" style="flex:1;">
      <div class="card-title"><span class="dot"></span>Hiệu năng qua 3 tỷ lệ chia Train / Validation</div>
      <table class="data">
        <thead><tr><th>Mô hình / Tỷ lệ</th><th class="num">RMSE train</th><th class="num">RMSE val</th><th class="num">R² val</th></tr></thead>
        <tbody>
          <tr><td>Baseline trung bình (20%)</td><td class="num">547,9</td><td class="num">540,8</td><td class="num">0,000</td></tr>
          <tr><td>Ridge gốc (20%)</td><td class="num">532,2</td><td class="num">524,2</td><td class="num">0,061</td></tr>
          <tr><td>RF 1-SE (val 20%)</td><td class="num">490,5</td><td class="num best">500,2</td><td class="num best">0,145</td></tr>
          <tr><td>RF 1-SE (val 30%)</td><td class="num">489,3</td><td class="num">501,8</td><td class="num">0,140</td></tr>
          <tr><td>RF 1-SE (val 40%)</td><td class="num">487,0</td><td class="num">505,5</td><td class="num">0,136</td></tr>
        </tbody>
      </table>
    </div>
  </div>
  <div class="stack">
    {_fig_card(root / "outputs/slides/slide06_rf_do_quan_trong_dac_trung.png", "Permutation importance trên validation: số nước chiếu hợp lệ (checking_moves) dẫn đầu", max_img_h=475)}
  </div>
</div>
"""
    slides.append(_slide_wrap(6, total, "Phần 2 · Hồi quy phi tuyến — Mục 1.4(a)",
                              "Random Forest: hiệu chỉnh 1-SE và đặc trưng quan trọng", "Lường Tiến Dũng", s6))

    # ------------------------------------------------------------------
    # SLIDE 7: RF trên PCA/SVD & Phần dư theo đầu vào - Dũng
    # ------------------------------------------------------------------
    s7 = f"""
<div class="cols cols-46-54">
  <div class="stack">
    <div class="card blue">
      <div class="card-title"><span class="dot"></span>So sánh biểu diễn dữ liệu (Validation 20%)</div>
      <table class="data">
        <thead><tr><th>Biểu diễn</th><th class="num">RMSE val</th><th class="num">R² val</th></tr></thead>
        <tbody>
          <tr><td>Đặc trưng gốc (35 chiều)</td><td class="num best">500,2</td><td class="num best">0,145</td></tr>
          <tr><td>PCA (k = 11, 1/3 chiều)</td><td class="num">516,0</td><td class="num">0,090</td></tr>
          <tr><td>SVD chưa tâm (k = 11)</td><td class="num">513,9</td><td class="num">0,097</td></tr>
          <tr><td>PCA (k = 34, ~100% var)</td><td class="num">512,3</td><td class="num">0,103</td></tr>
        </tbody>
      </table>
      <p class="note-line">Tại val 30%/40%, đặc trưng gốc vẫn dẫn đầu (501,8 / 505,5) so với PCA k=11 (516,0 / 519,0) và SVD k=11 (516,3 / 519,8).</p>
    </div>
    <div class="card rose" style="flex:1;">
      <div class="card-title"><span class="dot"></span>Vì sao PCA làm giảm lực chia cây &amp; Phần dư (Mục 1.4b)</div>
      <ul class="clean">
        <li>Cây quyết định cắt song song từng trục gốc; phép xoay PCA trộn tuyến tính các biến làm mất ngưỡng cắt trực tiếp trên <code>checking_moves</code> (nhận xét cho cấu hình RF 1-SE hiện tại).</li>
        <li>Kiểm định phần dư vs đầu vào: biên độ lệch trung bình theo <code>phase_material</code> giảm gần một nửa so với Ridge (từ <strong>203 &rarr; 118 điểm</strong>), |r| &le; 0,041 và |&rho;| &le; 0,044.</li>
        <li>RF nắm bắt tốt tương tác phi tuyến của thế cờ; phần sai số còn lại chủ yếu đến từ việc thiếu chiều sâu lời giải.</li>
      </ul>
    </div>
  </div>
  <div class="stack">
    {_fig_card(root / "outputs/slides/slide07_rf_pca_svd_theo_so_chieu.png", "Phương sai giữ lại và RMSE validation theo số chiều k", max_img_h=228)}
    {_fig_card(root / "outputs/random_forest_v4/rf_residuals_vs_inputs.png", "Tương quan phần dư Random Forest với các đầu vào nổi bật", max_img_h=205)}
  </div>
</div>
"""
    slides.append(_slide_wrap(7, total, "Phần 2 · Giảm chiều & Phần dư — Mục 1.4(a), 1.4(b)",
                              "Random Forest trên PCA/SVD & phần dư theo đầu vào", "Lường Tiến Dũng", s7))

    # ------------------------------------------------------------------
    # SLIDE 8: K-Means Phân nhóm thế cờ (Mục 1.3) - Dũng
    # ------------------------------------------------------------------
    s8 = f"""
<div class="cols cols-46-54">
  <div class="stack">
    <div class="kpis kpis-4">
      <div class="kpi"><div class="kpi-val">0,210</div><div class="kpi-lbl">Silhouette (val)</div></div>
      <div class="kpi"><div class="kpi-val">1,665</div><div class="kpi-lbl">Davies-Bouldin</div></div>
      <div class="kpi"><div class="kpi-val">786,5</div><div class="kpi-lbl">Calinski-Harabasz</div></div>
      <div class="kpi"><div class="kpi-val crimson">0,0018</div><div class="kpi-lbl">&eta;² theo Rating</div></div>
    </div>
    <div class="card blue">
      <div class="card-title"><span class="dot"></span>Chọn k = 3 trên không gian đầu vào đã chuẩn hóa</div>
      <table class="data">
        <thead><tr><th>Cụm</th><th>Giai đoạn ván</th><th class="num">Số bài train</th><th class="num">Rating TB (val)</th></tr></thead>
        <tbody>
          <tr><td>0</td><td>Trung cuộc</td><td class="num">9.965</td><td class="num">1.479</td></tr>
          <tr><td>1</td><td>Khai cuộc</td><td class="num">1.253</td><td class="num">1.400</td></tr>
          <tr><td>2</td><td>Tàn cuộc</td><td class="num">4.782</td><td class="num">1.450</td></tr>
        </tbody>
      </table>
      <p class="note-line">Đối chiếu đầu ra trên validation: ARI = 0,0014, NMI = 0,0019 (ANOVA p = 0,029).</p>
    </div>
    <div class="card amber" style="flex:1;">
      <div class="card-title"><span class="dot"></span>Ý nghĩa tâm cụm &amp; nhận xét định lượng</div>
      <ul class="clean">
        <li>Khai cuộc nhiều quân (vật chất trắng &approx; 34, fullmove &approx; 13); tàn cuộc ít quân (&approx; 10, fullmove &approx; 44); trung cuộc có số nước chiếu nhiều nhất (&approx; 2,3).</li>
        <li>Rating trung bình giữa 3 cụm chỉ chênh ~80 điểm trong khi độ lệch chuẩn nội cụm tới 490–585 điểm.</li>
        <li><strong>Kết luận:</strong> K-Means phân cụm rõ theo <em>giai đoạn ván cờ</em>, không tách được mức độ khó bài tập.</li>
      </ul>
    </div>
  </div>
  <div class="stack">
    {_fig_card(root / "outputs/clustering_v3/kmeans_k3_pca_validation.png", "K-Means k=3 và phân bố Rating trên không gian PC1–PC2 (validation)", max_img_h=228)}
    {_fig_card(root / "outputs/slides/slide08_kmeans_rating_theo_cum.png", "Phân bố Rating theo 3 cụm K-Means trên tập validation (η² = 0,0018)", max_img_h=205)}
  </div>
</div>
"""
    slides.append(_slide_wrap(8, total, "Phần 2 · Phân cụm dữ liệu — Mục 1.3",
                              "K-Means: phân nhóm thế cờ và đối chiếu độ khó", "Lường Tiến Dũng", s8))

    # ------------------------------------------------------------------
    # SLIDE 9: MLP & Tương quan phần dư (Mục 1.4a, 1.4b) - Ngọc
    # ------------------------------------------------------------------
    s9 = f"""
<div class="cols cols-46-54">
  <div class="stack">
    <div class="kpis kpis-2">
      <div class="kpi"><div class="kpi-val emerald">507,4</div><div class="kpi-lbl">RMSE val tốt nhất — MLP gốc 20%</div></div>
      <div class="kpi"><div class="kpi-val">0,120</div><div class="kpi-lbl">R² val (~2× Ridge, sau RF 0,145)</div></div>
    </div>
    <div class="card blue">
      <div class="card-title"><span class="dot"></span>Kiến trúc MLP (128, 64, 32) &amp; Hiệu năng 3 tỷ lệ</div>
      <table class="data">
        <thead><tr><th>Cấu hình</th><th class="num">RMSE train</th><th class="num">RMSE val</th><th class="num">R² val</th></tr></thead>
        <tbody>
          <tr><td>Gốc (val 20%)</td><td class="num">472,7</td><td class="num best">507,4</td><td class="num best">0,120</td></tr>
          <tr><td>PCA / SVD k=11 (val 20%)</td><td class="num">504,3 / 505,5</td><td class="num">513,5 / 514,6</td><td class="num">0,099 / 0,095</td></tr>
          <tr><td>Gốc (val 30% / 40%)</td><td class="num">506,2 / 501,2</td><td class="num">514,0 / 517,9</td><td class="num">0,098 / 0,093</td></tr>
        </tbody>
      </table>
      <p class="note-line">Áp dụng L2 (&alpha; = 10⁻⁴) + <code>early_stopping</code>; gap train–val = 34,7 điểm; đường học giảm đều 528,9 &rarr; 507,4 khi tăng mẫu.</p>
    </div>
    <div class="card green" style="flex:1;">
      <div class="card-title"><span class="dot"></span>Mục 1.4(b): Kiểm định phần dư MLP vs Đầu vào</div>
      <ul class="clean">
        <li>Phần dư theo Rating thực tế vẫn còn co về trung bình (&minus;655 nhóm dễ / +836 nhóm khó, nhẹ hơn Ridge).</li>
        <li>Trên <strong>toàn bộ 35 biến đầu vào</strong>, mọi tương quan với phần dư đều không có ý nghĩa thống kê (<strong>p &gt; 0,05</strong>): max |r| = 0,0242 (p = 0,13), max |&rho;| = 0,0303 (p = 0,055).</li>
        <li>MLP khai thác gần như triệt để thông tin phi tuyến sẵn có từ đầu vào tĩnh.</li>
      </ul>
    </div>
  </div>
  <div class="stack">
    {_fig_card(root / "outputs/mlp/mlp_learning_curve.png", "Đường học MLP: lỗi validation giảm đều từ 1.600 → 16.000 mẫu", max_img_h=228)}
    {_fig_card(root / "outputs/mlp/mlp_residuals_vs_inputs.png", "Phần dư MLP vs 6 đầu vào hàng đầu (p > 0,05 cho mọi đặc trưng)", max_img_h=205)}
  </div>
</div>
"""
    slides.append(_slide_wrap(9, total, "Phần 3 · Mạng nơ-ron đa lớp — Mục 1.4(a), 1.4(b)",
                              "MLP: hiệu năng, đường học và kiểm định phần dư", "Trần Bảo Ngọc", s9))

    # ------------------------------------------------------------------
    # SLIDE 10: GMM & So sánh định lượng với K-Means (Mục 1.3) - Ngọc
    # ------------------------------------------------------------------
    s10 = f"""
<div class="cols cols-46-54">
  <div class="stack">
    <div class="card blue">
      <div class="card-title"><span class="dot"></span>Lựa chọn cấu hình GMM tối ưu theo BIC</div>
      <ul class="clean">
        <li>Khảo sát lưới k = 2..8 &times; 4 dạng hiệp phương sai (<code>full</code>, <code>tied</code>, <code>diag</code>, <code>spherical</code>); dạng <code>full</code> vượt trội nhờ nắm bắt tương quan chặt giữa các biến.</li>
        <li>Chọn <strong>k = 8, full</strong> (BIC = &minus;1.568.550) — thấp nhất trong miền 2–8, nằm tại biên nên chưa khẳng định tối ưu toàn cục.</li>
      </ul>
    </div>
    <div class="card cyan" style="flex:1;">
      <div class="card-title"><span class="dot"></span>Đối chiếu định lượng trên Validation 20%</div>
      <table class="data">
        <thead><tr><th>Chỉ số (Validation 20%)</th><th class="num">K-Means (k=3)</th><th class="num">GMM (k=8)</th></tr></thead>
        <tbody>
          <tr><td>Silhouette (đầu vào, cao tốt hơn)</td><td class="num best">0,2097</td><td class="num">0,0705</td></tr>
          <tr><td>Davies-Bouldin (thấp tốt hơn)</td><td class="num best">1,6647</td><td class="num">2,3852</td></tr>
          <tr><td>Calinski-Harabasz (cao tốt hơn)</td><td class="num best">786,45</td><td class="num">338,31</td></tr>
          <tr><td>ARI (vs 3 khoảng Rating)</td><td class="num">0,0014</td><td class="num">0,0018</td></tr>
          <tr><td>NMI (vs 3 khoảng Rating)</td><td class="num">0,0019</td><td class="num">0,0041</td></tr>
          <tr><td>&eta;² Rating (tỷ lệ phương sai)</td><td class="num">0,0018</td><td class="num">0,0098</td></tr>
          <tr><td>ANOVA p-value (Rating theo cụm)</td><td class="num">0,0290</td><td class="num">1,7e&minus;6</td></tr>
        </tbody>
      </table>
      <p class="note-line">Cả hai đều phân cụm theo hình thái bàn cờ (đám mây liên tục), giải thích &lt; 1% phương sai Rating.</p>
    </div>
  </div>
  <div class="stack">
    {_fig_card(root / "outputs/clustering/gmm_clusters_pc_validation.png", "8 cụm GMM trên không gian PC1–PC2 (validation)", max_img_h=228)}
    {_fig_card(root / "outputs/slides/slide10_gmm_rating_theo_cum.png", "Phân bố Rating theo 8 cụm GMM (cụm 7 chỉ có 15 bài)", max_img_h=205)}
  </div>
</div>
"""
    slides.append(_slide_wrap(10, total, "Phần 3 · Phân cụm xác suất — Mục 1.3",
                              "GMM: mô hình hỗn hợp Gaussian và đối chiếu K-Means", "Trần Bảo Ngọc", s10))

    # ------------------------------------------------------------------
    # SLIDE 11: Gaussian Naive Bayes & Tác động ngược PCA (Mục 1.4c) - Ngọc
    # ------------------------------------------------------------------
    s11 = f"""
<div class="cols cols-48-52">
  <div class="stack">
    <div class="card blue">
      <div class="card-title"><span class="dot"></span>So sánh Gaussian Naive Bayes vs Logistic (Val)</div>
      <table class="data">
        <thead><tr><th>Mức</th><th>Mô hình</th><th class="num">Acc (20%)</th><th class="num">Macro-F1 (20% / 30% / 40%)</th></tr></thead>
        <tbody>
          <tr><td>3</td><td>NB (gốc)</td><td class="num">0,390</td><td class="num">0,387 / 0,383 / 0,386</td></tr>
          <tr><td>3</td><td>NB (PCA 11)</td><td class="num">0,362</td><td class="num">0,317 / 0,266 / 0,286</td></tr>
          <tr><td>3</td><td>Logistic (gốc)</td><td class="num best">0,405</td><td class="num best">0,396 / 0,399 / 0,396</td></tr>
          <tr><td>4</td><td>NB (gốc)</td><td class="num">0,248</td><td class="num warn">0,102 / 0,104 / 0,103</td></tr>
          <tr><td>4</td><td>NB (PCA 11)</td><td class="num">0,280</td><td class="num best">0,223 / 0,203 / 0,175</td></tr>
          <tr><td>4</td><td>Logistic (gốc)</td><td class="num best">0,323</td><td class="num best">0,316 / 0,316 / 0,317</td></tr>
        </tbody>
      </table>
    </div>
    <div class="card rose" style="flex:1;">
      <div class="card-title"><span class="dot"></span>Giải thích hiện tượng sụp đổ &amp; bước nhảy nhờ PCA</div>
      <ul class="clean">
        <li><code>GaussianNB</code> giả định các đặc trưng độc lập có điều kiện và phân bố chuẩn theo từng lớp; thực tế các biến đếm quân và ô kiểm soát lệch và tương quan mạnh.</li>
        <li>Ở bài toán <strong>4 khoảng gốc</strong>, mô hình dồn dự đoán về gần như một lớp duy nhất (Macro-F1 tụt xuống còn <strong>0,102</strong>).</li>
        <li>Sau <strong>PCA k = 11</strong>, các trục trực giao khử tương quan tuyến tính giúp F1 tăng hơn gấp đôi lên <strong>0,223</strong> (tuy không tương quan toàn cục chưa đồng nghĩa độc lập có điều kiện).</li>
      </ul>
    </div>
  </div>
  <div class="stack">
    <div class="kpis kpis-2" style="flex-shrink:0;">
      <div class="kpi"><div class="kpi-val crimson">0,102</div><div class="kpi-lbl">Macro-F1 NB gốc (4 mức — sụp đổ về 1 lớp)</div></div>
      <div class="kpi"><div class="kpi-val emerald">0,223 (+119%)</div><div class="kpi-lbl">Macro-F1 NB + PCA 11 (khử tương quan tuyến tính)</div></div>
    </div>
    <div class="fig-pair">
      {_fig_card(root / "outputs/slides/slide11_naive_bayes_4_muc_goc.png", "NB gốc (4 mức): dự đoán dồn về 1 lớp", max_img_h=345)}
      {_fig_card(root / "outputs/slides/slide11_naive_bayes_4_muc_pca.png", "NB + PCA 11 (4 mức): phân bố đều hơn", max_img_h=345)}
    </div>
  </div>
</div>
"""
    slides.append(_slide_wrap(11, total, "Phần 3 · Phân loại sinh — Mục 1.4(c)",
                              "Gaussian Naive Bayes & tác động ngược của giảm chiều PCA", "Trần Bảo Ngọc", s11))

    # ------------------------------------------------------------------
    # SLIDE 12: Tổng hợp kết quả & Bộ Notebook thực nghiệm - Ngọc
    # ------------------------------------------------------------------
    s12 = f"""
<div class="cols cols-48-52">
  <div class="stack">
    <div class="card green">
      <div class="card-title"><span class="dot"></span>Kết quả tốt nhất trên 3 nhánh bài toán (Validation 20%)</div>
      <table class="data">
        <thead><tr><th>Nhánh bài toán</th><th>Mô hình tốt nhất</th><th class="num">Chỉ số chính</th></tr></thead>
        <tbody>
          <tr><td>Hồi quy</td><td><strong>Random Forest (1-SE)</strong></td><td class="num best">RMSE 500,2 | R² = 0,145</td></tr>
          <tr><td>Phân loại (3 / 4 lớp)</td><td><strong>Logistic Regression</strong></td><td class="num best">F1 = 0,396 / 0,316</td></tr>
          <tr><td>Phân cụm</td><td>K-Means / GMM</td><td class="num">Sil 0,210 / &eta;² &lt; 1%</td></tr>
        </tbody>
      </table>
      <p class="note-line">Kiểm định phần dư theo đầu vào: MLP và RF loại bỏ hầu hết cấu trúc phi tuyến mà mô hình tuyến tính Ridge bỏ sót.</p>
    </div>
    <div class="card blue" style="flex:1;">
      <div class="card-title"><span class="dot"></span>Chuẩn hóa mã nguồn &amp; 4 Jupyter Notebooks thực nghiệm</div>
      <ul class="clean">
        <li><code>01_tien_xu_ly_eda_giam_chieu.ipynb</code> — chuẩn hóa dữ liệu, PC1–PC6, SV1–SV6, tương quan tuyến tính với Rating.</li>
        <li><code>02_phan_cum_kmeans_gmm.ipynb</code> — K-Means, GMM và đầy đủ độ đo Silhouette / DB / CH / &eta;² / ANOVA.</li>
        <li><code>03_hoi_quy_va_phan_du.ipynb</code> — OLS/Ridge, RF 1-SE, MLP (3 tỷ lệ chia) &amp; phân tích phần dư theo đầu vào.</li>
        <li><code>04_phan_loai_va_tong_hop.ipynb</code> — phân cụm 1D đầu ra, Naive Bayes / Logistic &amp; bảng tổng hợp (<strong>28/28 unit tests OK</strong>).</li>
      </ul>
    </div>
  </div>
  <div class="stack">
    {_fig_card(root / "outputs/slides/slide12_so_sanh_rmse_hoi_quy.png", "So sánh RMSE validation 20% giữa các mô hình hồi quy và biểu diễn dữ liệu", max_img_h=475)}
  </div>
</div>
"""
    slides.append(_slide_wrap(12, total, "Phần 3 · Tổng hợp & Tái lập thực nghiệm",
                              "Tổng hợp kết quả thực nghiệm & bộ 4 Jupyter Notebooks", "Trần Bảo Ngọc", s12))

    # ------------------------------------------------------------------
    # SLIDE 13: Kết luận, Hạn chế & Hướng phát triển - Ngọc
    # ------------------------------------------------------------------
    s13 = """
<div class="stack" style="flex:1;justify-content:space-between;">
  <div class="card blue">
    <div class="card-title"><span class="dot"></span>Kết luận cốt lõi (trong phạm vi 34 đặc trưng tĩnh, mẫu 20.000 bài)</div>
    <ul class="clean lg">
      <li><strong class="k">Quy trình chống rò rỉ nghiêm ngặt:</strong> trích xuất đúng <code>PuzzleFEN</code>, chia nhóm theo <code>GameUrl</code> qua 3 tỷ lệ và fit toàn bộ biến đổi trên train cho phép so sánh công bằng 3 họ hồi quy, 2 họ phân loại và 2 họ phân cụm.</li>
      <li><strong class="k">Mô hình phi tuyến vượt trội tuyến tính:</strong> Random Forest 1-SE (R² = 0,145; RMSE = 500,2) và MLP (R² = 0,120) gấp đôi Ridge (R² = 0,061), đồng thời triệt tiêu hầu hết tương quan phần dư theo các đầu vào tĩnh.</li>
      <li><strong class="k">Hiệu ứng giảm chiều PCA / SVD (1/3 chiều):</strong> làm giảm hiệu năng đa số mô hình vì phương sai lớn nhất của bàn cờ phản ánh giai đoạn ván, không phản ánh độ khó — ngoại lệ là GaussianNB 4 lớp nhờ khử tương quan tuyến tính.</li>
    </ul>
  </div>

  <div class="cols cols-50-50" style="flex:1;">
    <div class="card rose">
      <div class="card-title"><span class="dot"></span>Hạn chế hiện tại</div>
      <ul class="clean lg">
        <li>Các đặc trưng đếm quân tĩnh chưa nắm bắt được <strong>chiều sâu tính toán</strong> của lời giải (nước yên lặng, hy sinh, biến phụ).</li>
        <li>Nghiên cứu thực hiện trên mẫu ngẫu nhiên 20.000 bài với 3 tỷ lệ train/validation; chưa tách thêm tập hold-out độc lập cuối cùng.</li>
      </ul>
    </div>
    <div class="card green">
      <div class="card-title"><span class="dot"></span>Hướng phát triển tiếp theo</div>
      <ul class="clean lg">
        <li>Biểu diễn bàn cờ dạng tensor <strong>8&times;8&times;12</strong> kết hợp mạng tích chập (CNN) / ResNet để học cấu trúc hình học không gian.</li>
        <li>Bổ sung chênh lệch đánh giá giữa nước tốt nhất và nước thứ hai từ chess engine trên đúng thế cờ người giải.</li>
      </ul>
    </div>
  </div>

  <div style="background:linear-gradient(90deg,#0b132b,#1e3a8a);color:#ffffff;border-radius:10px;padding:13px 22px;display:flex;justify-content:space-between;align-items:center;">
    <span style="font-size:15px;font-weight:700;letter-spacing:-0.01em;">Cảm ơn thầy và các bạn đã lắng nghe!</span>
    <span style="font-size:12.5px;color:#cbd5e1;">Nhóm 3 rất mong nhận được góp ý và câu hỏi thảo luận.</span>
  </div>
</div>
"""
    slides.append(_slide_wrap(13, total, "Phần 3 · Kết luận & Hướng phát triển",
                              "Kết luận, hạn chế và hướng mở rộng", "Trần Bảo Ngọc", s13))

    full_html = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Dự đoán độ khó bài tập cờ vua Lichess — Nhóm 3</title>
<style>
{CSS}
</style>
</head>
<body>
{''.join(slides)}
</body>
</html>
"""
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(full_html, encoding="utf-8")
    return html_path


def _find_edge() -> str | None:
    for cand in EDGE_CANDIDATES:
        if os.path.sep in cand or "/" in cand:
            if Path(cand).exists():
                return cand
        else:
            found = shutil.which(cand)
            if found:
                return found
    return None


def _export_pdf_with_edge(html_path: Path, pdf_path: Path) -> bool:
    edge = _find_edge()
    if not edge:
        print("Không tìm thấy Microsoft Edge để xuất PDF tự động.")
        return False

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="edge_slides_") as tmp_dir:
        tmp_pdf = Path(tmp_dir) / "rendered.pdf"
        cmd = [
            edge,
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            f"--user-data-dir={tmp_dir}",
            f"--print-to-pdf={tmp_pdf.resolve()}",
            "--no-pdf-header-footer",
            html_path.resolve().as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not tmp_pdf.exists() or tmp_pdf.stat().st_size <= 10_000:
            print(f"Edge headless thất bại (mã lỗi {res.returncode}).")
            if res.stderr:
                print(res.stderr.strip())
            return False
        try:
            shutil.copy2(tmp_pdf, pdf_path)
        except PermissionError:
            fallback = pdf_path.with_name(f"{pdf_path.stem}_new{pdf_path.suffix}")
            shutil.copy2(tmp_pdf, fallback)
            print(f"CẢNH BÁO: {pdf_path} đang mở nên đã lưu bản mới tại {fallback}")
    return True


def build_all_slides(pdf_paths, preview_dir="outputs/slides_preview", html_out="nop_bai/build/presentation.html"):
    root = Path(__file__).resolve().parent.parent
    html_path = root / html_out
    build_presentation_html(root, html_path)
    print(f"Đã tạo mã nguồn HTML slide tại: {html_path}")

    first_pdf = Path(pdf_paths[0])
    if not first_pdf.is_absolute():
        first_pdf = root / first_pdf

    ok = _export_pdf_with_edge(html_path, first_pdf)
    if not ok:
        print(f"Vui lòng chạy xuất PDF bằng Edge ngoài sandbox cho {html_path} -> {first_pdf}")
        return 0

    written = [str(first_pdf)]
    for extra_path in pdf_paths[1:]:
        extra = Path(extra_path)
        if not extra.is_absolute():
            extra = root / extra
        extra.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copy2(first_pdf, extra)
            written.append(str(extra))
        except PermissionError:
            fallback = extra.with_name(f"{extra.stem}_new{extra.suffix}")
            shutil.copy2(first_pdf, fallback)
            print(f"CẢNH BÁO: {extra} đang mở nên không ghi đè trực tiếp; đã lưu bản mới tại {fallback}")
            written.append(str(fallback))

    print(f"Đã tạo 13 slide vector PDF vào: {', '.join(written)}")
    return 13


# %%
def main(argv=None):
    parser = argparse.ArgumentParser(description="Tạo bộ 13 slide HTML + PDF chuẩn 16:9.")
    parser.add_argument("--outputs", nargs="+",
                        default=["nop_bai/NguyenQuocDoanh_3_presentation.pdf", "slide_ml.pdf"])
    parser.add_argument("--preview-dir", default="outputs/slides_preview")
    parser.add_argument("--html-out", default="nop_bai/build/presentation.html")
    args, _ = parser.parse_known_args(argv)
    return build_all_slides(args.outputs, args.preview_dir, args.html_out)


if __name__ == "__main__":
    main()
