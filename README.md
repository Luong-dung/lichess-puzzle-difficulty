# Nhóm 3: Dự đoán độ khó bài tập cờ vua Lichess

Trường Đại học Khoa học Tự nhiên. Bài tập lớn môn Học máy — Báo cáo cuối kỳ (Nhóm 1: Bài toán Hồi quy).
Giảng viên hướng dẫn: Cao Văn Chung.

## 1. Thành viên và phần việc

| Thành viên | Mã SV | Vai trò | Phần việc |
|---|---|---|---|
| Nguyễn Quốc Doanh | 24001656 | Trưởng nhóm, Thành viên 1 | Tiền xử lý và trích xuất 34 đặc trưng từ FEN; EDA; PCA và so sánh với SVD chưa tâm hóa; hồi quy tuyến tính (OLS) và Ridge; Logistic Regression; tổng hợp bảng so sánh cuối; ghép báo cáo |
| Lường Tiến Dũng | 24001657 | Thành viên 2 | Random Forest (tinh chỉnh bằng GroupKFold, độ quan trọng đặc trưng, phần dư, learning curve); Random Forest trên PCA và SVD; K-Means; hướng dẫn tái lập |
| Trần Bảo Ngọc | 24001691 | Thành viên 3 | MLP (tinh chỉnh, đường loss, phần dư); chia nhãn khoảng Rating và Naive Bayes; GMM và so sánh với K-Means; slide trình bày |

Cả nhóm cùng rà soát các phần dùng chung (đọc dữ liệu, trích xuất đặc trưng, đánh giá)
và dùng chung một mẫu, một seed, một cách chia tập cho mọi mô hình.

## 2. Tải dữ liệu

- Nguồn: Lichess open database, mục Puzzles: <https://database.lichess.org/#puzzles>
- Tệp tải trực tiếp: <https://database.lichess.org/lichess_db_puzzle.csv.zst>
  (CSV nén Zstandard, khoảng 300 MB; giấy phép CC0).
- Bản nhóm dùng có 6.157.341 dòng, khoảng 1,14 GB sau giải nén. Lichess cập nhật tệp
  định kỳ nên bản tải mới có thể nhiều dòng hơn và cho kết quả lệch nhẹ.

Giải nén thành `lichess_db_puzzle.csv` và đặt ở **thư mục gốc của dự án**. Có hai cách:

```powershell
# Cách 1: có công cụ zstd
zstd -d -k lichess_db_puzzle.csv.zst

# Cách 2: dùng thư viện zstandard đã có trong requirements.txt
python -c "import zstandard; zstandard.ZstdDecompressor().copy_stream(open('lichess_db_puzzle.csv.zst','rb'), open('lichess_db_puzzle.csv','wb'))"
```

Nếu đặt tệp ở nơi khác, truyền đường dẫn cho mỗi script bằng `--data DUONG_DAN`.
Dữ liệu và thư mục `outputs/` không có trong gói mã nguồn.

## 3. Cài đặt

Python 3.10 trở lên. Chạy từ thư mục gốc của dự án:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Thư viện: numpy, pandas, scikit-learn, matplotlib, seaborn, python-chess, zstandard.

## 4. Tổ chức thư mục

```text
lichess-puzzle-difficulty/
├── lichess_db_puzzle.csv      Dữ liệu gốc (tự tải, không kèm theo)
├── requirements.txt
├── README.md
├── HUONG_DAN_THUC_NGHIEM.txt  File text hướng dẫn tải dữ liệu & kịch bản thực nghiệm
├── notebooks/                 4 Jupyter Notebook chạy sẵn kết quả & biểu đồ inline
│   ├── 01_tien_xu_ly_eda_giam_chieu.ipynb
│   ├── 02_phan_cum_kmeans_gmm.ipynb
│   ├── 03_hoi_quy_va_phan_du.ipynb
│   └── 04_phan_loai_va_tong_hop.ipynb
├── docs/                      Ghi chú kết quả của từng thành viên
│   ├── DU_LIEU.md             Mô tả tiền xử lý và 34 đặc trưng
│   ├── PHAN_CONG.md           Phân công và lịch làm việc
│   └── THANH_VIEN_1/2/3.md    Kết quả chi tiết từng thành viên
├── src/
│   ├── data.py                Lấy mẫu theo khối, kiểm tra chất lượng, chia tập theo ván
│   ├── features.py            Trích xuất 34 đặc trưng từ thế cờ người giải
│   ├── preprocessing.py       Chuẩn hóa, one-hot, PCA/SVD (chỉ fit trên train)
│   ├── evaluation.py          MAE, RMSE, R²
│   ├── sample_cache.py        Dùng lại mẫu đã làm sạch nếu khớp seed và cỡ mẫu
│   ├── plot_style.py          Kiểu biểu đồ dùng chung
│   ├── models/                Định nghĩa mô hình: linear, random_forest, mlp,
│   │                          logistic_regression, naive_bayes
│   ├── prepare.py             Bước 1: tạo mẫu sạch, báo cáo chất lượng, phép chia
│   ├── eda.py                 EDA, PCA, so sánh PCA và SVD
│   ├── linear_analysis.py     OLS và Ridge
│   ├── tune_random_forest.py  Tinh chỉnh Random Forest
│   ├── rf_reduction.py        Random Forest trên gốc / PCA / SVD
│   ├── mlp_analysis.py        MLP
│   ├── classification.py      Chia nhãn khoảng Rating, Naive Bayes
│   ├── logistic_analysis.py   Logistic Regression
│   ├── kmeans_analysis.py     K-Means
│   ├── clustering_gmm.py      GMM
│   ├── compare.py             Gom kết quả thành bảng so sánh cuối
│   ├── slide_figures.py       Vẽ hình cho slide thuyết trình
│   ├── run.py                 Runner baseline chung cho ba mô hình hồi quy
│   └── check_baseline.py      Kiểm tra nhanh Ridge so với dự đoán trung bình
├── tests/                     Kiểm thử đơn vị (unittest)
└── outputs/                   Kết quả sinh ra khi chạy (bảng CSV, JSON, hình PNG)
```

## 5. Kịch bản thực nghiệm

Thiết lập chung cho mọi thực nghiệm: mẫu ngẫu nhiên 20.000 bài lấy đều trên toàn tệp,
seed 42; chia train/validation theo ván gốc (GameUrl) với tỷ lệ validation 20%, 30%, 40%;
tinh chỉnh siêu tham số bằng GroupKFold 5 fold chỉ trên train; chuẩn hóa, giảm chiều và
ngưỡng chia nhãn chỉ học trên train. Giảm chiều giữ 1/3 số chiều (k = 11 trên 35 chiều).

Chạy theo đúng thứ tự dưới đây từ thư mục gốc. Bước 1 tạo mẫu sạch để các bước sau dùng lại,
nên không phải quét lại tệp CSV 1,1 GB.

| Bước | Lệnh | Nội dung | Kết quả ghi vào | Thời gian ước tính |
|---|---|---|---|---|
| 1 | `python -m src.prepare --sample 20000 --seed 42 --output outputs/features_v2` | Lấy mẫu, làm sạch, trích xuất đặc trưng, tạo phép chia | `outputs/features_v2/` | ~1 phút |
| 2 | `python -m src.eda` | EDA, PCA, so sánh PCA và SVD | `outputs/eda/` | ~1 phút |
| 3 | `python -m src.linear_analysis` | OLS và Ridge, chọn alpha | `outputs/linear/` | ~1 phút |
| 4 | `python -m src.tune_random_forest` | Tinh chỉnh Random Forest | `outputs/random_forest_v4/` | ~3 phút |
| 5 | `python -m src.rf_reduction` | Random Forest trên gốc, PCA, SVD (dùng tham số của bước 4) | `outputs/rf_reduction_v2/` | ~2 phút |
| 6 | `python -m src.mlp_analysis` | Tinh chỉnh và đánh giá MLP | `outputs/mlp/` | vài phút |
| 7 | `python -m src.classification` | Chia nhãn khoảng Rating, Naive Bayes | `outputs/classification/` | ~1 phút |
| 8 | `python -m src.logistic_analysis` | Logistic Regression trên cùng nhãn | `outputs/logistic/` | ~1 phút |
| 9 | `python -m src.kmeans_analysis` | K-Means, chọn k | `outputs/clustering_v3/` | ~15 giây |
| 10 | `python -m src.clustering_gmm` | GMM, chọn số thành phần bằng BIC | `outputs/clustering/` | ~1 phút |
| 11 | `python -m src.compare` | Gom kết quả thành bảng so sánh cuối | `outputs/comparison/` | vài giây |
| 12 | `python -m src.slide_figures` | Vẽ lại hình cho slide (nhãn tiếng Việt) | `outputs/slides/` | ~1 phút |

Mặc định mọi script dùng `--sample 20000 --seed 42`, nên không cần truyền lại tham số.
Mọi module trong `src/` đều hỗ trợ chạy theo kiểu Notebook (tự nhận diện backend matplotlib inline trong Jupyter, dùng `parse_known_args`, có điểm ngắt cell `# %%`). Bộ 4 notebook đã thực thi sẵn kết quả và biểu đồ nằm trong thư mục `notebooks/`.
Bảng so sánh tổng hợp nằm ở `outputs/comparison/comparison.md`.

Chạy lại bằng Jupyter Notebook:

```powershell
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 notebooks/01_tien_xu_ly_eda_giam_chieu.ipynb
```

Chạy kiểm thử:

```powershell
python -m unittest discover -s tests -v
```

## 6. Ràng buộc chống rò rỉ dữ liệu

- Đặc trưng chỉ tính từ thế cờ người giải nhìn thấy (FEN sau khi áp dụng nước đầu tiên trong Moves).
- Không dùng lời giải, số nước lời giải, Themes, RatingDeviation, Popularity, NbPlays làm đầu vào.
- Các bài cùng một ván gốc luôn nằm cùng phía train hoặc validation.
