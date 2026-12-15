# Kịch bản thuyết trình nhóm 3 — 7 phút trình bày + 3 phút hỏi đáp

**Đề tài:** Dự đoán độ khó bài tập cờ vua Lichess.  
**Thành viên:** Nguyễn Quốc Doanh — Lường Tiến Dũng — Trần Bảo Ngọc.  
**Tổng thời gian:** tối đa 10 phút (**7 phút trình bày + 3 phút hỏi đáp**).  
**Slide dùng kèm:** [NguyenQuocDoanh_3_presentation.pdf](../nop_bai/NguyenQuocDoanh_3_presentation.pdf) (13 trang).

> Chỉ đọc phần lời thoại ở mục 2–4 (khoảng 120–130 từ/phút, đã tính thời gian chuyển slide và chuyển người). Các dòng **Mốc giờ**, **Thao tác** là ghi chú điều phối. Số liệu chính lấy trên tập validation 20%, trừ khi có ghi rõ.

---

## 1. Phân chia thời gian (10 phút)

| Mốc giờ | Người nói | Nội dung / Slide | Thời lượng |
|---|---|---|---|
| **00:00 – 02:20** | **Nguyễn Quốc Doanh** | Slide 1–5: Giới thiệu, dữ liệu, EDA/PCA, OLS/Ridge, Logistic | **2 phút 20 giây** |
| **02:20 – 04:40** | **Lường Tiến Dũng** | Slide 6–8: Random Forest, ảnh hưởng PCA/SVD, K-Means | **2 phút 20 giây** |
| **04:40 – 07:00** | **Trần Bảo Ngọc** | Slide 9–13: MLP, GMM, Naive Bayes, kết luận, mời Q&A | **2 phút 20 giây** |
| **07:00 – 10:00** | **Cả nhóm** | Hỏi đáp cùng giảng viên | **3 phút** |

**Nguyên tắc giữ giờ:** Chốt 3 mốc chuyển người: Dũng bắt đầu chậm nhất lúc **02:20**, Ngọc lúc **04:40**, mời câu hỏi đúng **07:00**. Mỗi slide chỉ nêu kết quả chính và 1 nhận xét trọng tâm; chi tiết siêu tham số và bảng phụ để dành cho phần hỏi đáp.

---

## 2. Nguyễn Quốc Doanh — 2 phút 20 giây (00:00 – 02:20)

### Slide 1 — Giới thiệu (00:00 – 00:10 | 10s)
**Thao tác:** Chào ngắn gọn, nêu câu hỏi nghiên cứu.

Chào thầy và các bạn. Nhóm 3 gồm Doanh, Dũng, Ngọc trình bày đề tài: từ thế cờ người chơi nhìn thấy trên Lichess, mô hình học máy dự đoán độ khó Rating đến đâu?

### Slide 2 — Dữ liệu và chống rò rỉ (00:10 – 00:50 | 40s)
**Thao tác:** Chỉ sơ đồ tạo `PuzzleFEN`, không đọc từng cột.

Nhóm lấy mẫu 20.000 bài từ 6,16 triệu bài (seed 42), đầu ra là chỉ số Rating.

Từ FEN gốc, nhóm đi nước thiết lập đầu tiên để thu thế cờ người giải thấy và trích 34 đặc trưng về quân, vật chất, nước chiếu — không dùng lời giải.

Dữ liệu chia theo mã ván cờ để tránh rò rỉ, với phép chia chính 16.000 train và 4.000 validation. Chuẩn hóa, giảm chiều và ngưỡng nhãn đều chỉ học trên train.

### Slide 3 — EDA và Giảm chiều PCA vs SVD chưa tâm hóa (00:50 – 01:10 | 20s)
**Thao tác:** Nhấn ba ý: tương quan yếu, 73% phương sai PCA, và `PC1 r=-0,009` vs `PC6 r=+0,123`.

Tương quan Spearman đơn biến giữa từng đặc trưng với Rating đều yếu, trị tuyệt đối không quá 0,10.

Sau one-hot có 35 chiều; ở mức 1/3 số chiều (`k=11`), PCA giữ 73,0% phương sai đầu vào còn SVD chưa tâm hóa giữ 71,0% và sai số tái tạo cao hơn (29,1% vs 26,9%).

Trên 6 thành phần chính đầu, `PC1` phản ánh lượng quân có `r = −0,009` với Rating, còn `PC6` mới đạt `r = +0,123`, nên giảm chiều không giám sát bỏ sót tín hiệu dự đoán.

### Slide 4 — OLS, Ridge và Tương quan phần dư với đầu vào (01:10 – 01:45 | 35s)
**Thao tác:** Chỉ bảng 3 tỷ lệ và biểu đồ phần dư theo đầu vào.

Mốc đoán trung bình cho RMSE 540,8. OLS và Ridge trên gốc đều giảm RMSE còn 524,2, R² khoảng 0,061 (và ổn định ở mức 526,2 / 529,5 trên tỷ lệ 30% và 40%).

Với PCA 11 chiều, RMSE của Ridge tăng lên 532,8 (R² giảm một nửa). Đặc biệt khi kiểm tra tương quan phần dư với đầu vào, tuy Pearson `r` gần 0 nhưng Spearman vẫn còn ý nghĩa ở `white_attacked_squares` (`ρ = +0,056, p = 0,0004`), chứng tỏ mô hình tuyến tính chưa phù hợp.

### Slide 5 — Chia nhãn Rating & Logistic Regression (01:45 – 02:20 | 35s)
**Thao tác:** Chỉ bảng đối chiếu phân cụm 1D và ma trận nhầm lẫn 3 lớp rồi chuyển cho Dũng.

Nhóm đối chiếu phân cụm 1D (K-Means/GMM) vốn bị lệch cỡ với ngưỡng phân vị cân bằng mẫu trên train để chia 3 và 4 khoảng đều nhau (ngưỡng 3 lớp: `1.154` và `1.699`). Ở 3 lớp, Logistic Regression đạt accuracy 40,5%, macro-F1 0,396 (ổn định qua cả 3 tỷ lệ 20/30/40%); riêng lớp Vừa chỉ đúng ~24% do chồng lấn.

Em xin mời Dũng trình bày tiếp Random Forest và K-Means.

---

## 3. Lường Tiến Dũng — 2 phút 20 giây (02:20 – 04:40)

### Slide 6 — Random Forest (02:20 – 03:10 | 50s)
**Thao tác:** Chỉ kết quả và feature importance; dành 1-SE cho Q&A.

Em trình bày Random Forest để học quan hệ phi tuyến. Nhóm tuning bằng GroupKFold 5 fold trên train, chọn 100 cây, độ sâu 8 và tối thiểu 20 mẫu mỗi lá.

Trên validation, mô hình đạt RMSE 500,2 và R² 0,145 — tốt nhất trong các mô hình hồi quy, với gap train–val khoảng 9,7 điểm.

Đặc trưng quan trọng nhất là số nước chiếu hợp lệ. R² 0,145 nghĩa là giải thích ~14,5% phương sai Rating, không phải tỷ lệ đoán đúng.

### Slide 7 — Ảnh hưởng của PCA/SVD & Phần dư theo đầu vào (03:10 – 03:55 | 45s)
**Thao tác:** Đọc 3 mốc RMSE và chỉ biểu đồ phần dư theo đầu vào.

Giữ nguyên cấu hình RF, đặc trưng gốc đạt RMSE 500,2; PCA 11 chiều là 516,0; SVD 11 chiều là 513,9. Ngay cả PCA 34 chiều giữ gần 100% phương sai cũng chỉ đạt 512,3 (R² 0,103) vì PCA xoay trục còn cây chia theo từng biến gốc.

Kiểm tra phần dư theo đầu vào cho thấy RF giảm gần một nửa độ lệch theo `phase_material` so với Ridge (từ 203 xuống 118 điểm).

### Slide 8 — K-Means & Đánh giá định lượng (03:55 – 04:40 | 45s)
**Thao tác:** Chỉ độ đo đầu vào/đầu ra và hộp Rating chồng lấn rồi chuyển cho Ngọc.

Với K-Means, nhóm chọn 3 cụm theo Silhouette cao nhất (0,217 trên train; 0,210 trên validation; Davies-Bouldin 1,665; Calinski-Harabasz 786,5), tách rõ 3 giai đoạn Khai/Trung/Tàn cuộc.

Tuy nhiên, Rating trung bình giữa các cụm chỉ lệch ~80 điểm (`η² = 0,0018`, ARI `0,0014`, NMI `0,0019` trên validation). Vậy phân cụm hình thái chưa tách được độ khó.

Em mời Ngọc trình bày phần còn lại.

---

## 4. Trần Bảo Ngọc — 2 phút 20 giây (04:40 – 07:00)

### Slide 9 — MLP & Tương quan phần dư với đầu vào (04:40 – 05:20 | 40s)
**Thao tác:** Nêu hiệu năng 3 tỷ lệ, đường học và kết quả phần dư theo đầu vào.

Em trình bày mạng nơ-ron MLP với cấu hình 3 lớp ẩn (128, 64, 32), hiệu chỉnh L2 và dừng sớm.

MLP đạt RMSE 507,4 và R² 0,120 (ổn định ở 514,0 và 517,9 trên val 30% và 40%) — hơn Ridge nhưng sau Random Forest; đường học vẫn giảm đều từ 528,9 xuống 507,4 khi tăng mẫu. Đặc biệt trên toàn bộ 35 biến đầu vào, mọi hệ số tương quan giữa phần dư MLP và đầu vào đều có `p > 0,05` (`max |r| = 0,024`).

### Slide 10 — GMM & Đối chiếu định lượng K-Means (05:20 – 05:45 | 25s)
**Thao tác:** Chỉ bảng đối chiếu Silhouette/DB/CH/ARI/NMI/η².

Với GMM, cấu hình 8 thành phần và hiệp phương sai `full` đạt BIC thấp nhất trong khoảng 2–8. Đối chiếu định lượng cho thấy K-Means tách cấu trúc đầu vào gọn hơn GMM (Silhouette val 0,210 vs 0,071; Davies-Bouldin 1,665 vs 2,385), còn cả hai đều giải thích dưới 1% phương sai Rating.

### Slide 11 — Naive Bayes (05:45 – 06:10 | 25s)
**Thao tác:** Chỉ bước nhảy macro-F1 ở bài toán 4 lớp.

Ở 3 lớp, Naive Bayes đạt macro-F1 0,387, thấp hơn Logistic.

Ở 4 lớp trên gốc, dự đoán dồn lớp khiến macro-F1 chỉ còn 0,102; nhưng sau PCA 11 chiều tăng lên 0,223 — trường hợp hiếm giảm chiều có lợi, dù khử tương quan tuyến tính chưa bảo đảm độc lập có điều kiện.

### Slide 12 & 13 — Tổng hợp, Notebook & Kết luận (06:10 – 07:00 | 50s)
**Thao tác:** Chỉ bảng tổng hợp 3 nhánh và 4 Jupyter Notebook ở slide 12; mở slide 13 đúng mốc 06:35.

Tóm lại, Random Forest dẫn đầu hồi quy (R² 0,145), Logistic Regression dẫn đầu phân loại (F1 0,396), phân cụm phản ánh giai đoạn ván, còn toàn bộ pipeline đã được đóng gói thành 4 Jupyter Notebook thực thi sẵn với 28/28 unit test đạt.

Kết quả phần dư khẳng định mô hình phi tuyến đã khai thác gần như hết thông tin đơn biến từ 34 đặc trưng tĩnh, và độ khó nằm chủ yếu ở chiều sâu lời giải. Hướng tới nhóm đề xuất biểu diễn lưới 8×8×12 + CNN, thêm chênh lệch đánh giá từ engine cờ và tập test độc lập.

Nhóm em cảm ơn thầy và các bạn, xin phép nhận câu hỏi ạ.

---

## 5. Hỏi đáp — 3 phút (07:00 – 10:00)

**Nguyên tắc:** 3 phút tính cả lúc giảng viên hỏi (khoảng 2–3 câu). Mỗi câu trả lời **20–25 giây**: chốt ý trực tiếp + 1 số liệu chứng minh + dừng. Từ **09:40** chủ động tóm gọn để kết thúc trước 10:00.

- **Phụ trách chính:** Doanh *(dữ liệu, chống rò rỉ, PCA, Ridge, Logistic)* — Dũng *(RF, 1-SE, PCA/SVD với RF, K-Means)* — Ngọc *(MLP, GMM, Naive Bayes)*.

1. **Chống rò rỉ dữ liệu thế nào? (Doanh):** Chỉ đi 1 nước thiết lập để lấy `PuzzleFEN`, bỏ toàn bộ lời giải. Chia tập theo `GameUrl` để bài cùng ván không nằm hai phía. Chuẩn hóa, PCA và ngưỡng chia lớp đều chỉ fit trên train. *(Hạn chế: thế cờ gần giống giữa các ván khác nhau chưa lọc thêm.)*
2. **Vì sao chọn RF theo quy tắc 1-SE? (Dũng):** Xét các cấu hình có CV RMSE nằm trong 1 sai số chuẩn quanh mức tốt nhất rồi ưu tiên cấu hình có gap CV–train nhỏ hơn để tránh overfit. Cách này đạt validation RMSE 500,2, dù không bảo đảm luôn tối ưu trên mọi dữ liệu mới.
3. **Vì sao PCA giữ phương sai mà RF vẫn kém hơn? (Dũng):** PCA trộn nhiều biến làm xoay trục không gian, còn cây chia vuông góc từng biến gốc nên khó cắt đúng ngưỡng. Ngoài ra, nhóm dùng lại siêu tham số RF của dữ liệu gốc chứ chưa tuning riêng sau PCA.
4. **MLP có overfit không, tăng dữ liệu có ích không? (Ngọc):** Có khoảng cách khái quát hóa khi gap RMSE train–validation là 34,7 điểm (472,7 vs 507,4). Tuy nhiên đường học vẫn giảm lỗi khi tăng mẫu train từ 1.600 lên 16.000, nên tăng dữ liệu vẫn hứa hẹn cải thiện.
5. **Vì sao PCA giúp Naive Bayes 4 lớp? (Ngọc):** Macro-F1 tăng từ 0,102 lên 0,223 vì PCA giảm tương quan tuyến tính giữa các đặc trưng, giúp phân phối bớt dồn cục. Dù vậy, không tương quan chưa đồng nghĩa độc lập có điều kiện nên đây chỉ là giải thích khả dĩ.
6. **R² thấp thì đóng góp của nhóm là gì? (Doanh):** Xây dựng pipeline chuẩn từ dữ liệu thô, chia theo ván chống rò rỉ và đối chiếu đồng bộ 3 họ mô hình hồi quy, 2 mô hình phân loại và 2 mô hình phân cụm trên cùng mẫu; chứng minh giới hạn của đặc trưng tĩnh để định hướng dùng biểu diễn bàn cờ và engine.

**Chốt nhanh số phụ nếu bị hỏi:**
- `R² = 0,145` là 14,5% phương sai Rating được giải thích trên validation, không phải tỷ lệ đoán đúng.
- `GMM k = 8`: thấp nhất trong khoảng `k = 2..8`, chưa khẳng định tối ưu toàn cục.
- Ba tỷ lệ chia 20/30/40 dùng chung mẫu 20.000; riêng thí nghiệm giảm chiều RF dùng cấu hình từ train 80/20.

---

## 6. Bảng số liệu tra nhanh (Validation 20%, đặc trưng gốc)

| Nội dung | Số liệu chuẩn | Phụ trách |
|---|---|---|
| Dữ liệu & chia tập | 6,16M nguồn → mẫu 20.000 (seed 42); 16k train / 4k val theo ván | Doanh |
| Đặc trưng & PCA | 34 thuộc tính → 35 cột one-hot; PCA 11 chiều (~73% phương sai đầu vào) | Doanh |
| Baseline / Ridge | Baseline RMSE 540,8 \| Ridge RMSE 524,2, R² 0,061 (PCA 11: 532,8) | Doanh |
| Logistic (3 / 4 lớp) | 3 lớp: Acc 40,5%, F1 0,396 \| 4 lớp: Acc 32,3%, F1 0,316 | Doanh |
| Random Forest | 100 cây, depth 8, leaf 20 \| RMSE 500,2, MAE 413,0, R² 0,145 (gap 9,7) | Dũng |
| RF giảm chiều | PCA 11: RMSE 516,0 (R² 0,090) \| SVD 11: 513,9 (0,097) \| PCA 34: 512,3 (0,103) | Dũng |
| K-Means | k = 3, silhouette train 0,217, eta² validation 0,0018 | Dũng |
| MLP | (128, 64, 32) \| RMSE 507,4, R² 0,120 (gap train–val 34,7) | Ngọc |
| GMM | k = 8 full \| silhouette val 0,0705, ARI 0,0018, NMI 0,0041, eta² 0,0098 | Ngọc |
| Naive Bayes | 3 lớp gốc: Acc 39,0%, F1 0,387 \| 4 lớp F1: gốc 0,102 → PCA 11: 0,223 | Ngọc |

---

## 7. Trạng thái đồng bộ slide PDF

> File [NguyenQuocDoanh_3_presentation.pdf](../nop_bai/NguyenQuocDoanh_3_presentation.pdf) đã được biên dịch lại từ `src/build_slides.py` và đồng bộ đầy đủ toàn bộ số liệu thực nghiệm cuối kỳ (bao gồm Mục 1.1–1.4c, 6 thành phần PCA/SVD, chỉ số định lượng phân cụm K-Means & GMM, tương quan phần dư với biến đầu vào cho Ridge/RF/MLP, đối chiếu phân cụm 1D đầu ra và 4 Jupyter Notebooks). Lưu ý các ý cốt lõi khi nói:

- **Slide 3:** Nhấn mạnh `73,0%` là phương sai đầu vào, còn `PC1` có `r = −0,009` và `PC6` có `r = +0,123` với Rating.
- **Slide 4, 7, 9:** Đọc đúng phần dư theo đầu vào: Ridge còn `Spearman ρ = +0,056` (`p = 0,0004`); RF giảm biên độ `phase_material` từ `203 → 118`; MLP có `p > 0,05` trên toàn bộ 35 biến.
- **Slide 5:** Quy ước chia 3 lớp là `≤ 1.154`, `(1.154, 1.699]`, `> 1.699`; phân cụm 1D bị lệch cỡ (`min/max ≈ 0,61–0,62`), nên kết hợp ngưỡng phân vị cân bằng mẫu (`min/max = 0,999`).
- **Slide 6 & 7:** Gap train–val của RF 1-SE là **9,7** (490,5 vs 500,2); RF + PCA 34 chiều đạt `RMSE 512,3`, `R² = 0,103`.
- **Slide 8 & 10:** K-Means có `Silhouette train = 0,217`, `val = 0,210`, `DB = 1,665`, `CH = 786,45`, `ARI = 0,0014`, `NMI = 0,0019`, `η² = 0,0018`.
- **Slide 13:** Giới hạn kết luận trong phạm vi **bộ 34 đặc trưng tĩnh, mẫu 20.000 và các mô hình đã thử**.
