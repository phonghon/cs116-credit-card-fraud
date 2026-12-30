# Dataset Audit — Kaggle S6E11

Kết quả tính trực tiếp từ ba CSV, lúc 2026-11-13T13:54:03.857652+00:00. Target `is_fraud`; metric ROC-AUC theo yêu cầu dự án. Không đọc được trang Kaggle qua công cụ web trong phiên này; tên cuộc thi và deadline do người dùng cung cấp, chưa xác minh độc lập.

## Tổng quan

- Train: [699960, 26]; test: [299984, 25]; 24 feature sau khi bỏ id/target.
- Fraud: 11,689; non-fraud: 688,271; tỷ lệ fraud: 1.669953%.
- Memory sau chuyển string thành category và nén integer không mất giá trị: train 52.07 MiB; test 20.03 MiB. Đây là bộ nhớ DataFrame, không phải peak RAM của tiến trình.
- Numeric: amount_usd, hours_since_last_txn, txn_count_last_24h, distance_from_home_km, card_age_months, customer_age, account_balance_usd, cvv_retry_count, velocity_score, time_of_day_hour, day_of_week, merchant_risk_score, prior_disputes.
- Categorical: merchant_category, card_type, auth_method, channel, device_type.
- Boolean: is_foreign_transaction, is_new_merchant, used_vpn, ip_country_mismatch, billing_shipping_mismatch, is_ai_generated_scam_attempt.
- Constant train: []; near-constant (mode ≥99%): ['is_ai_generated_scam_attempt'].
- Schema (ngoại trừ target): {'same_feature_order': True, 'only_train': ['is_fraud'], 'only_test': [], 'dtype_mismatches': {}}. Kiểu gốc suy luận từ CSV lưu trong JSON; bảng dưới dùng kiểu đã nén cho audit.

## Dtypes, unique và missing của train

| Cột | Dtype audit | Unique | Missing | Missing (%) | Mode (%) |
|---|---|---|---|---|---|
| id | int32 | 699960 | 0 | 0.0000 | 0.0001 |
| amount_usd | float64 | 13387 | 0 | 0.0000 | 0.2729 |
| hours_since_last_txn | float64 | 3633 | 0 | 0.0000 | 0.4646 |
| txn_count_last_24h | int8 | 12 | 0 | 0.0000 | 25.4825 |
| distance_from_home_km | float64 | 4365 | 0 | 0.0000 | 0.2112 |
| card_age_months | int8 | 49 | 0 | 0.0000 | 7.2006 |
| customer_age | int8 | 64 | 0 | 0.0000 | 2.3591 |
| account_balance_usd | float64 | 43317 | 0 | 0.0000 | 0.1392 |
| cvv_retry_count | int8 | 4 | 0 | 0.0000 | 91.7321 |
| velocity_score | float64 | 666 | 0 | 0.0000 | 6.9288 |
| time_of_day_hour | int8 | 24 | 0 | 0.0000 | 4.8566 |
| day_of_week | int8 | 7 | 0 | 0.0000 | 14.6448 |
| merchant_risk_score | float64 | 950 | 0 | 0.0000 | 0.4997 |
| prior_disputes | int8 | 5 | 0 | 0.0000 | 85.4900 |
| merchant_category | category | 12 | 0 | 0.0000 | 22.1580 |
| card_type | category | 5 | 0 | 0.0000 | 49.2887 |
| auth_method | category | 5 | 0 | 0.0000 | 30.0069 |
| channel | category | 5 | 0 | 0.0000 | 39.1364 |
| device_type | category | 8 | 0 | 0.0000 | 33.9239 |
| is_foreign_transaction | bool | 2 | 0 | 0.0000 | 98.2716 |
| is_new_merchant | bool | 2 | 0 | 0.0000 | 84.7534 |
| used_vpn | bool | 2 | 0 | 0.0000 | 96.6191 |
| ip_country_mismatch | bool | 2 | 0 | 0.0000 | 98.3839 |
| billing_shipping_mismatch | bool | 2 | 0 | 0.0000 | 98.7065 |
| is_ai_generated_scam_attempt | bool | 2 | 0 | 0.0000 | 99.6716 |
| is_fraud | float64 | 2 | 0 | 0.0000 | 98.3300 |

Test missing tổng: 0; bảng đầy đủ từng cột của cả train/test trong `results/evaluations/dataset_audit.json`. Thống kê mô tả numeric/categorical lưu ở `descriptive_statistics.csv`, `categorical_statistics.csv`.

## Sample submission

{'rows': 299984, 'columns': ['id', 'is_fraud'], 'dtypes': {'id': 'int32', 'is_fraud': 'float64'}, 'ids_match_test_in_order': True, 'no_missing': True}

## Leakage Audit

- ID: train [0, 699959], test [699960, 999943]; ROC-AUC của id liên tục: 0.498548. Loại id: unique liên tiếp, hai khoảng train/test tách biệt; không có mapping khách hàng hay thời gian được xác minh.
- Duplicate toàn hàng: train 0, test 0. Duplicate feature-only trong train: 0; nhóm hash có nhãn mâu thuẫn: 0; shared train/test feature hashes: 0.
- Near-duplicate: train 0; shared train/test rounded hashes: 0. Giữ nguyên integer/bool/category; làm tròn mọi float về 0 chữ số thập phân, bỏ id/target, hash 64-bit trên toàn bộ hàng. Đây chỉ là kiểm tra gần trùng theo quy tắc này; không phải tìm mọi hàng gần nhau; hash có xác suất va chạm rất nhỏ.
- Test feature-only duplicate: 0; rounded duplicate: 0. Numeric/bool feature trùng trực tiếp target hoặc phần bù: [].
- Không có customer/card/account/transaction entity ID lặp hoặc timestamp tuyệt đối trong schema. time_of_day_hour=giờ trong ngày và day_of_week=thứ; hours_since_last_txn=khoảng cách thời gian. Không đủ căn cứ để dựng chronology hoặc nhóm thực thể. Nhãn card_type/merchant_category/device_type là loại, không phải entity ID.
- Audit quan sát không chứng minh nguồn gốc hoặc thời điểm thu thập feature. Các cờ rủi ro có thể liên quan mạnh tới target nhưng chưa đủ bằng chứng leakage; giữ lại. Không có metadata để xác minh availability tại thời điểm dự đoán. EDA dùng nhãn toàn train để mô tả, không tạo/loại feature theo tương quan hay tune mô hình.
- Chia dữ liệu trước khi fit vocabulary categorical; unseen -> missing. Không scaler/imputer/target encoding/SMOTE. Validation labels chỉ dùng chấm ROC-AUC và early stopping, không dùng tối ưu gradient.

Fraud rate theo từng mức của toàn bộ feature có ≤30 unique và ROC-AUC đơn biến numeric/bool được lưu trong JSON. Cờ `is_ai_generated_scam_attempt` được kiểm tra thực tế như các cờ khác và giữ lại; tên gọi không đủ căn cứ để kết luận leakage.

## EDA và nhận xét hình

### target_distribution.png

![target_distribution.png](../results/figures/target_distribution.png)

Có 11,689 fraud và 688,271 non-fraud; positive-class ratio 1.6700%. Average Precision cần đọc cùng mức nền này; accuracy không thích hợp làm tiêu chí baseline.

### feature_distributions.png

![feature_distributions.png](../results/figures/feature_distributions.png)

Ba numeric/bool feature có ROC-AUC đơn biến theo chiều tốt nhất cao nhất: merchant_risk_score: 0.7489; velocity_score: 0.7108; cvv_retry_count: 0.7081. Feature liên tục dùng histogram chuẩn hóa mật độ và chặn đuôi trên tại quantile 99,5% chỉ để vẽ; feature ≤15 mức dùng bar chart tỷ lệ trong từng lớp, giữ đầy đủ mức. Median merchant_risk_score: non-fraud=34.00, fraud=45.90; Median velocity_score: non-fraud=18.50, fraud=26.60; Median cvv_retry_count: non-fraud=0.00, fraud=0.00. Liên hệ đơn biến không chứng minh quan hệ nhân quả hay Leakage; đây là EDA, không dùng chọn feature.

### train_test_shift.png

![train_test_shift.png](../results/figures/train_test_shift.png)

Các numeric feature có KS lớn nhất: day_of_week=0.0038; card_age_months=0.0027; merchant_risk_score=0.0022. ECDF hiển thị 1.500 điểm trên mỗi tập; KS tính trên toàn bộ dữ liệu. Chỉ đánh giá các phân phối biên, chưa loại trừ shift đa biến hoặc shift của target.

### numeric_correlation.png

![numeric_correlation.png](../results/figures/numeric_correlation.png)

Cặp numeric có |Pearson r| cao nhất là velocity_score và txn_count_last_24h: r=0.6214. Ma trận bỏ id/target; Pearson không thể hiện đầy đủ quan hệ phi tuyến hoặc categorical, không dùng để xóa feature.

## Validation và kết luận

Stratified holdout 80/20, random_state=42. Schema không có entity ID lặp hoặc timestamp tuyệt đối; các trường giờ/thứ/khoảng cách không xác lập chronology. Duplicate/near-duplicate và ID được kiểm tra trong audit. Chưa có căn cứ chọn GroupKFold/TimeSeriesSplit. Không chạy CV ở Stage 1 để ưu tiên first submission và hạn chế RAM.

Không có bằng chứng đủ mạnh để kết luận Leakage từ các kiểm tra đã thực hiện. Giới hạn: không có entity metadata, nguồn gốc feature hoặc timestamp tuyệt đối; kiểm tra near-duplicate có phạm vi đã nêu. Không thể suy ra Public Score/Rank hay Top 5% từ EDA/local validation.
