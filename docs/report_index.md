# Tra cứu đồ án cuối kỳ CS116 · Credit Card Fraud Detection

Dùng mục lục này để tìm notebook, số liệu và bằng chứng cho báo cáo. Bài toán dự đoán `is_fraud` trên dữ liệu Kaggle S6E11. Chỉ số chính là ROC-AUC. Kết quả local và Public Leaderboard dùng các tập đánh giá khác nhau.

| Kết quả dùng trong báo cáo | ROC-AUC | Nguồn |
| --- | ---: | --- |
| R21-01 tự huấn luyện, xác nhận nested CV với seed 3407 | 0.950275 | [E26 · xác nhận finalist](../results/evaluations/experiment26_locked_confirmation/final_report_vi.md) |
| R21-01 tự huấn luyện, áp dụng luật public Z1–Z6 | 0.95104 Public | [E29 · hồ sơ khóa và điểm Kaggle](../results/evaluations/experiment29_public_oof_complementarity/lock_decision.json) |
| Dennis, dự đoán tái lập từ nguồn public | 0.95794 Public | [E29 · hồ sơ khóa và điểm Kaggle](../results/evaluations/experiment29_public_oof_complementarity/lock_decision.json) |
| P02, kết hợp Dennis với R21-01 | 0.95794 Public | [E28 · thiết kế blend](../notebooks/28_rank_ensemble_followup.ipynb) · [Điểm đã ghi](../results/evaluations/experiment29_public_oof_complementarity/lock_decision.json) |

P02 hòa Dennis đến độ chính xác Kaggle hiển thị. Các điểm Public trên bảng được ghi từ kết quả người dùng đã cung cấp. E27 xác minh file suy luận của R21-01 gốc. Điểm 0.95104 gắn với biến thể có Z1–Z6. [E27 · kiểm tra file suy luận](../results/evaluations/experiment27_final_submission/final_report_vi.md)

| Giai đoạn | Nội dung | Mở từ đây |
| --- | --- | --- |
| Dữ liệu và baseline | EDA, audit dữ liệu, LightGBM holdout, CV, độ vững, dò siêu tham số | [EDA](../eda/00_eda.ipynb) · [Audit](dataset_audit.md) · [Notebook 00](../notebooks/00_data_audit.ipynb) · [Notebook 01](../notebooks/01_baseline.ipynb) · [Notebook 02](../notebooks/02_cross_validation.ipynb) · [Notebook 03](../notebooks/03_validation_robustness.ipynb) · [Notebook 04](../notebooks/04_lightgbm_hpo.ipynb) |
| S2 và đặc trưng | LightGBM nông, suy luận, đặc trưng chọn lọc và frequency encoding | [Notebook 05](../notebooks/05_shallow_lightgbm.ipynb) · [Notebook 06](../notebooks/06_final_s2_submission.ipynb) · [Notebook 07](../notebooks/07_targeted_feature_engineering.ipynb) · [Notebook 08](../notebooks/08_frequency_encoding.ipynb) |
| E10–E17 | Digit TE, CatBoost, TabM, crossed TE, benchmark, audit public và hierarchical TE | [Notebook 10](../notebooks/10_digit_key_target_encoding.ipynb) · [11](../notebooks/11_final_digit_te_candidate.ipynb) · [12](../notebooks/12_catboost_digit_te_recovery.ipynb) · [13](../notebooks/13_tabm_mini_ple.ipynb) · [14](../notebooks/14_generator_aware_crossed_te.ipynb) · [15](../notebooks/15_classical_ml_benchmark.ipynb) · [16](../notebooks/16_public_methods_audit.ipynb) · [17](../notebooks/17_per_value_hierarchical_te.ipynb) |
| E18–E24 | GLM + boosting, XGBoost, ensemble nội bộ, CNN, GPT-2 và audit nguồn dữ liệu | [Notebook 18](../notebooks/18_glm_initialized_lightgbm.ipynb) · [18.5](../notebooks/18_5_full_refit_submission.ipynb) · [19](../notebooks/19_xgboost_digit_te.ipynb) · [20](../notebooks/20_plain_joint_glm.ipynb) · [20.5](../notebooks/20_5_g5_boost_full_refit.ipynb) · [21](../notebooks/21_self_generated_ensemble.ipynb) · [21.5](../notebooks/21_5_frozen_ensemble_submission.ipynb) · [22](../notebooks/22_shared_digit_cnn.ipynb) · [23](../notebooks/23_target_first_gpt2.ipynb) · [24](../notebooks/24_original_data_provenance.ipynb) |
| E25–E27 | Chọn R21-01, xác nhận độc lập theo split nội bộ và kiểm tra suy luận | [E25 · chọn ensemble](../results/evaluations/experiment25_final_ensemble/final_report_vi.md) · [E26 · xác nhận](../notebooks/26_locked_finalist_confirmation.ipynb) · [E27 · file suy luận](../notebooks/27_final_integrity_submission.ipynb) |
| E28–E29 | Blend theo rank với dự đoán public, chấm OOF và quyết định dừng | [Notebook 28](../notebooks/28_rank_ensemble_followup.ipynb) · [Notebook 29](../notebooks/29_public_oof_complementarity.ipynb) · [Bảng OOF E29](../results/evaluations/experiment29_public_oof_complementarity/recipe_summary.csv) · [Hồ sơ khóa](../results/evaluations/experiment29_public_oof_complementarity/lock_decision.json) |

## Cấu trúc workspace

- `data/raw/` chứa train, test và mẫu submission. `references/` và `results/research/` lưu nguồn public và bằng chứng audit.
- `eda/` chứa notebook phân tích khám phá dữ liệu. `notebooks/` chứa audit và các notebook thực nghiệm. `configs/`, `scripts/`, `src/` và `tests/` lưu cấu hình, mã chạy, mã dùng chung và kiểm thử. [README đồ án](../README.md)
- `results/evaluations/` lưu metrics, OOF, biểu đồ, mô hình và checkpoint theo thí nghiệm. Các nhóm `encoding/`, `checkpoints/` và `model_bundle/` có thể được dùng khi xác minh hoặc tái lập kết quả.
- `results/submissions/` lưu các CSV suy luận. Những CSV được chấm ở E28 và các bản đã khóa có đường dẫn và checksum trong hồ sơ E29.

## Artifact cục bộ

Repo Git lưu số liệu đã tổng hợp và mã dùng để tái lập. Dữ liệu gốc, checkpoint, dự đoán theo từng giao dịch và cache lịch sử được lưu cục bộ. Một số notebook cần các artifact từ những lượt chạy trước để kiểm tra checksum hoặc tiếp tục suy luận.
