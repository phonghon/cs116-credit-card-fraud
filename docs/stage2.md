# Stage 2 — Reliable Cross-Validation và Strong Baseline Comparison

## Trạng thái

Trạng thái thực tế nằm trong `results/evaluations/stage2/run_state.json`. Nếu là `blocked_memory`, chưa được xem experiment đang thiếu là thành công. Không có CSV/metrics rỗng để đại diện cho experiment chưa chạy. Notebook có thể trình bày trạng thái chuẩn bị/chặn RAM; điều đó không có nghĩa training CV đã chạy.

Stage 1 được kiểm tra bằng utility `verify_saved_run` hiện có: checksum config/raw/models/predictions/submission và tính lại ROC-AUC từ CSV. Snapshot SHA-256 của 48 file hiện hữu được lưu trước khi triển khai Stage 2. Stage 1 đã được chạy lại lúc 20:55–20:56 ngày 13/11/2026 theo log; snapshot bảo toàn phiên bản hiện tại, không dựa vào thời gian fit cũ trong lời tóm tắt trước.

## Protocol cố định

- Outer: Stratified 3-Fold, shuffle=True, seed 42, cùng fold indices cho mọi experiment.
- Inner: chia 80/20 từ outer training bằng stratified split, seed = 42 + fold number (43, 44, 45).
- Chỉ inner training fit vocabulary categorical; inner validation dùng early stopping ROC-AUC, patience 100.
- Refit vocabulary trên toàn bộ outer training; train một model mới với số cây đã chọn. Không có early stopping hoặc eval_set ở outer refit.
- Dự đoán outer validation trước khi đọc nhãn outer validation để tính metric. Không dùng best iteration=314 của Stage 1 làm số cây cố định.
- Giữ 24 feature từ Dataset Audit, bỏ id/target. Không scaler, target encoding, SMOTE hoặc class weighting. Tái sử dụng `fit_schema`, `transform`, `load_data` và `class_distribution` của Stage 1; không sửa các utility cũ.
- Dataset Audit hiện có chưa cung cấp entity ID lặp hay timestamp tuyệt đối; exact/rounded duplicate bằng 0 theo phạm vi kiểm tra Stage 1. Chưa có căn cứ GroupKFold/TimeSeriesSplit; giới hạn metadata vẫn còn.

Test với category chỉ xuất hiện ngoài training xác nhận unknown -> missing. pandas 3.1.0 hiện xử lý đúng; utility Stage 1 phát cảnh báo rằng cách khởi tạo Categorical với unknown value sẽ thay đổi trong pandas 4. Không đổi package/utility Stage 1 trong giai đoạn này.

## Experiments

1. **LightGBM**: giữ nguyên toàn bộ hyperparameters baseline, tối đa 1.500 cây. CV thay đổi phạm vi chọn số cây qua inner validation theo yêu cầu.
2. **XGBoost**: chỉ sau khi LightGBM hoàn tất và OOF đã kiểm tra. CatBoost chưa cài; không cài thêm. XGBoost 3.4.1 đã import được, dùng CPU hist, native categorical, depth=6, learning_rate=0.05, tối đa 1.500 cây, min_child_weight=5, L2=1, 2 luồng. Đây là một cấu hình cố định, không HPO. Native categorical và API tham khảo [tài liệu chính thức](https://xgboost.readthedocs.io/en/stable/tutorials/categorical.html), [Python API](https://xgboost.readthedocs.io/en/stable/python/python_api.html).
3. **Targeted ablation** nếu còn đủ RAM: LightGBM bỏ duy nhất `is_ai_generated_scam_attempt`; giữ nguyên outer/inner splits và hyperparameters, tự chọn số cây bằng inner validation theo cùng quy tắc. Đây là sensitivity analysis, không phải challenger thứ hai.

Config lưu ở `configs/cv.json`; LightGBM params đọc từ `configs/baseline.json`, không ghi đè file đó. Effective config, raw checksums và package versions khóa ở `cv_config_used.json`; config/data/version khác thì script dừng để tránh trộn checkpoint.

## Kiểm soát tài nguyên và tiếp tục run

Không chạy folds/models song song. Mỗi fold giải phóng inner model trước outer refit, giải phóng outer model sau prediction và gọi garbage collection. Không lưu nhiều model trong RAM, không tạo submission/model full mới.

Yêu cầu ít nhất **1.536 MiB RAM available** trước nạp dữ liệu và trước một experiment bổ sung, **1.024 MiB** trước mỗi inner fit/outer refit. Đây là ngưỡng dự phòng thực hành, không đảm bảo peak trong mọi điều kiện. Ước lượng trước chạy: khoảng 400–800 MiB RSS LightGBM và 500–1.000 MiB XGBoost; đo thực tế bằng sampler mỗi 0,2 giây khi chạy. Báo cả sampled peak RSS, private memory và minimum available; sampled peak có thể bỏ sót đỉnh ngắn.

Nếu thiếu RAM: lưu trạng thái/lỗi/phạm vi fold vào Stage 2, dừng training. Người dùng đóng bớt tab trình duyệt/ứng dụng không dùng; không tự đóng process. Sau khi giải phóng lên khoảng 2 GiB để có dư địa, chạy lại cùng lệnh. Các fold hoàn tất có checkpoint JSON/NPY, được xác minh checksum rồi dùng lại; không phải train lại những fold đó.

```powershell
Set-Location 'D:\UIT\CS116\Credit_Card_Fraud'
& 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe' scripts/run_cv.py
```

Không hạ ngưỡng để cố chạy khi thiếu RAM. Theo dõi `run_log.txt` và `run_state.json`. Một lỗi trước experiment tiếp theo không làm biến kết quả chưa chạy thành kết quả hợp lệ.

## OOF và so sánh

`cv_splits.npz` lưu cả outer và inner row indices. OOF CSV có row_index, id, fold, y_true, prediction theo đúng thứ tự train gốc. Mỗi dòng có đúng một outer prediction. Kiểm tra split partition, class presence, coverage, ID, probability finite/[0,1], tính lại từng fold AUC/AP và pooled OOF AUC.

`cv_results.csv` ghi metric từng fold, inner/outer durations, best iteration và sampled memory. `cv_summary.json` phân biệt **mean fold ROC-AUC** và **pooled OOF ROC-AUC**, Std tính với ddof=1. Training time là tổng inner fit + outer refit, không gồm preprocessing/predict/bootstrap. Lưu cả wall time riêng.

Khi có challenger: paired fold differences, Pearson/Spearman correlation trên toàn bộ OOF. Nếu đủ RAM sau training, thực hiện 200 paired stratified bootstrap replicates, seed 42, dùng chung row resampling cho hai model. AUC weighted-rank có xử lý ties, đã test đối chiếu resampling tường minh. CI chỉ có điều kiện trên các predictions đã fit; không phải test độc lập, không phản ánh đầy đủ training/split uncertainty vì các folds có training sets giao nhau. Không kết luận vượt trội từ một chênh lệch nhỏ hoặc từ CI này đơn lẻ.

Outer-train AUC chỉ mô tả gap với validation, không dùng lựa chọn model. Không so Stage 1 holdout với CV mean như cùng samples. Không dùng Public Score, không tự triển khai Stage 3.

Nguồn gốc/thời điểm quan sát cờ scam còn chưa xác minh; xem `feature_provenance.md`. Không kết luận Leakage từ tên hoặc từ kết quả ablation.

## Kiểm thử và notebook

```powershell
& 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe' -m unittest discover -s tests -p test_stage2.py -v
```

Tests dùng dữ liệu nhỏ/mocks cho split, phạm vi vocabulary/labels, outer refit, OOF lỗi, bootstrap ties và RAM guard; không train thử khi thiếu RAM. Test integration OOF thực tế được **skip rõ ràng** nếu chưa có CV summary. Test preservation kiểm tra nguyên vẹn Stage 1.

`notebooks/02_cross_validation.ipynb` mặc định chỉ hiển thị kết quả/trạng thái đã lưu để không vô tình train nhiều lần. Có thể đặt RUN_CV=True sau khi đủ RAM; notebook gọi đúng `run_cv` dùng chung. Chạy bằng interpreter `D:\UIT\.venvs\ml-gpu\Scripts\python.exe`. Notebook executor hiện có được dùng riêng cho notebook 02; không chạy lại hai notebook Stage 1 vì chúng sẽ cập nhật artifact cũ.

## Artifacts

Toàn bộ config đã dùng, trạng thái, verification, splits, OOF, metrics, checkpoint từng fold, so sánh và run log nằm ở `results/evaluations/stage2/`. File experiment chỉ xuất hiện sau khi có kết quả thật. Notebook mới ở `notebooks/02_cross_validation.ipynb`; code mới ở `scripts/run_cv.py`, `src/cv_analysis.py`; tests mới ở `tests/test_stage2.py`. Không chỉnh sửa README, notebook, code, model, metrics, split indices hoặc submission của Stage 1.
