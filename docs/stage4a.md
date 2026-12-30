# Stage 4A1 — Shallow LightGBM và convergence diagnostics

Protocol đăng ký trước training: `configs/stage4_protocol.json`. Hash và bản sao protocol lưu trong `results/evaluations/stage4a/experiment_config.json`. Không sửa protocol theo outer results. Chạy đúng S1=(2 leaves, depth 1), S2=(4,2), S3=(8,3), S4=(15,4), seeds 42 và 2026; không tạo hoặc đánh giá seed xác nhận thứ ba.

## Chạy và resume

```powershell
Set-Location 'D:\UIT\CS116\Credit_Card_Fraud'
& 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe' scripts/run_stage4a.py
```

Chỉ chạy một subset đã có trong protocol:

```powershell
& 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe' scripts/run_stage4a.py --config S2 --seed 42
```

`--config` chỉ nhận all/S1/S2/S3/S4; `--seed` chỉ nhận both/42/2026. `--output-dir` nhận thư mục riêng, từ chối data/models/submissions hoặc Stage cũ. Khi resume, config/data/version/source hash phải khớp. Experiment hoàn tất được xác minh OOF rồi đọc lại, không train lại. Fold đã hoàn tất được dùng lại sau khi kiểm tra checksum prediction. Fold chưa hoàn tất có thể cần fit lại; không gọi nó là successful experiment.

## Code reuse và validation

Tái sử dụng `run_cv.run_experiment` cho fold orchestration, checkpoints và OOF validation; `run_hpo.reference` để đọc baseline/splits; `fit_schema`, `transform`, `load_data`, `MemorySample`, `summarize` của các giai đoạn trước. Adapter `src/shallow_training.py` bổ sung hai fit functions vì utility cũ xóa model trước khi có thể kiểm tra callbacks, tree structure và model size. Không sửa scripts, utilities hoặc artifacts cũ. Runner chuyển output/adapter của module trong đúng tiến trình hiện tại rồi khôi phục bằng finally; không chạy song song.

Baseline parameters giữ nguyên ngoài leaves/depth/n_estimators theo protocol: learning_rate=0.05, min_child_samples=50, reg_lambda=1, subsample/colsample=1, max_bin=127, learner random_state=42. Cap=6000 và patience=200. Đây là comparison giữa training configurations có budget khác reference, không phải causal effect chỉ riêng số leaves.

Outer và inner indices giữ nguyên từ Stage 2/3A. Vocabulary fit trên inner training, validation unknown -> missing; model chọn rounds trên inner validation. Vocabulary/model fit lại trên toàn outer training, không có outer labels hoặc eval_set trong outer refit. Predict outer validation một lần, rồi chấm AUC/AP. Giữ 24 features, không FE, external data, HPO hoặc blending.

## Convergence

Adapter capture `EarlyStopException` và iteration xảy ra exception. LightGBM cũng dùng exception này khi chạm vòng cuối để trả model tại best iteration; vì vậy exception tại cap không được xem là early stopping trước cap. Learning curve dùng validation AUC theo từng iteration, không chấm train AUC mỗi iteration. Sau fit mới tính train AUC của model được chọn.

`round_ratio=best_iteration/6000`: <0.90 không có cảnh báo gần cap; ≥0.90 có cảnh báo. Không có early stopping trước cap và đã đánh giá hết 6000 rounds thì `inconclusive_due_to_cap`, kể cả best iteration thấp hơn 90% cap. Không tự nâng budget. No-cap-warning không chứng minh tối ưu toàn cục.

Model structure được kiểm tra từ `dump_model` của các trees thực sự giữ lại: leaf count và depth min/mean/max, tree count và kích thước model text UTF-8. Root leaf có depth 0; stump thực sự có depth 1. Leaf-wise growth không ép balanced tree. Số cây outer refit phải đúng selected rounds; vượt grid hoặc sai count thì dừng để điều tra.

## Selection và diversity

Improvement candidate: trên **mỗi seed**, mean delta AUC vs tuned ≥0.0005, ít nhất 2/3 folds tăng, không fold giảm quá 0.001; convergence/methodology hợp lệ. Diversity candidate: mean delta ≥−0.001 trên mỗi seed và ranking có khác biệt, convergence hợp lệ. Không đặt correlation threshold sau khi xem kết quả. Tính Spearman/Pearson theo fold trước, báo mean theo seed. Mean absolute percentile-rank difference và top 1% overlap chỉ là diagnostics; top-set ties dùng stable sorting theo row order.

Cap-limited được ưu tiên trạng thái inconclusive, không suy ra kém vì capacity. Sáu folds từ hai seeds không độc lập; không tuyên bố statistical significance. Không tạo blend hoặc candidate submission. Nếu cần xác nhận finalist, đó là milestone riêng sau khi khóa lựa chọn; không tạo seed thứ ba trong Stage 4A1.

## Resources và tests

Giữ CPU 2 luồng, tuần tự; RAM available tối thiểu 1536 MiB trước load/experiment, 1024 MiB trước mỗi fit/refit. Không hạ guard hoặc đóng process. Kiểm tra thủ công:

```powershell
Get-CimInstance Win32_OperatingSystem | Select-Object @{Name='AvailableMiB';Expression={[math]::Round($_.FreePhysicalMemory/1024)}}
& 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe' -m unittest discover -s tests -p test_stage4a.py -v
```

Tests có synthetic inner data rất nhỏ để xác nhận callback cap/natural stop, không phải experiment trên dataset cuộc thi. Test integration kiểm tra các OOF đã chạy, protocol hash, params/schema, curve length/rounds, tree shape/count và Spearman theo fold.

Notebook `05_shallow_lightgbm.ipynb` chỉ đọc artifacts, không tự train. Kết quả trong `results/evaluations/stage4a/`: OOF tám configuration/seed pairs, fold checkpoints, learning curves, comparison, convergence, correlations, resource logs và selection theo protocol. Danh sách đầy đủ ở `files_created.md` sau khi hoàn tất.

Tài liệu API đã đối chiếu: [early_stopping](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.early_stopping.html), [Booster diagnostics](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.Booster.html), cùng source callback của LightGBM 4.7.0 đang cài.
