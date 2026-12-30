# Stage 3A — Chạy lại và resume

```powershell
Set-Location 'D:\UIT\CS116\Credit_Card_Fraud'
& 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe' scripts/run_stage3a.py
& 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe' -m unittest discover -s tests -p test_stage3a.py -v
```

Runner xác minh Stage 1/2 chỉ bằng thao tác đọc; không gọi lại các runner cũ. Reference 24-feature seed 42 được tái sử dụng từ Stage 2. Thứ tự mới: full 24-feature seed 2026, bỏ cờ scam seed 42, bỏ cờ scam seed 2026. Không gọi XGBoost.

Toàn bộ CV implementation được tái sử dụng từ `scripts/run_cv.py`. Chỉ chuyển biến output directory của module trong tiến trình runner sang `stage3a`, rồi khôi phục bằng finally; không sửa file hoặc hành vi mặc định Stage 2. Các output, checkpoint và config lock chỉ được ghi ở Stage 3A. Khi resume, checksum prediction checkpoint, OOF metrics, raw data, protocol/package versions và source của CV/preprocessing được kiểm tra; config khác thì dừng để tránh trộn kết quả.

Giữ nguyên tất cả learner hyperparameters, kể cả random_state=42. Thay outer split seed thành 2026, inner seed = outer seed + fold number (2027/2028/2029). Ablation seed 42 dùng trực tiếp cả outer/inner indices từ Stage 2. Số cây chọn lại qua inner validation theo cùng procedure, không cố định số cây cũ. Giữ 2 CPU threads và memory guards 1536 MiB trước load/experiment, 1024 MiB trước mỗi fit/refit.

Nếu thiếu RAM, runner lưu blocked_memory và dừng; không giảm guard hoặc đóng ứng dụng. Kiểm tra thủ công:

```powershell
Get-CimInstance Win32_OperatingSystem | Select-Object @{Name='AvailableMiB';Expression={[math]::Round($_.FreePhysicalMemory/1024)}},@{Name='TotalMiB';Expression={[math]::Round($_.TotalVisibleMemorySize/1024)}}
```

Notebook `03_validation_robustness.ipynb` chỉ trình bày artifacts thực tế, không tự huấn luyện. Chọn đúng interpreter ml-gpu. Kết quả tổng hợp: `results/evaluations/stage3a/experiment_summary.json`; phân tích: `ablation_comparison.md`, `analysis.md`; trạng thái: `run_state.json`; danh sách file và checksums: `files_created.md`, `artifact_manifest.json`.

Mỗi OOF có đúng một prediction cho mỗi row gốc; không gộp OOF của hai seeds làm samples độc lập. Paired ablation chỉ so trong cùng seed. Không dùng chênh lệch fold cùng số giữa seeds như paired estimate. Ablation đo predictive contribution dưới procedure hiện tại, không chứng minh có/không Leakage hoặc thời điểm availability. Stage 3A không triển khai HPO, Feature Engineering, Ensemble, submission mới hoặc milestone kế tiếp.
