# Stage 4A1.5 — Full-data S2 và candidate submission

```powershell
Set-Location 'D:\UIT\CS116\Credit_Card_Fraud'
& 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe' scripts/train_final_s2.py
& 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe' scripts/train_final_s2.py --validate-only
& 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe' -m unittest discover -s tests -p test_final_s2.py -v
```

Runner chỉ đọc artifacts cũ, không gọi lại các runner Stage 1–4A1. Khóa toàn bộ S2 params/features và raw checksums trong calibration_config.json trước fit. S2=4 leaves, depth 2, min_child_samples=50, learning_rate=0.05, L2=1, sampling baseline, CPU 2 luồng.

Calibration: Stratified 5-Fold, shuffle, seed 42 trên toàn train; vocabulary chỉ fit training fold. Cap=6000, patience=200, chỉ validation fold chọn rounds. Checkpoint JSON/curve sau mỗi fold; giữ indices cố định để resume. Median của cả năm best iterations là final rounds, không scale theo kích thước dataset, không chọn theo AUC tốt nhất. Scores calibration dùng cùng validation cho early stopping nên không phải independent test performance; bằng chứng generalization vẫn là Stage 4A1. Cap-limited, nếu có, được ghi rõ và không tăng budget.

Full model fit vocabulary trên toàn labeled train rồi train fixed rounds, không eval_set/test labels. Lưu joblib bundle gồm model/schema/config, schema JSON và metadata checksum. Resume đọc lại model đã có sau khi xác minh checksum. Candidate dùng sample template; đọc lại CSV kiểm tra bằng utility Stage 1, nạp lại model và so prediction 1000 test rows. File chưa có provenance thì dừng, không tự ghi đè.

Memory guards 1536 MiB trước load, 1024 MiB trước mỗi fit. Không đóng ứng dụng, cài packages hoặc thay environment. Notebook 06 chỉ hiển thị artifacts/trạng thái, không tự train. Các file calibration/model/submission chỉ xuất hiện sau khi thực sự chạy.

Leaderboard rank khoảng 80/Public AUC khoảng 0.95386 ngày 14/11/2026 là thông tin người dùng cung cấp, không phải score của candidate và không được dùng làm objective hoặc so trực tiếp với local CV để suy ra khoảng cách chất lượng. Không upload Kaggle tự động. Availability của cờ scam vẫn là giới hạn metadata đã ghi ở các stages trước.
