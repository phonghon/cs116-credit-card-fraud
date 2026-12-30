# Stage 4B — Exact-value audit và train-only LOO frequency

Mục tiêu: kiểm định một nhóm frequency features so với S2 original 24 features. A0 dùng lại OOF Stage4A1, không dùng hai interactions bị loại ở Stage4A2.

## Cách chạy

Từ project root, dùng PowerShell và đúng Python hiện có:

```powershell
& 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe' scripts/run_stage4b.py --audit-only
& 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe' scripts/run_stage4b.py
& 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe' -m unittest tests.test_stage4b -v
```

`--seed 42` hoặc `--seed 2026` chỉ xử lý seed tương ứng. Chạy lại cùng lệnh sẽ xác minh và reuse checkpoints thành công, không train lại các folds đã hoàn tất. Code/data/protocol/package thay đổi sẽ bị từ chối để tránh trộn checkpoints. Không cần flag resume riêng.

## Audit và lựa chọn

Audit chỉ đọc 24 feature columns, không đọc ID/target. Binary/bool và native categorical bị loại. Eligibility: train repeated-row ratio ít nhất 10%, không missing/Inf hoặc collision giữa exact numeric CSV và numeric parser. Tối đa 3 cột theo repeated-row ratio giảm dần, unique count giảm dần, tên cột tăng dần. Quy tắc được lưu trước audit, danh sách và protocol được khóa trước model training. Train/test overlap chỉ mô tả, không quyết định chọn cột.

Raw CSV tokens được canonicalize bằng Decimal để coi `1.0` và `1.00` là cùng giá trị số; không rounding. Audit đối chiếu số unique và repeated-row ratio với numeric values thực sự được pipeline S2 đọc. Số decimal places chỉ là bằng chứng về precision của CSV, không chứng minh nguồn tạo synthetic data. Frequency histogram lưu số unique values theo số lần xuất hiện.

Ba cột được rule chọn là `customer_age`, `card_age_months`, `time_of_day_hour`. Đây là discrete numeric có repeated-row ratio 100%; sự lặp lại có thể phản ánh miền giá trị hữu hạn. Kết quả của nhóm này không đại diện cho mọi encoding trên continuous variables.

## Encoding và CV

Training dùng `(count_train(v)-1)/(N_train-1)`; validation dùng `count_train(v)/N_train`; unseen bằng 0. Encoder không đọc target, không rounding, kiểm tra N>1 và finite/range [0,1]. Giữ original columns; thêm đúng 3 float64 features có suffix `_loo_frequency`.

Inner phase fit encoder và categorical vocabulary chỉ trên inner training. Outer refit tạo encoder/vocabulary mới chỉ trên outer training, refit với inner best iteration. Không fit mapping trước CV trên toàn train, không đưa validation/test vào mapping, không dùng final rounds2249. Original categorical unknowns vẫn theo S2 thành NaN.

LOO có thể tạo distribution shift: training singleton có frequency 0, trong khi cùng value xuất hiện ở validation sẽ có frequency dương nếu gặp một lần trong training. Báo cáo zero/singleton/unseen counts và mean/std/quantiles riêng cho cả hai phases, kèm SHA256 của training/validation indices.

## Selection và giới hạn

Mỗi seed phải có mean delta ROC-AUC ≥+0.0005, ít nhất 2/3 folds tăng và worst delta ≥−0.001, convergence và phương pháp hợp lệ. Nếu không đạt, giữ A0. Gain importance chỉ giải thích model usage, không quyết định giữ features. Không sửa method/danh sách/ngưỡng sau outer scores; không có A2 hoặc seed thứ ba.

S2 parameters, cap6000, patience200, learner seed42 không đổi. CPU2 threads, tuần tự; guards1536MiB trước load/experiment, 1024MiB trước từng phase/fit. Model giải phóng sau fit/refit. Checkpoint sau mỗi fold. Log và run_state ghi lỗi memory/exception; resume xác minh hashes trước khi tiếp tục.

Notebook08 chỉ đọc artifacts. Không train full-data candidate, tạo submission, external lookup, HPO hoặc ensemble. Các artifacts cũ được kiểm tra read-only bằng snapshot SHA256, không gọi các hàm preservation cũ có side effects.
