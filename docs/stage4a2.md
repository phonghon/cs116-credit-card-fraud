# Stage 4A2 — Hai risk interactions như một nhóm

```powershell
Set-Location 'D:\UIT\CS116\Credit_Card_Fraud'
& 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe' scripts/run_stage4a2.py
& 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe' -m unittest discover -s tests -p test_stage4a2.py -v
```

Protocol `configs/stage4a2_protocol.json` được khóa trước training. A0 tái sử dụng S2 OOF Stage4A1; A1 thêm đúng `cvv_x_newmerchant` và `velocity_x_count24` bằng float64 row-wise. Boolean chỉ chấp nhận bool hoặc numeric 0/1; strings không tự ép bool. Dừng nếu thiếu cột, dtype sai, NaN/Inf hoặc overflow. Original features/raw CSV giữ nguyên.

Chạy đúng 6 outer folds của seeds42/2026. `--seed 42` hoặc `--seed 2026` hỗ trợ subset/resume. Giữ nguyên toàn bộ S2 parameters, cap6000, patience200 và inner indices cũ. Không dùng final rounds2249: số đó dùng thông tin toàn train và không độc lập với outer labels. Preprocessing vocabulary chỉ fit inner training rồi outer training, không target encoding. Tái sử dụng `run_cv.run_experiment` và `shallow_training.run_fold`; chỉ bọc hàm inspect_model trong tiến trình runner để ghi thêm gain importance, khôi phục bằng finally. Không sửa code cũ hoặc train thêm models.

Memory guards giữ1536 MiB trước load/experiment,1024 MiB trước fits; CPU2 threads, tuần tự. Checkpoint fold/OOF được xác minh trước reuse; protocol/data/source/version khác config lock thì dừng. Không train full-data candidate, không sửa model/submission S2, không submit.

OOF subgroup diagnostics dùng training labels và OOF cũ; báo n/positive counts. Chỉ tính subgroup AUC khi có ít nhất20 samples mỗi lớp; fixed velocity/count bins chỉ dùng mô tả, không thêm làm features. Subgroup metrics không được dùng mở rộng feature set hoặc chỉnh search.

Improvement criteria trên từng seed: mean delta≥0.0005, ≥2/3 folds dương, worst fold delta≥−0.001, convergence hợp lệ. Không đạt thì giữ A0. F1/F2 đánh giá như một nhóm; importance cao không chứng minh lợi ích riêng hay tác động nhân quả. Sáu folds không độc lập, không claim statistical significance, Public Score chỉ theo dõi do người dùng cung cấp, không objective.

Notebook07 chỉ đọc artifacts. File kết quả/logs/checkpoints ở `results/evaluations/stage4a2/`. `analysis.md` và `files_created.md` ghi kết luận thực tế sau run; không có placeholder metrics cho experiment chưa chạy.
