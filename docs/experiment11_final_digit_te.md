# Experiment11 — Full-data Digit-TE candidate

Mục tiêu: tạo candidate riêng từ A1 đã đạt practical gate của Experiment10. Calibration dùng để chọn rounds, không independent performance evaluation. Giữ S2 model/submission và mọi artifacts cũ.

## Commands và resume

```powershell
& 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe' scripts/train_final_digit_te.py --preflight-only
& 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe' scripts/train_final_digit_te.py
& 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe' scripts/train_final_digit_te.py --validate-only
```

Default run xác minh config/code/data/package checksums trước reuse checkpoints. Completed calibration folds không train lại. Final model checkpoint có metrics/hash được load lại; full-data model không retrain nếu đã verified. Unverified existing model/encoder/candidate files gây dừng, không ghi đè. Preflight-only không train hoặc xác nhận submission ready. Validate-only load model/encoder, reconstruct42 features cho first1000 test rows và kiểm candidate CSV, không training.

## Encoder semantics không đổi

Reuse nguyên `src/digit_key_target_encoder.py` và `src/digit_key_training.py` của Experiment10, được kiểm source SHA256. Six source float columns, integer/tenths/cents rules, int64 keys, float64 TE và order24+18 không đổi. Không code encoder mới, không đổi m20 hoặc seed731. Categorical vocabulary fit observed training values, unknown thành missing theo S2.

Trong mỗi calibration fold, training subset T nhận5-way cross-fitted TE từ complement-only counts/sums/prior. Validation V nhận mapping fit toàn T, không V labels. Native vocabulary chỉ T. Stratified5Fold calibration seed42, cap6000/patience200, CPU2. Selection là median cả5 best iterations, không scaling, không lấy highest-AUC fold; bất kỳ cap-limited/unknown convergence hoặc methodological failure dừng trước final refit.

Full-data training dùng CF features của toàn699.960 labelled rows, không dùng full-map encodings để fit model. Existing helper còn tạo transient inference-only probe từ full mapping; probe không được dùng để train. Sau model fit, một persistent inference mapping được fit bằng toàn labelled population, serialize riêng và dùng cho official test/future inference. Không test statistics/labels hoặc external data.

Full-training CF complements có559.968 rows; persistent inference mapping có699.960 rows, lớn hơn25%. Vì counts/prior/shrinkage khác nhau, training và inference TE distribution có thể khác. Đây là diagnostic, không lý do tự sửa rules/rounds/threshold. Không nhân boosting rounds theo tỷ lệ1,25.

## Serialized pipeline

Folder `results/models/s2_digit_te_final/` gồm model.joblib,encoder.joblib,schema.json,encoder_metadata.json. Encoder metadata lưu prior,n,source columns,key rules,feature order và implementation checksum. Model và encoder là fitted artifacts của chính project; không load external model/prediction bank.

Candidate `results/submissions/submission_s2_digit_te.csv` dùng sample_submission làm template. Phải đủ299.984 rows,đúng IDs/order/schema,finite probabilities trong[0,1],không hard/constant labels. Chỉ ready sau save/reload inference parity và CSV readback. Reload tolerance khóa trước: rtol1e-12,atol1e-12 trên first1000 test rows; tests kiểm thêm unseen fallback/schema/priors/categorical handling và full scope integrity.

## Resources và failure

CPU2,sequential. Guards1536MiB available trước phase/load,1024MiB trước fit,memory RSS limit2GiB. Main-run active budget45min kế thừa guard của Experiment10 và tích lũy qua resume. Callback kiểm mỗi25 iterations; encoding kiểm qua complements. Chỉ message của shared timeout helper còn tên Experiment10, guard áp dụng cho process Experiment11. Không tự đổi cap/patience hoặc mở budget khi lỗi.

Memory sampling0,2s ghi RSS/private/min available trong từng phase; không coi là exact OS peak. Source/config/data mismatch hoặc cap/methodological failures dừng an toàn và giữ partial artifacts. Không báo candidate ready khi reload/parity chưa đạt.

## Confirmation draft — chưa chạy

`configs/experiment11_confirmation_draft.json` và `results/evaluations/experiment11/confirmation_protocol_draft.md` chỉ là draft. Proposed seed3407,outer3fold,inner rounds selection,phase-local CF,paired2000-bootstrap diagnostics,practical gate đã định trước. Không tạo confirmation indices/train/predict/metrics. Seed mới trên cùng labelled rows chỉ robustness confirmation, không independent test. Candidate CSV không có nghĩa A1 là final winner.

Notebook11 đọc artifacts, không auto retrain. Không upload Kaggle,push GitHub hoặc tự chạy challenger/confirmation. Old artifacts được kiểm trước/sau bằng SHA256.
