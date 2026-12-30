# Experiment10 — Compact Digit-Key Cross-Fitted Target Encoding

Một fixed A1: S2 original24 +18 smoothed risk features. Không HPO, external data, ensemble hoặc feature subsets. Reference OOF dùng lại Stage4A1.

## Chạy và resume

```powershell
& 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe' scripts/run_digit_key_te.py --preflight-only
& 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe' scripts/run_digit_key_te.py
```

Có thể dùng `--seed 42` hoặc `--seed 2026`. Chạy lại cùng lệnh xác minh config/data/code/checksums và reuse completed fold checkpoints; không cần một resume flag riêng. Không rerun các stages cũ. Không dùng `--preflight-only` để kết luận experiment đã hoàn tất.

## Definitions đã khóa

Six columns: amount_usd,hours_since_last_txn,distance_from_home_km,account_balance_usd,velocity_score,merchant_risk_score. Source snapshot scriptVersion369071572 Cell39 xác nhận floor(x+1e-9),floor(10x+1e-6),rint(100x)%100. Cents là modulo decimal remainder; tenths là truncated numeric value, không modulo10. Rint ties-to-even, mathematical floor cho negatives và Euclidean modulo100; missing/Inf/overflow dừng. Source chỉ đọc, không execute. Raw CSV numeric arithmetic train/test được đối chiếu Decimal trước training, không lấy test statistics cho mapping.

Feature order column-major: integer,tenths,cents cho từng source column. Keysint64; TEfloat64, không thay original dtypes/values. Tổng42 features; không thêm raw digits/cents hoặc per-value TE ngoài18 keys.

## Scope của labels

Trong mỗi permitted training population T, Stratified5Fold shuffle seed731. Held-out encoding chunk được map từ complement-only count,positive sum và prior; m20. Unseen nhận prior của chính fit subset. Các chunk assignments được lưu npy, hash global training/held indices và prior được lưu JSON. Mỗi training row encode đúng một lần, không chứa own label trong mapping/prior.

Validation V chỉ truyền inputs, không labels, vào encoder. Mapping fit mới trên toàn T để transform V. Inner phase chỉ dùng inner-training labels; inner-validation labels chỉ early stopping. Outer refit cross-fit lại toàn outer training và mapping toàn outer training để predict outer validation. Không reuse TE từ một population khác hoặc fit toàn699.960 rows trước CV.

## Pipeline reuse

Reuse existing frequency phase orchestration, shallow inner_fit/outer_fit, schema utilities và run_cv checkpoints bằng adapters trong process, restore trong finally. Không sửa source files của stages cũ. Legacy phase log labels có chữ frequency là tên utility được reuse; experiment/output/config vẫn là Experiment10 digit TE. Diagnostics và integrity proof được ghi trước từng phase model fit.

## Tests

Runner thực thi EncoderTests và OuterValidationPerturbationTests trước main experiment, lưu pretraining_tests.json/.txt. Perturbation test có2 tiny LightGBM fits16 rounds với toy-specific min_child2 để đảm bảo test không constant; đây không phải A0 hoặc experiment configurations mới. Nó kiểm **outer** validation labels với fixed rounds không được dùng bởi encoder/model fitting. Inner validation labels vẫn được phép ảnh hưởng early stopping theo protocol.

Sau khi đủ OOF, chạy riêng CompletedExperimentTests để kiểm actual split populations, priors, assignments, originals, metrics và source/artifact hashes; không cần rerun toy models nếu code không đổi. Tổng9 test methods nếu toàn bộ đạt, bao gồm6 pretraining và3 completed-experiment methods. Không gọi tests passed trước khi thực thi.

## Resource và failure policy

CPU2, tuần tự. Giữ1536MiB available trước load/seed và1024MiB trước phases/fits; additional RSS limit2GiB, active model-run wall budget2700s. Callback kiểm tra mỗi25 boosting iterations, preprocessing kiểm tra qua phases/encoder folds. Resource usage tích lũy qua resumes, không cộng thêm45 phút sau một lần dừng. Peak RSS lấy mẫu0,2s trong fold, không phải absolute OS peak. Test/report durations tách khỏi main-run budget.

SHA256 protocol/code/data/package versions khóa trước main fits. Nếu code bug cần sửa sau experimental results, ghi revision và kết quả đã xem; không trộn checkpoints của implementation khác. Memory/time failure giữ partial outputs, không sửa thresholds/keys/m hoặc tự mở budget.

## Selection

Mỗi seed mean delta≥+0.0005,≥2/3 folds tăng,worst delta≥−0.001, convergence/method hợp lệ. Nếu đạt chỉ improvement_candidate, giữ final S2 model/submission nguyên vẹn. Không dùng seed3407 hoặc tự chạy finalist confirmation. Không đạt thì giữ A0, không tìm key/smoothing variants.

Notebook10 chỉ đọc saved artifacts, không train lại. Analysis/decision và inventory/manifest được tạo từ actual outputs khi hoàn tất.
