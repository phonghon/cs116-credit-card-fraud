# Experiment12 — tiếp tục sau dependency_blocked

Ngày15/11/2026. Giữ nguyên755 files có trước lượt tiếp tục, gồm blocked attempt,
notebook12 ban đầu, A1/S2 models/submissions và mọi Exp10/11 artifacts.
Lượt mới ghi vào `results/evaluations/experiment12_catboost/resumed_20261115/`.
Notebook tiếp nối: `notebooks/12_catboost_digit_te_recovery.ipynb`.

## Commands

Chạy từ `D:\UIT\CS116\Credit_Card_Fraud`:

```powershell
$mlPython = 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe'
& $mlPython -B -X utf8 scripts/run_catboost_digit_te_cv.py --preflight-only
& $mlPython -B -X utf8 scripts/continue_catboost_digit_te.py --run
& $mlPython -B -X utf8 scripts/run_catboost_digit_te_cv.py --validate-only
& $mlPython -B -X utf8 scripts/run_catboost_digit_te_cv.py --report-only
```

Preflight reuse read-only input/split/OOF audit của runner cũ nhưng chuyển outputs
sang namespace mới. Không chạy lại A1. API smoke checkpoint có3 tiny CPU fits;
chỉ kiểm correctness/categorical/early-stop/reload, không đánh giá performance.
Preflight-only khóa protocol sau API và22 tests, không main CV.

Main run xác minh config/code/data/package versions và SHA256 trước resume.
Completed fits/folds được reuse sau kiểm job/cache/predictions/model/curve hashes.
Original scientific plan có18 completed fits. Operational amendment01 cho một replacement: tối đa19 attempts/18 completed fits; không tự retry thêm failed attempts và không chạy seed3407.
Validate-only kiểm saved complete6fold OOF/checkpoints, không train.
Report-only tạo báo cáo/notebook từ saved artifacts, không train.

## Methodology và resources

Reuse nguyên `src/digit_key_target_encoder.py`:6 columns,3 keys mỗi column,
int64 keys,float64 TE,m20,K5,seed731,complement-only counts/sums/prior.
I/J vàT/V được encode riêng; không dùng full-data inference encoder hoặc
pre-encoded full-train features.24 original features giữ order/semantics;
5 categorical columns chuyển raw labels sang strings cho native CatBoost.

Mỗi outer fold fit depth2/4 trênI và early-stop bằngJ; highest inner bestAUC,
tie1e-5ưu tiên2. Actual refit iterations=best index+1,không scaling.
Cả hai inner fits phải hội tụ trướccap6000; nếu không dừng inconclusive.
Outer worker payload không chứaV labels,không outer eval_set/early stopping.
V targets chỉ chấm sau khi predictions đã được lưu và worker kết thúc.

CatBoost CPU2/Plain/SymmetricTree,LR.05,l2=3,bootstrapNo,cap6000/patience200.
Parent monitor giám sát combined parent+workerRSS≤3GiB,available≥2GiB;
violation kéo dài5s dừng,phase-start guard kiểm ngay,poll0.2s.
Worker wall≤600s; cumulative worker wall≤10800s,conservative gồm startup,
predict/serialization ngoài fitting. `used_ram_limit=3gb` chỉ soft hint.
Worker bị guard terminate không được coi early stopping hoặc valid score.

## Evaluation và quyết định

Primary duy nhất: probability blend0.50existing A1OOF+0.50CatBoostOOF.
Standalone secondary. Join theo original IDs,row indices,folds,targets;
chỉ tạo complete-seedOOF khi đủ3valid folds. Không weight/depth/seed search.

Gate mỗi seed42/2026: meanfoldDeltaAUC≥+.0005,≥2positive folds,
worstfold≥−.001 vàconvergence/methodology/OOF hợp lệ.
Bootstrap2000replicates,seed110731,stratafold×target,paired rowweights,
mean3foldDelta,95%percentileCI;diagnostic only,900s/seed diagnostic budget.
CI conditional on fixed predictions,không retraining variability/selection
bias/distribution shift. Hai seeds không independent datasets.

Correlation và100k fixed positive-negative pairs/fold là post-hoc diagnostics.
Không đổi model theo diagnostics hoặc Public score. Không train final CatBoost,
tạo submission,nộpKaggle,cài packages hoặc chạyTabM/Experiment13/seed3407.

Full DeepResearch2.0 chưa được tìm thấy trong project/attachments khi bắt đầu;
thiết kế tuân theo planned_protocol.json và cấu hình explicit người dùng.

## Monitoring revision

Windows venv d?ng launcher process; RSS/private trong original monitor b? s?t actualPython descendants. `monitoring_revision.json` ghi correction v? inner scores ?? th?y tr??c outer evaluation. Whole-tree watchdog v?i c?ng limits ???c b? sung trong fit2, kh?ng retrain ho?c ??i model/encoding/selection. First-fit full-tree peak ch?a ?o; original system available RAM guard v?n ho?t ??ng m?i fit. Entry `continue_catboost_digit_te.py --run` lu?n kh?i ??ng whole-tree watchdog khi resume.

?? t?m th?y v? ??c `C:\Users\ADMIN\Downloads\S6E11_Deep_Research_2_2026-11-15.md`; sections6/7/11/12/15 kh?p thi?t k? ?? kh?a. Xem research_context.json; kh?ng ??i protocol sau ??c b?o c?o.

## Recovery theo operational amendment 01

Đã rename/move chính notebook hiện tại, giữ toàn bộ27cellIDs; không copy hoặc tạo notebook thay thế. Các kết quả partial được giữ trong notebook và history_before_recovery.

Entry hiện tại vẫn là `scripts/continue_catboost_digit_te.py --run`. Watchdog dùng session JSONL single-writer và stdout heartbeat; wrapper/main kiểm session/PID/lease và fail closed. Không dùng trạng thái runtime_blocked lịch sử để bỏ qua heartbeat. Snapshot publication dùng unique temp và bounded retry.

Operational amendment giữ scientific protocol SHA256 nguyên vẹn, cho tối đa19 attempts/18completed fits để thay một interruptedfit; budget10800s không tăng. Bảy checkpoints và hai outerfolds đã validated và được reuse. Failed-attempt logs không bị ghi đè; replacement dùng suffix_attempt09. Tests tổng hợp trong watchdog_regression_tests.json và checkpoint_recovery_validation.json.

Notebook12 ban đầu đã vắng trước recovery theo snapshot đầu lượt; không tạo lại. Không chạm notebooks00–11, A1/S2 hoặc Exp10/11.
