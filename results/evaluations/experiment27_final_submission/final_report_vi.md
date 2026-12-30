# Experiment27 — Final Integrity, Inference & Submission

## A. Kết luận

Submission đã được xác minh local và sẵn sàng upload thủ công khi `run_state.json.status=final_submission_ready`. R21-01 giữ nguyên GB0.75/B30.25 trong clipped-logit space, EPS1e-6, output probability sau sigmoid đúng pipeline lịch sử. **Chưa upload Kaggle, chưa có trạng thái Kaggle accepted hay Public score mới.** Không còn correctness blocker sau final validation.

## B. Bằng chứng và protocol

E25 protocol SHA256 `8a92a77530f5dad014ed27bb9bc5ed03b1498d43c92e492db2233795f93da629`; E26 `2396cd57711dbe5b7e281c583c937032b32ef1405f8e2829ad7768a51d8dfddd`; E27 `cde4749a70eb54a60c6da6d9aeb4edd1782ff7848d8f7b1e4e62472283a2d136`. Finalist recipe SHA `b71cf019bf9e8078779b7d5a63ed8f777b718a5490c160f849f5610a2481e271`. Development42/2026 AUC0.9501737156/0.9501590415 và confirmation3407 AUC0.9502752312, AP0.5298902463 là historical evidence; E27 không tính validation score mới, không dùng leaderboard để điều chỉnh.

## C. Hai bundle full-data

GB là G5 GLM riêng với60-key m50 TE và sparse joint OHE, cộng correction LightGBM42features/279trees. B3 là B2 GLM42features cộng correction LightGBM1110trees. Cả hai được huấn luyện trên699960rows từ trước; E27 không fit/refit và không dùng seed3407 fold models.

Bundle manifests, component checkpoints, original frozen protocols, encoder states, feature order, dependency versions và source hashes đã kiểm; chi tiết `model_bundle_integrity.json`. GB manifest `a905e8086e5b132d14327ea91d8ddd2f52b8c23ebef0bc06ea809acd777efdb1`; B3 manifest `9864c3a8dd02cde45b2a3a58313802dc080c88e3e6d1da34a202996d1090ee15`. E26 reporting-only recovery được xác minh theo amendment riêng, không bỏ qua nguồn không khớp.

## D. Schema và dữ liệu

Test đúng **299984rows**, `id` unique/không thiếu, đúng thứ tự template;24rawpredictors, correction input42orderedfeatures. Cột CSV output đúng `['id', 'is_fraud']`. Test không có target; giá trị cột is_fraud trong sample chỉ là template, không phải nhãn test. Dtypes, missing counts, vocabularies/unknown handling lưu tại `test_schema_validation.json`.

GB/B3 dùng đúng fitted encoders/scalers/OHE và raw/log1p semantics của từng bundle. Không fit statistics trên test, không đổi thứ tự dòng. Raw CSV SHA train `87eaa10b8d17a7e4f657b8da1c66242431338bdd8b6ad45861521ac0c0e9fbd5`, test `10f516959020357b565abaaa4fd25baae97fc2f536d0805695bb7cc15c1660f0`, sample `13fc6ed8b73de5329884ec490f2a0b750cf29a7cda772b78cfa0cf486f6f35fa`.

## E. Fresh inference và margin semantics

Đã chạy inference mới từ actual persisted models cho toàn bộ299984testrows/model, theo12chunks/model tối đa25000rows/chunk. Cả hai model còn được chạy full unbatched299984rows để đối chiếu chunked inference. Reloaded model probes1000rows và independent encoder/GLM/tree reconstruction đều pass exact equality.

Final margin=GLM decision_function + raw tree correction, cộng base đúng một lần, probability=expit(margin). Không dùng probability làm init margin hoặc sigmoid hai lần. Zero-fit runtime guard chặn estimator/preprocessor/target-map fitting và LightGBM train/update.

## F. Parity với predictions lịch sử

| Vector | Rows | Max absolute difference | Mean absolute difference | ID mismatches | Nonfinite |
|---|---|---|---|---|---|
| GB | 299984 | 0 | 0 | 0 | 0 |
| B3 | 299984 | 0 | 0 | 0 | 0 |
| R21-01 / historical submission | 299984 | 0 | 0 | 0 | 0 |

Exact tolerance **0** cho historical probabilities, frozen blend, checkpoint reload và full-vs-chunked. Raw blend score đối chiếu với phép tính gốc trên historical saved component probabilities; không giả định có một raw-score file lịch sử riêng. Scipy special.logit diagnostic: max raw-score difference=3.5527136788005009e-15, max probability difference=2.2204460492503131e-16, tolerance1e-12. Nếu khác0 ở diagnostic này, nguyên nhân là thứ tự phép tính floating point np.log(q)-np.log1p(-q) so với scipy.logit. CSV dùng phép tính production gốc, không đổi biểu diễn vì AUC invariant.

## G. CSV cuối

Path: `D:\UIT\CS116\Credit_Card_Fraud\results\submissions\submission_final_r21_01_e27.csv`. Rows299984, comma-separated UTF-8, không index column; finite probabilities[0,1], đúng ID/column/row ordering. CSV đã reload riêng bằng round-trip float parser và so sánh từng giá trị với fresh inference. Byte-identical historical CSV: **True**.

SHA256 **`181341f450dac201ebaacbd977dd0c2b10867c33356eec2b81c895598768694c`**.

Probability minimum=1.0000000000000008e-06, maximum=0.99985503625172534, mean=0.016584528655517808; distinct scores=299676. Không tối ưu thresholds hoặc calibration.

## H. Tests và resume

**46/46 tests actually executed**, failures=0, errors=0, skips=0. Bao gồm locks/source/recipe/schema, zero-fitting, atomic checkpoint corruption/protocol mismatch, exact blend, parity, all299984IDcoverage, CSV reload/checksum, report-only AST và actual artifacts.

Actual replay đã dùng lại completed member/chunk checkpoints, bảo toàn61files và không ghi lại finalCSV; không tạo inference chunks mới. Exclusive OS lock ngăn worker trùng. `--run` hỗ trợ resume chỉ matching frozen inputs/protocol; `--report` chỉ đọc saved artifacts, không inference hay train.

## I. Resource usage

CPU≤2, sequential model loading/inference, không GPU training, không Available RAM/RSS/runtime veto. Measured fresh inference/parity wall=32.291s; CPU=44.016s; peak sampledRSS=0.794GiB; minimum Available RAM observed=4.238GiB, sample0.5s. Scope không bao gồm source/historical hashing, tests và notebook rendering. Chi tiết per-model tại resource_usage.json; paging được phép.

## J. Historical integrity

6665 pre-existing files SHA-verified unchanged; no unexpected new files. Bảo toàn E00–E26, incumbent submissions, raw files, OOF, full-data bundles và confirmation checkpoints. Chỉ có E27 artifacts và finalCSV mới.

## K. Handoff upload thủ công

File hiện mới được validated local. Kaggle chưa nhận/chấm file và không có Public score mới được xác minh. Dùng đúng finalCSV/checksum trên để upload thủ công vào competition S6E11; giữ nguyên các submission cũ. Không phát sinh training, another experiment hoặc API upload. Hướng dẫn tại final_submission_handoff.md.
