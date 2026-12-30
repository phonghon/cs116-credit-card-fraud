# Experiment26 — Locked Finalist Confirmation

## A. Quyết định điều hành

Đã hoàn thành fresh nested confirmation R21-01; giữ finalist đã khóa. Mean-fold AUC=0.950275231159, AP=0.529890246334. Technical completion không phụ thuộc việc vượt0.950 hay development scores.

## B. Finalist bất biến

GB0.75+B30.25 trong clipped probability-logit space EPS1e-6; score raw weighted logit, probability=expit(score). Không tuning weights, thresholds, calibration hoặc chọn model khác.

## C. Provenance

Train699960rows/24predictors, SHA `87eaa10b8d17a7e4f657b8da1c66242431338bdd8b6ad45861521ac0c0e9fbd5`. E25 SHA `8a92a77530f5dad014ed27bb9bc5ed03b1498d43c92e492db2233795f93da629`; E26 SHA `2396cd57711dbe5b7e281c583c937032b32ef1405f8e2829ad7768a51d8dfddd`. Source/data/split/package identities verified, original full-data bundles chỉ reference.

## D. Split3407

Original make_splits: StratifiedKFold3 shuffle seed3407; J20% từ T, inner random_state3407+fold one-based. T466640/V233320/I373312/J93328. Saved exact indices/orderedIDs/SHA; I∩J=T∩V=∅, I∪J=T, mỗi row thuộc đúng một V; không thử split khác.

## E. GB method

Reuse E20: G5 separate60keys m50 CF5 seed731, log1p(amount,balance,hours), sparse train-only scaling/OHE+joint one-hot(minfrequency5), C0.01/lbfgs/max3000/tol1e-6. Correction tree input42A1features m20. In-sample GLM margins trên I/T có cross-fitted training TE; J/V transforms từ permitted training only.

## F. B3 method

Reuse E18 B2: exact42A1features, raw numeric StandardScaler, flags0/1, categorical OHE ignoreunknown, scaled clipped logit18TE; C0.3/lbfgs/max1000/tol1e-6. B3 correction LightGBM external init_score, không bỏ GLM base.

## G. Inner selection

| fold | model | stage | GLM_iterations | rounds | converged | fit_seconds |
|---|---|---|---|---|---|---|
| 1 | B3 | fold1_inner_glm_B3 | 115.0000000000 | nan | True | 3.9885566000 |
| 1 | GB | fold1_inner_glm_GB | 149.0000000000 | nan | True | 16.5360007000 |
| 1 | B3 | fold1_inner_tree_B3 | nan | 236.0000000000 | True | 7.2782990000 |
| 1 | GB | fold1_inner_tree_GB | nan | 26.0000000000 | True | 3.9827279000 |
| 2 | B3 | fold2_inner_glm_B3 | 111.0000000000 | nan | True | 4.6507339000 |
| 2 | GB | fold2_inner_glm_GB | 122.0000000000 | nan | True | 12.6673727000 |
| 2 | B3 | fold2_inner_tree_B3 | nan | 681.0000000000 | True | 15.4921990000 |
| 2 | GB | fold2_inner_tree_GB | nan | 1.0000000000 | True | 3.6374641000 |
| 3 | B3 | fold3_inner_glm_B3 | 115.0000000000 | nan | True | 4.4237386000 |
| 3 | GB | fold3_inner_glm_GB | 130.0000000000 | nan | True | 13.7487276000 |
| 3 | B3 | fold3_inner_tree_B3 | nan | 624.0000000000 | True | 12.9716868000 |
| 3 | GB | fold3_inner_tree_GB | nan | 410.0000000000 | True | 9.6919544000 |

## H. Outer refit

| fold | model | stage | training_rows | GLM_iterations | rounds | converged | fit_seconds |
|---|---|---|---|---|---|---|---|
| 1 | B3 | fold1_outer_glm_B3 | 466640 | 117.0000000000 | nan | True | 4.9610212000 |
| 1 | GB | fold1_outer_glm_GB | 466640 | 146.0000000000 | nan | True | 16.5292371000 |
| 1 | B3 | fold1_outer_tree_B3 | 466640 | nan | 236.0000000000 | True | 3.5083782000 |
| 1 | GB | fold1_outer_tree_GB | 466640 | nan | 26.0000000000 | True | 1.0514891000 |
| 2 | B3 | fold2_outer_glm_B3 | 466640 | 114.0000000000 | nan | True | 6.4218017000 |
| 2 | GB | fold2_outer_glm_GB | 466640 | 146.0000000000 | nan | True | 19.3604290000 |
| 2 | B3 | fold2_outer_tree_B3 | 466640 | nan | 681.0000000000 | True | 9.6332667000 |
| 2 | GB | fold2_outer_tree_GB | 466640 | nan | 1.0000000000 | True | 0.6706931000 |
| 3 | B3 | fold3_outer_glm_B3 | 466640 | 112.0000000000 | nan | True | 5.3348631000 |
| 3 | GB | fold3_outer_glm_GB | 466640 | 165.0000000000 | nan | True | 22.4395268000 |
| 3 | B3 | fold3_outer_tree_B3 | 466640 | nan | 624.0000000000 | True | 8.5960870000 |
| 3 | GB | fold3_outer_tree_GB | 466640 | nan | 410.0000000000 | True | 6.0273959000 |

Fresh components fit T, đúng model-specific best iteration từ J; không eval_set V, không cố định279/1110 cho outer folds.

## I. Init-score và inference parity

Original saved historical GB/B3 probes và synthetic native objective/init-score tests pass. Fresh pipeline GLM+rawtree margin added exactly once, eval_init_score trên J; full heldout savedtree correction reload equality, probe1000rows fresh encoder/GLM/tree reconstruction và chunk137 parity≤1e-12. Shapes/dtypefloat64/finite/bounds đã kiểm; chi tiết init_score_parity.json.

## J. Fold metrics

| fold | model | roc_auc | average_precision |
|---|---|---|---|
| 1 | GB | 0.9517228254 | 0.5318554749 |
| 1 | B3 | 0.9510149024 | 0.5273780181 |
| 1 | R21 | 0.9519241532 | 0.5326656222 |
| 2 | GB | 0.9510603235 | 0.5349296579 |
| 2 | B3 | 0.9503984156 | 0.5315050317 |
| 2 | R21 | 0.9512849598 | 0.5357117843 |
| 3 | GB | 0.9475391787 | 0.5210048558 |
| 3 | B3 | 0.9465544186 | 0.5161844424 |
| 3 | R21 | 0.9476165805 | 0.5212933325 |

| model | mean_fold_AUC | mean_fold_AP | worst_fold_AUC | fold_AUC_sample_SD | pooled_OOF_AUC | pooled_OOF_AP |
|---|---|---|---|---|---|---|
| GB | 0.9501074425 | 0.5292633295 | 0.9475391787 | 0.0022487133 | 0.9500672856 | 0.5293089816 |
| B3 | 0.9493225789 | 0.5250224974 | 0.9465544186 | 0.0024170328 | 0.9492831338 | 0.5250385945 |
| R21 | 0.9502752312 | 0.5298902463 | 0.9476165805 | 0.0023245343 | 0.9502350554 | 0.5299232419 |

## K. OOF integrity

GB/B3/R21 banks đều699960uniqueIDs theo original roworder, seed3407, fold/target/prediction/protocolSHA; exactlyoneheldout prediction/row. R21 lưu rawscore và probability; full-data bundles/old seed42/2026foldmodels không được dùng cho OOF.

## L. Development vs confirmation

| seed | mean_fold_AUC | mean_fold_AP | worst_fold_AUC | fold_AUC_sample_SD | pooled_OOF_AUC | pooled_OOF_AP |
|---|---|---|---|---|---|---|
| 42 | 0.9501737156 | 0.5294710033 | 0.9475535032 | 0.0027259516 | 0.9501359705 | 0.5293390604 |
| 2026 | 0.9501590415 | 0.5295413695 | 0.9499069063 | 0.0002250979 | 0.9501637242 | 0.5294546025 |
| 3407 | 0.9502752312 | 0.5298902463 | 0.9476165805 | 0.0023245343 | 0.9502350554 | 0.5299232419 |

ΔAUC3407 − mean(development42,2026) = +0.000108852625, chỉ descriptive. Pooled OOF là diagnostic; arithmetic mean3fold AUC primary. Cùng examples và overlapping training scopes nên không coi independent datasets.

## M. Convergence và reliability

12GLM và12LightGBM fits hoàn thành. Tất cảGLM converged với frozen maxiter, cả6innerboosters early-stop trướccap6000. Đã ghi n_iter/warnings/train–validation distributions/gaps, exactbestiterations/outertreecounts. Không nângbudget/đổi solver sau score. FoldSD(ddof1) descriptive, không generalization CI hay bias correction. Public0.95098 user-reported, không independentlyverified.

## N. Resources và resume

<!-- E26 reporting recovery audit -->

Phần training/OOF hoàn tất với 24 main fits và 116/116 tests trước lỗi báo cáo. Attempt1 dừng do thiếu nbclient; giữ nguyên logs, failure record và toàn bộ checkpoint. Sửa duy nhất notebook executor sang jupyter_client/ipykernel đã cài, theo cơ chế E24/E25; không cài package. Scientific protocol SHA256, split/model/TE/GLM/boosting/inference/metrics functions và kết quả đã quan sát không đổi; AST đối chiếu bản nguồn lưu trữ và operational amendment được kiểm khi resume. Chạy lại cùng --run tái sử dụng toàn bộ completed fits, không training lại. Xem reporting_recovery_amendment.json, các diff, execution_attempt1 logs và recovery_validation.json.


SequentialCPU≤2, không GPUtraining, không RAM/RSS/time veto. Stage wall 525.996s; CPU 637.797s; peak sampledRSS 1.734GiB; minimumAvailable 2.401GiB, sampling0.5s. Scope includes36train/encodingstages, excludes notebook/test/hash overhead. Stage commits atomic; complete outputs checked before reuse; incomplete stages cannot be accepted. See resume_validation.json for actual replay; slow GLM is not restart trigger.

## O. Historical integrity

6178 pre-existing files hash-verified unchanged, bao gồm E25 và earlier history. 116 tests actually executed, failures=0, errors=0, skips=0. Complete stage manifests/data/source/split hashes rechecked; no submission modifications.

## P. Kết luận confirmation

Giữ R21-01 final. Fresh confirmation là quan sát mới của partition đã khóa trên cùng dataset, không independent finaltest. Score cao/thấp không mở lại selection; technical acceptance dựa correctness/convergence/coverage/protocol/integrity/report. Không điều chỉnh recipe theo confirmation hay Public.

## Q. E27 handoff

Đã tạo experiment27_handoff.md: verified existing full-dataGB279/B31110, reuse-vs-refit, source/schema/encoder/predictionlineage, requiredinference/submissionchecks. E27 chưa chạy; chưa tạo/nộp submission.
