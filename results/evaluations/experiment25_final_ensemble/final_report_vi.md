# Experiment25 — Final Ensemble Selection: báo cáo A–N

**A. Executive decision.** Finalist duy nhất: **R21-01**, status `incumbent_retained`. No challenger meets every frozen strict gain/reliability/full-data gate; retain incumbent. Strict-qualified challengers: `[]`. Exploratory alternatives không được tự động thay incumbent. Không có model fit, weights search, submission hoặc E26 execution. Đây là quyết định tổng hợp trên development OOF, không phải kết quả confirmation mới.

**B. Input inventory/integrity.** Revalidate đủ **16 banks**, A1/B3/CAT/TAB/X1/G5/GB/CNN ×seeds42/2026, mỗi bank699.960 uniqueIDs, đủ3outer folds, exact target/fold parity, finite probabilities và SHA/source lineage. Nguồn exact paths trong `model_registry_verified.csv`. Dữ liệu có **699.960 distinct examples**, không phải1.399.920 observations độc lập; không cross-seed blending. E23 GPT và E24 source model không có complete eligible OOF nên không vào allowlist. No source labels/public predictions/pretrained weights.

**C. R21 reproduction.** R21-01=75%GB+25%B3 clipped-logits EPS1e−6, float64; sigmoid chỉ đổi representation. Mean-fold AUC khớp required references trong1e−10. Có **402 historical/source/fold parity checks**, maximum recorded error **2.3734569865e-11**. Không bỏ qua mismatch; runner dừng trước selection nếu có sai lệch vượt tolerance.

| seed | mean_fold_AUC | mean_fold_AP | pooled_OOF_AUC | pooled_OOF_AP |
|---|---|---|---|---|
| 42 | 0.9501737156 | 0.5294710033 | 0.9501359705 | 0.5293390604 |
| 2026 | 0.9501590415 | 0.5295413695 | 0.9501637242 | 0.5294546025 |

Public0.95098 là **user-reported**, không independently verified và không dùng trong selection/tie-break. Các giá trị CV trên là newly recomputed trên predictions lịch sử, không phải new held-out data.

**D. Standalone models.** Primary=arithmetic mean3outerfoldROC-AUC riêng từng seed; secondary=mean-foldAP. Pooled AUC/AP chỉ diagnostic. Fold SD là descriptive sampleSD(ddof1), không independent-fold CI. Strongest standalone theo measured AUC:

| seed | model | mean_fold_AUC | mean_fold_AP |
|---|---|---|---|
| 2026 | GB | 0.9499824601 | 0.5288643213 |
| 42 | GB | 0.9499687952 | 0.5288529058 |

Toàn bộ16rows tại `standalone_model_results.csv`;114fold-level model/recipe rows tại `fold_metrics.csv`. Không auto-flip scores, không chọn model bằng pooled metric.

**E. Diversity.** **648 correlations** cho9models gồmR21, từng seed/fold và all/positive/negative targets: Spearman, Kendalltau-b có ties và Pearson secondary. Computation tuần tự, không giant pairwise matrix. Correlation thấp không tự đủ cho ensemble gain; class-conditional results giúp phân biệt thay đổi phân bố score với ranking complementarity. `rank_correlations.csv` giữ đầy đủ scopes; heatmap là mean-fold descriptive summary.

**F. Complementary ranking.** Mỗi fold dùng200.000 IID positive-negative pairs với replacement, cùng pairIDs cho mọi model, deterministic seed250913+10×seed+fold; IDs và SHA đã lưu. Đếm cả bothcorrect, correction, harmfulreversal, bothwrong và ties. Report unconditional correction/reversal, conditional error repair, netstrict và tie-aware sampled-credit difference.

| seed | model | mean_correction_rate | mean_reversal_rate | mean_sampled_AUC_credit_difference | MC_SE_mean_three_folds |
|---|---|---|---|---|---|
| 42 | A1 | 0.005366666667 | 0.006715 | -0.001348333333 | 0.0001418908757 |
| 42 | B3 | 0.00419 | 0.005006666667 | -0.0008166666667 | 0.0001238007875 |
| 42 | CAT | 0.005901666667 | 0.007635 | -0.001733333333 | 0.0001501864727 |
| 42 | TAB | 0.006681666667 | 0.008956666667 | -0.002275 | 0.0001614167157 |
| 42 | X1 | 0.006115 | 0.008226666667 | -0.002111666667 | 0.0001545810647 |
| 42 | G5 | 0.002403333333 | 0.002678333333 | -0.000275 | 9.202909549e-05 |
| 42 | GB | 0.001436666667 | 0.001506666667 | -7e-05 | 7.003976966e-05 |
| 42 | CNN | 0.008318333333 | 0.01197833333 | -0.00366 | 0.0001838550032 |
| 2026 | A1 | 0.0051 | 0.00668 | -0.00158 | 0.0001401021064 |
| 2026 | B3 | 0.004085 | 0.004945 | -0.00086 | 0.0001226720117 |
| 2026 | CAT | 0.005415 | 0.007231666667 | -0.001816666667 | 0.0001451623386 |
| 2026 | TAB | 0.006088333333 | 0.00834 | -0.002251666667 | 0.0001550412103 |
| 2026 | X1 | 0.005893333333 | 0.008221666667 | -0.002328333333 | 0.0001533486297 |
| 2026 | G5 | 0.001755 | 0.001981666667 | -0.0002266666667 | 7.891589616e-05 |
| 2026 | GB | 0.001341666667 | 0.001526666667 | -0.000185 | 6.914116056e-05 |
| 2026 | CNN | 0.007563333333 | 0.01108166667 | -0.003518333333 | 0.0001762208807 |

MC SE/normal intervals chỉ đo **pair-sampling error conditional trên saved banks**, không generalization CI. Sampled credit không được gọi là exact ROC-AUC; weights không thay đổi theo các diagnostics này. Dùng exact full-row metrics để quyết định model ranking/performance.

**G. Frozen ensembles.** Replay chính xác R21-01…08 từE21, R22-A/B nested clipped-logitCNN10%/25% từ implementationE22. R22-C là75/25 fold-local midrank diagnostic, **không promotion/bootstrap challenger**. Pointwise original E21 arrays và pure frozen E22 function được đối chiếu; không đổi probability/logit/rank semantics, không flatten nested clipping tùy tiện.

| model | seed | mean_fold_AUC | mean_fold_AP | delta_mean_AUC | positive_folds | worst_fold_delta |
|---|---|---|---|---|---|---|
| R21-01 | 42 | 0.9501737156 | 0.5294710033 | 0 | 0 | 0 |
| R21-02 | 42 | 0.9501503574 | 0.5290812666 | -2.335823872e-05 | 1 | -6.075868852e-05 |
| R21-03 | 42 | 0.9500480241 | 0.5294489851 | -0.0001256915112 | 1 | -0.0003341765515 |
| R21-04 | 42 | 0.9501425046 | 0.5298191543 | -3.12110233e-05 | 2 | -0.0001998677824 |
| R21-05 | 42 | 0.9501855849 | 0.5296891269 | 1.186927154e-05 | 2 | -6.034217216e-05 |
| R21-06 | 42 | 0.9501121108 | 0.5297911874 | -6.160479736e-05 | 1 | -0.0002413664511 |
| R21-07 | 42 | 0.950127793 | 0.5298526222 | -4.592261787e-05 | 1 | -0.0001717026574 |
| R21-08 | 42 | 0.9501535147 | 0.5299626779 | -2.020087343e-05 | 2 | -0.0001660181688 |
| R22-A | 42 | 0.9502374563 | 0.5297732129 | 6.374070325e-05 | 2 | -0.0001028139642 |
| R22-B | 42 | 0.9501641812 | 0.5293684382 | -9.534350495e-06 | 2 | -0.0004680841668 |
| R22-C | 42 | 0.9501559043 | 0.5289459949 | -1.781133568e-05 | 2 | -0.0004357172634 |
| R21-01 | 2026 | 0.9501590415 | 0.5295413695 | 0 | 0 | 0 |
| R21-02 | 2026 | 0.9501013811 | 0.5291573592 | -5.766040045e-05 | 1 | -0.0001915136858 |
| R21-03 | 2026 | 0.9500775452 | 0.5295509498 | -8.149631366e-05 | 1 | -0.0001729567954 |
| R21-04 | 2026 | 0.9501524558 | 0.5298804624 | -6.585692389e-06 | 1 | -5.061509023e-05 |
| R21-05 | 2026 | 0.9501721421 | 0.5297371726 | 1.310061788e-05 | 2 | -9.935782589e-05 |
| R21-06 | 2026 | 0.9501392848 | 0.5294252861 | -1.975667506e-05 | 1 | -5.937219546e-05 |
| R21-07 | 2026 | 0.9501452399 | 0.5296912188 | -1.380155134e-05 | 1 | -6.467294471e-05 |
| R21-08 | 2026 | 0.9501616238 | 0.5298786432 | 2.582359228e-06 | 2 | -3.377061011e-05 |
| R22-A | 2026 | 0.9502305104 | 0.5298818224 | 7.146891945e-05 | 2 | -1.090193544e-05 |
| R22-B | 2026 | 0.9501744603 | 0.5294615471 | 1.541880921e-05 | 2 | -0.0001847043103 |
| R22-C | 2026 | 0.9501660314 | 0.5291165043 | 6.989891937e-06 | 2 | -0.0001882219657 |

**H. Fold generalization.** Sáu paired fold deltas, positive counts/worstfold và descriptive variability được lưu `ensemble_fold_deltas.csv`, `fold_heterogeneity.csv`. Kiểm leave-largest-gain-out theo rule để tránh gọi một-fold-driven result là exploratory. Không dùng sixfolds như sáu independent datasets.

| recipe | delta_seed42 | delta_seed2026 | positive_folds_total | worst_fold_delta | sum_gains_excluding_best_fold | status | convergence_reliable | full_data_ready |
|---|---|---|---|---|---|---|---|---|
| R21-02 | -2.335823872e-05 | -5.766040045e-05 | 2 | -0.0001915136858 | -0.0002688962311 | not_promoted | True | True |
| R21-03 | -0.0001256915112 | -8.149631366e-05 | 2 | -0.0003341765515 | -0.0006595581442 | not_promoted | True | False |
| R21-04 | -3.12110233e-05 | -6.585692389e-06 | 3 | -0.0001998677824 | -0.0002080976875 | not_promoted | True | False |
| R21-05 | 1.186927154e-05 | 1.310061788e-05 | 4 | -9.935782589e-05 | -2.942491887e-05 | not_promoted | True | False |
| R21-06 | -6.160479736e-05 | -1.975667506e-05 | 2 | -0.0002413664511 | -0.0003227412048 | not_promoted | True | False |
| R21-07 | -4.592261787e-05 | -1.380155134e-05 | 2 | -0.0001717026574 | -0.0002247602937 | not_promoted | True | False |
| R21-08 | -2.020087343e-05 | 2.582359228e-06 | 4 | -0.0001660181688 | -0.0001148266491 | not_promoted | True | False |
| R22-A | 6.374070325e-05 | 7.146891945e-05 | 4 | -0.0001028139642 | 0.0002444919084 | exploratory_small_gain_not_promoted | False | False |
| R22-B | -9.534350495e-06 | 1.541880921e-05 | 4 | -0.0004680841668 | -0.0002386129016 | not_promoted | False | False |
| R22-C | -1.781133568e-05 | 6.989891937e-06 | 4 | -0.0004357172634 | -0.0002575196228 | diagnostic_not_promotable | False | False |

**I. Paired bootstrap.** Đã thực thi **1.000 replicates/seed cho cả9 frozen challengers**,18 seed-specific intervals; mỗi replicate giữ exact class sizes trong mỗiouterfold, cùng sampled row multiplicities cho incumbent và tất cảchallengers. Tie-aware weighted AUC bằng rank-code bincount là exact so với expanded sampled rows; không downsample evaluation labels. Statistic=mean3pairedfoldΔAUC. Root250731/SeedSequence([root,developmentseed]), checkpoint50replicates có RNG/state/identity/SHA và resume.

| candidate | seed | point_estimate | CI_95_lower | CI_95_upper | interval_crosses_zero | positive_replicate_fraction |
|---|---|---|---|---|---|---|
| R21-02 | 42 | -2.335823872e-05 | -0.0001065414548 | 5.552590019e-05 | True | 0.301 |
| R21-03 | 42 | -0.0001256915112 | -0.000292955759 | 4.150486269e-05 | True | 0.068 |
| R21-04 | 42 | -3.12110233e-05 | -0.0001580151245 | 9.461922358e-05 | True | 0.302 |
| R21-05 | 42 | 1.186927154e-05 | -9.794555698e-05 | 0.000119253813 | True | 0.577 |
| R21-06 | 42 | -6.160479736e-05 | -0.0001508909277 | 2.643009941e-05 | True | 0.087 |
| R21-07 | 42 | -4.592261787e-05 | -0.0001409625794 | 5.554205761e-05 | True | 0.168 |
| R21-08 | 42 | -2.020087343e-05 | -0.0001280246423 | 9.272649009e-05 | True | 0.362 |
| R22-A | 42 | 6.374070325e-05 | 8.394107351e-06 | 0.0001186529094 | False | 0.989 |
| R22-B | 42 | -9.534350495e-06 | -0.0001469517006 | 0.0001293061136 | True | 0.439 |
| R21-02 | 2026 | -5.766040045e-05 | -0.0001456816069 | 3.08403434e-05 | True | 0.083 |
| R21-03 | 2026 | -8.149631366e-05 | -0.000229609446 | 6.582572942e-05 | True | 0.135 |
| R21-04 | 2026 | -6.585692389e-06 | -0.0001241786485 | 0.0001018549265 | True | 0.425 |
| R21-05 | 2026 | 1.310061788e-05 | -8.581741474e-05 | 0.0001105732506 | True | 0.553 |
| R21-06 | 2026 | -1.975667506e-05 | -0.0001091816365 | 6.539826599e-05 | True | 0.325 |
| R21-07 | 2026 | -1.380155134e-05 | -0.0001155717787 | 8.245616611e-05 | True | 0.382 |
| R21-08 | 2026 | 2.582359228e-06 | -0.0001066747573 | 0.0001087957313 | True | 0.486 |
| R22-A | 2026 | 7.146891945e-05 | 1.638355208e-05 | 0.0001269964917 | False | 0.995 |
| R22-B | 2026 | 1.541880921e-05 | -0.0001202620377 | 0.0001541444397 | True | 0.579 |

**J. Selection bias.** Percentile CIs conditional trên fitted/selectedhistorical predictions, **không selection-bias-corrected hoặc simultaneous multiple-candidate intervals**. Không chọn recipe bằng CI đẹp nhất. Cùng examples/fold training overlaps và adaptive historyE00–E24 hạn chế phát biểu generalization; repeated seeds không độc lập. MCpair intervals khác row-bootstrap CIs. `selection_bias_limitations.md` giải thích đầy đủ; E25 không tạo unbiased validation mới.

**K. Promotion gates.** Strict: gain≥0.0005 mỗi seed;≥2/3positive folds/seed;worst≥−0.001;provenance/correctness/full-data reproducibility/convergence đều pass. Exploratory:bothmeans>0,≥4/6positive folds,sumgain−bestfold>0,worst≥−0.001; không được promote khi chưa strict. R22-C excluded;3/6CNN inner cap hits vẫn **convergence_inconclusive**. TABD2 có12selected inner fits đều ghi nhận hội tụ; không nhầm vớiD0/D1. Tie-break đã khóa theo minseedgain/positivefolds/worstfold/physicalpredictorcount/existingbundle/incumbent, không Public.

**L. Full-data feasibility.** Existing full-data GB/B3 bundles được kiểm hash/data/schema/encoder/GLM+tree pairing, environment/recipe và saved original full-vector parity. Newly checked existing R21 saved probabilities khớp blend của saved GB/B3 với maxerror **0**; **không freshmodelinference**. Full budgets GB279/B31110 trees là original calibrated values. HistoricalM21.5 probes/parities được ghi là historical, không nhận là mới train/predict trongE25. CAT/TAB/X1/CNN chưa có verified full-data bundles; `full_data_readiness.json` có kế hoạch train-only encoders, inner-derived budget policy, preserved averaging, resource/parity/inference cho từngfamily. Không thay dev-fold model bằng full-data model ngầm. Giữ incumbent không đòi refit mới.

**M. Reproducibility/resources.** Protocol khóa trước candidate metrics/bootstrap, SHA256 **`8a92a77530f5dad014ed27bb9bc5ed03b1498d43c92e492db2233795f93da629`**;exact inputs/16bankhashes/splits/sourcecode/packages/candidates/gates được pin. **43 executed tests**,failures=0,errors=0,skips=0;actualR21parity cũng nằm trong executed test suite. Tests gồm alignment, scoreorientation, originalrecipeparity, exact weighted bootstrap/stratification/deterministicRNGresume, promotion/ties, no-training APIguard, sourceASTaudit và report-only. Completed stages skip only when output hashes match; bootstrap resume giữ committed replicates/RNG.

Measured analysis stages **573.756s**,CPU **566.234s**,peak sampledRSS **0.349GiB**,minimum AvailableRAM observed **3.972GiB**. Scope excludes preflight/tests/research/finalreport/hash overhead. CPU≤2,sequential,noGPUtraining,no AvailableRAM/RSS/runtime veto,pagingallowed. Owned disk trướcreport **256.502MiB**,free **232.616GiB**. Historical preservation: **{"passed": true, "historical_files_checked": 5952, "changed": [], "confirmation_seed_accessed": false}**;final completion requires checksum pass. Notebook22codecells report-only;no wholearrays/hugeframes printed. Seed3407 không truy cập; không E26/model fitting/submission/GitHubpush.

**N. Finalist/E26 handoff.** Lock **R21-01** trong `locked_finalist_recipe.json`, exactweights/epsilon/componentbundles/protocol/dataSHA. `experiment26_handoff.md` nêu exactsourceconfigs/feature schemas/freshfold-local nested validation, confirmationmetric/stop/recovery và future refit/inference plan. Chỉ E26 được yêu cầu sau này mới mở reservedseed3407; không tạo splits hoặc confirmationAUC trongE25. Confirmationpartition vẫn dùng cùng examples nên không được gọi independentdataset. Không retune theo confirmation/Public, không tự chạyE26 hoặc tạo test submission. Các smallgain alternatives chỉ lưu exploratory; confirmed E25finalist không đồng nghĩa đã passed freshconfirmation.
