"""Vietnamese E16 reports and one read-only, executed notebook. No model fitting."""
import json,sys,subprocess
from pathlib import Path
import pandas as pd
from src.common import sha256,save_json


E17='''# Experiment17 — Hierarchical / Per-Value TE (specification only)

## Evidence và mục tiêu

Nguồn B cells10/12: exact per-value m-estimate TE của24 original variables; cells38/40: digit/leading-length keys; A43: explicit reproduction. Source marker/cell/version SHA trong public_sources_manifest.json và technique_registry.csv. Không lấy public stack AUC làm matched effect của PVTE. Source B74 G-test joint selection toàn bộy không được copy vào local protocol.

E17 chưa được triển khai hoặc train trong E16. Cần freeze protocol và kiểm tra resources trước khi mở E17 riêng.

## Ba representations cố định, không key search

- C0: exact A1 control42 =24 raw+18legacy Digit-Key TE. Integer=floor(float64x+1e-9), tenths=floor(10float64x+1e-6), cents=rint(100float64x)%100. m20,5-fold CF seed731, complement-only prior. Không thay legacy columns hoặc negative/zero/overflow semantics.
- C1: C0+24 exact-value TE columns (66 logical). Native numeric exact-value identity; categorical string/category identity; boolean0/1. Không round float trước exact mapping. +0/-0 canonicalize như pandas grouping; NaN/Inf dừng. Mỗi rate=(sum_y+20*training_complement_prior)/(count+20). Unseen→training prior; không min-frequency search.
- C2: C1+18 mới (84 logical): coarse floor(x/10) của6 source floats và length-aware leading1/leading2 của6 source floats. Đây là hierarchical/multiscale KEY representations theoB38/40, mỗi column independently smoothed về complement-global prior bằngm20; không đổi24PV hoặc18legacyTE củaC1. Unseen→permitted-complement prior. Không parent-rate shrinkage cascade trong initialC2.

Leading keys dùng integer i=floor(float64x+1e-9), abs(i) string, lengthL, prefix d1/d2 và sign bit riêng trong tuple(sign,L,prefix). Zero có length1/prefix0. Với số nonnegative, tương đương B40 L1=10L+d1, L2=100L+d2; sign-aware tuple là adaptation local được ghi rõ. Mọinewkey đềuindependentm20/global-complement prior. Không giữ leading key dưới tên khác mà duplicate thông tin A1.

Negative source evidence: B56§4.6 parent-shrunk TE cho trees −.0003 trênfold0. Vì vậy không lặp lại dưới tên “hierarchy” tronginitialC2. B37 independentmultiscale keys cómatched sourcefold0 evidence:PVbaseline.94746→all digit levels.94978→leading.94988; đây không phải local gain forecast. Hierarchical shrinkage được đánh dấu previouslynegative/source-specific reserve, kháchierarchicalkeyrepresentation. C1priority cao hơnC2; nếuinnerC2 khôngpromising khôngfullCV.

floor(x/10) KHÁC floor(10x). A1 integer/tenths/cents không mới. Các E14 modulo amount integer%10/%100,balance integer%100,hours tenths%10 và6crosses C1–C6 không được đề xuất lại. Không thêm raw modulo hoặc crossed target keys trong initial E17.

## Leakage-safe nested encoding

Với outer T/V saved seeds42/2026, dùng saved I/J bên trongT để chọn rounds. TrênI, encoder tạo5-fold complement-only CF features; J chỉ map từI. Sau khi chọn rounds, tạo fresh5-fold CF features trênT và V map từT. Mọi key/count/sum/prior đều fit lại trong cùng permitted complement, không dùng labels của held rows qua smoothing prior. Không reuse encoder giữaI vàT.

Giữ matched S2 learner theo configs/experiment10_digit_te_protocol.json: depth2/leaves4,lr.05,cap6000,leaf50,lambda1,bin127,subsample1,colsample1,CPU2,patience200,deterministic columnwise. Không copy source cap20000/lr.03/leaf100/colsample.5/ES300 vào matched comparison. C0 saved artifacts chỉ được reuse nếu exact input/features/splits/round-policy hashes khớp.

## Screening và CV budget đề xuất

Screen duy nhất seed42 fold1 I/J: C1 vàC2, so C0 saved exact matched inner result; không xem V để chọn. Chỉ promote bundle có positive J AUC effect, support đủ và valid convergence; screening không phải full CV. Tối đa2 new screening fits (nếu cần fresh C0 replay, đăng ký thêm1 trước khi mở E17). Full CV mỗi promoted bundle:2 split seeds×3fold×(inner selection+outer refit)=12fits. Initial ceiling24 full fits cho2bundles; không âm thầm tăng cap. C0 full CV dùng saved A1 nếu equivalence verified.

Primary mean-fold ROC-AUC; secondary AP/pooled AUC; paired fold deltas vsA1. Practical gate đề xuất trước training: mean delta≥.0005 mỗi seed,≥2/3positive folds, worst fold≥−.001, valid methodology/convergence. Development seeds không independent confirmation. Không dùng3407 ở đây.

## Diagnostics và tests bắt buộc

Cardinality/count quantiles, support1/2–4/5–19/≥20, unseen/parent-backoff rates theoI→J,T→V; training CF vsfull-map distributions; encoder memory/time; full-data support feasibility. Thresholds này chỉ diagnostics, không adaptive feature deletion.

Tests: perturb held labels không đổi held encodings; empty/unseen prior complement-only; integer/tenths/coarse nesting cảnegative; cents không bị hiểu nhầm là child cùng hierarchy; sign/zero/leading length; row-order invariance; overflow/NaN/Inf; feature order/count42/66/84; encoder serialization parity; training/test pipeline feature parity. Model importance trên fitted outer model, không lấy importance để mở key search.

Resource guards: CPU2,sequential,start3GiB/hard2GiB available,RSS≤3GiB; checkpoint reuse valid; không tự hạ cấu hình. Chưa có training budget authorization cho E17 trong E16.
'''

E18='''# Experiment18 — GLM-initialized Shallow LightGBM (specification only)

## Source và API semantics đã giải quyết bằng static evidence

Source B74 embedded gboost.py, functions glm_fit/bfit/bmargin; feature/encoding attribution megayak v7 Apache2.0, driver goodpjw2008. A45 joint_glm_logits và xgbm_glm_boost dùng XGBoost base_margin, không nhầm với LGBM init_score. B76 source-reported matched GLM0.95047→boost0.95137 là evidence ưu tiên, không phải local result.

Source B74 bmargin choLightGBM: z+m.predict(X,raw_score=True). Official API [Booster.predict](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.Booster.html) và [PredictRaw implementation](https://raw.githubusercontent.com/lightgbm-org/LightGBM/master/src/boosting/gbdt_prediction.cpp) thể hiện inference tree sum. [ScoreUpdater](https://raw.githubusercontent.com/lightgbm-org/LightGBM/master/src/boosting/score_updater.hpp) nhận initial scores ở Dataset training state. Local installed basic.py SHA/version trong init_score_api_evidence.json; public B74 khớp cách dùng này. E16 không fit model để kiểm tra API.

Gọi z(x)=GLM decision_function(x), δ(x)=LightGBM raw tree correction. Composite f(x)=z(x)+δ(x), p(x)=sigmoid(f(x)). Booster objective binary logloss L=−Σ[ylog(sigmoid(z+δ))+(1−y)log(1−sigmoid(z+δ))]. Với z fixed, gradient g=sigmoid(z+δ)−y, Hessian h=p(1−p). Không fit regression trên residual y−p như thay thế objective này.

fit truyền init_score=z_train và eval_init_score=[z_valid]. Trong prediction, không dùng booster.predict_proba(X) như composite; gọi raw_score=True rồi cộng external z đúng MỘT lần. Không cộng z lần nữa vào XGBoost output khi đã truyền base_margin. Initial per-row offsets không thay thế việc serialize GLM/preprocessors; chỉ lưu booster sẽ mất base function.

## Controls và representations

E18 chưa code/train. Dùng representation đã được E17 chứng minh; fallback exact A1 representation nếu E17 không có candidate đạt gate. Đăng ký một representation trước E18, không tune cảfeature vàlearner.

Controls: (1) savedA1 reference; (2) GLM standalone; (3) LightGBM standalone trên matched correction representation; (4) GLM-initialized LightGBM. Optional A1+composite50/50 là candidate riêng, phải đăng ký trước scores, không automatic include.

GLM source alternatives không được nhập chung thành một cấu hình mơ hồ. Initial proposal ưu tiênB62/plain GLM: C=.3,solver=lbfgs,max_iter3000,tol1e-6; standardized numerics với log1p trên amount,balance,hours (validate nonnegative/clip policy frozen), flags, train-only categorical OHE và standardized logit(TE) clipped[1e-6,1−1e-6]. TE block theoE17validatedrepresentation, initialm20 nếumatchedE17 giữm20; B62source dùngm50 làexplicitadaptation, khôngmgrid. Khôngsplines hoặcnumerical-valueOHE tronginitialGLM. One fixed design, no C grid. Không gọi đây là same54-column LR củaE15: nó thêmlabel-dependentTElogits.

Source B61/69: plainm20 5fold.95041, jointOHK.94991, old spline+OHE+TE.94879; thêmsplines/onehotvàoplain gâynegativefold0. JointOHEA45/B53 được nghiêncứu vàgiữreserve, khôngtopinitialdesign vìlớnRAMvànegativeablation. SourceB56 earlyGLMinit.94950/fold0 cònthuaLGBplain, trongkhiB74/76 strongerGLMoffsets cógain; khôngnói “init_score alwayshelps”. Chínhvìvậy E18 cầnGLMstandalone vàmatchedLGBcontrols.

Booster giữ local matched S2 parameters ở E10 (cap6000/lr.05/depth2/leaves4/leaf50/bin127/CPU2/ES200) cho standalone vàoffset models. Source B74 defaults:cap20000/lr.02/leaves4/leaf100/bin255/sub.8/col.5/ES300; GLM dense gen C.3/Newton, optionalgen_ohk LBFGS. Đây là local compute/matched-control adaptations, không claimed exact public reproduction. Matched LGB control phải công bố boost_from_average/init0 policy trước training; không thay sau khi nhìn score.

## Full nested base-logit construction

OuterT/V saved3folds seeds42/2026. Trên innerI/J: chiaI thành3 subfolds để sinh z_I_CF; mỗi subfold phải rebuild toàn bộ label-dependent TE/count-selection/model từI-complement, với encoder CF bên trong complement. Không dùng globally precomputed TE từ toànI/T cho GLM subfold nếu nó đã nhìn nhãn sub-held rows qua những hàng train khác. Refit GLM trênI để sinh z_J; J labels không tham gia GLM/scaler/OHE/encoder. Booster inner fit(I,init_score=z_I_CF), evalJ với z_J và composite margin; chọnrounds.

Fresh outer refit: sinh z_T_CF bằng3 GLM subfolds, mỗi fit rebuild permitted-population preprocessors/encoder; fullT GLM sinh z_V. Refit boosterT fixedrounds, init_score=z_T_CF; V chỉ predict. Standalone GLM score là fullT GLM trênV. Các comparator dùng cùngV IDs/y và matched representation. InnerI/J vàouterT/V không share fitted encoders hoặc GLMs.

Public B74 dùng GLM in-sample margins trên boost-training rows, không full GLM cross-fit; joint-key G-test dùngall y trước outerCV. Local design loại bỏ cảhai boundary này; ghi đây là stricter adaptation, performance có thể khác. Không làm global G-test hoặc select joint keys bằngouterV.

## Inference, refit và serialization

Full-train finale chỉ được mở bằng milestone riêng sau selection: sinh full-training CF logits, fit final booster với registered rounds; fit final GLM trênfulltrain. Predict test bằng sigmoid(GLM_full.decision_function(design_test)+booster.predict(correct_features_test,raw_score=True)). No label access during inference.

Lưu: GLM coefficients/intercept/model, raw/TE feature schema, OHE vocab/min_frequency groups, scaler/spline states, hierarchy maps/priors, correctionbooster, CFsplit IDs/hashes, trainingpopulation hashes, clip policy, selectedrounds, composite version. Validate serialized pipeline reconstructs exact same margins/probabilities; test base-only/zero-correction andno/double-offset failures. Chưa tạo final model/submission trongE16.

## Resource và fit accounting trước khi mở E18

Sparse matrix nnz/nbytes/encoded columns phải probe trước GLM; không dùng dense Newton Hessian cho numerical OHE high-cardinality. CPU2,sequential,start3GiB/hard2GiB available,RSS≤3GiB. Nếu vượtguard dừng, không thay C/features/solver âm thầm.

Mỗi innerI/J composite có3 GLM CF fits+1 GLM_I full+1 booster. OuterT/V có3 GLM CF fits+1 GLM_T full+1 booster. Do đó tối thiểu8 GLM+2 booster fits/outerfold cho một fixed representation, chưa tính standalone matchedLGB2fits/fold; standalone GLM outer dùngfullT GLM đã có nếu exact scope/hash khớp.2seeds×3folds→48GLM+12offsetbooster+12standaloneLGB=72fits tối đa cho initialmatched design, savedA1 khôngretrain. Screening/resourcepilot phải đăng ký riêng trước launch; chi phí nested không được giấu thành6fits. Không authorize bất kỳfit nào bằng spec này.

Primary mean-fold AUC; AP/pooled/gap/base-vs-correction contributions phụ trợ; no expected Public AUC arithmetic. Candidate CV vẫn development; independent confirmation cần protocol riêng, không tự mở3407.
'''


def md_table(frame,columns=None,limit=None):
    if frame is None or frame.empty:return 'Chưa có kết quả tương ứng; không điền metrics giả.\n'
    view=frame[columns] if columns else frame
    if limit:view=view.head(limit)
    def val(x):
        if pd.isna(x):return 'NR'
        return f'{float(x):.8f}' if isinstance(x,float) else str(x).replace('|','/')
    return '| '+' | '.join(view.columns)+' |\n|'+'|'.join(['---']*len(view.columns))+'|\n'+'\n'.join('| '+' | '.join(val(x) for x in row)+' |' for row in view.itertuples(index=False,name=None))+'\n'


def render(root,out):
    import nbformat
    from jupyter_client import KernelManager
    def read(name,default=None):
        p=out/name;return json.loads(p.read_text(encoding='utf-8')) if p.exists() else default
    def frame(name):
        p=out/name
        if not p.exists():return None
        try:return pd.read_csv(p)
        except pd.errors.EmptyDataError:return None
    state=read('run_state.json',dict(status='code_ready_analysis_pending',code_complete=True,estimator_fits=0))
    sources=read('public_sources_manifest.json',{});methods=frame('technique_registry.csv');metrics=frame('recomputed_metrics.csv')
    ensembles=frame('ensemble_comparison.csv');diversity=frame('model_diversity.csv');pairs=frame('pair_disagreements.csv')
    normalization=frame('fold_normalization_diagnostic.csv');selection=read('selection_manifest.json',{})
    inventory=frame('oof_inventory.csv');audit=read('oof_audit.json',{})
    if inventory is not None and audit:
        for row in audit['models']:
            at=(inventory.model_id==row['model_id'])&(inventory.split_seed==row['split_seed'])
            inventory.loc[at,'input_train_sha256']=row.get('data_sha256','NR')
            inventory.loc[at,'validated_outer_folds']='1,2,3' if row['passed'] else 'audit_failed'
            inventory.loc[at,'provenance_evidence']='oof_audit.json: '+row['model_id']+'/'+str(row['split_seed'])
            inventory.loc[at,'test_prediction_scope']='Existing full-training final artifact if listed; not a fold-specific test vector and not sufficient to deploy R20.'
        inventory.to_csv(out/'oof_inventory.csv',index=False)
    missing=not sources or any(not r.get('path') for r in sources.values())
    warning='> Draft: public source missing; references/cell-specific recipe require verification before opening next experiment.\n\n' if missing else ''
    (out/'experiment17_specification.md').write_text(warning+E17,encoding='utf-8');(out/'experiment18_specification.md').write_text(warning+E18,encoding='utf-8')
    public='# Public methods — source audit\n\nCell indices là zero-based của snapshot .ipynb; không execute public code.\n\n'
    if methods is not None:
        for r in methods.to_dict('records'):
            public+=f"## {r['technique_id']} — {r['title']}\n\n"
            for key in ['source_notebook','code_cell_indices','source_status','provenance','formula','hyperparameters','input_representation','objective','leakage_boundaries','oof_generation','test_inference','reported_cv_auc','reported_public_auc','negative_ablations','compute','dependencies','directly_implemented','external_prediction_assets','existing_status','difference_from_E00_E15','self_reproduction']:
                public+=f"- **{key}**: {r.get(key,'NR')}\n"
            public+='\n'
    (out/'public_methods_analysis.md').write_text(public,encoding='utf-8')
    provenance='''# Public code provenance

Chỉ sources có statusavailable được parse đầy đủ source/markdown/saved text outputs trong notebook_A/B_extracted.json; exactcellcounts/SHA trongpublic_sources_manifest.json, images chỉ đánh dấu tồn tại. source_A/B.txt giữ nguyên thứ tự vàcell indices. AST extraction chỉ đọc syntax/literal constants; magic/shell không execute. Những cell-specific findings dưới đây làunverified nếu source tương ứng missing. Original snapshot files giữ SHA256.

A18–45: own training functions/cached author models. A47/49/51/53/55/61: borrowed public banks. A57/A61: own meta stack fitted on mixed own/external pools; “own stack0.95260” KHÔNG đồng nghĩa toàn bộ base models tựtrain. A0: file0.95417 pha90%borrowed public file+10%stack; không lấy score này làm self-trained accomplishment. A64–76 tiếp tục public-file ladder/replay, không phải một local learner mới.

B10/12/14/38/40/53: actual TE/GLM/tree training code. B55/68/77 default RETRAIN false: load previously authored own assets thay vì train ở phiên này. B74 embeds megayak features/encoder code (explicitApache2.0 attribution) với goodpjw driver. B79/80/87: fitted meta-models on borrowed OOF banks. B109/113: 200/201-member wide stack outputs computed offline and loaded; không giả vờ fullwide training implemented trong loader cells. B86/103/111: LM/CNN descriptions/references; upstream fullarchitectures/training code absent.

Source B10 uses outer-training prior in all inner complements. B74 te_fold fixes complement prior, but global joint G-selection uses ally beforeouterCV; GLM za is in-sample onboost-training rows. Source B14/53 global unsupervised design fits full train+test. Đây là boundaries cần sửa khi reproduction local, không tự kết luận source has hidden test labels. B80 rank-normalizes eachmeta-heldfold; pooled uplift từfoldscale không phải improvedlearner. Reused-base-OOF metaCV không fullynested chỉ vì notebook gọi “nested”.

Code licenses được mô tả trong research/source attribution; audit không copy hay execute training code. License của từng predictionasset độc lập. Không public predictions/weights nào được load vào local candidate registry; external_reference_only tách biệt hoàn toàn self_generated_oof và self_generated_test_predictions.
'''
    (out/'public_code_provenance.md').write_text(provenance,encoding='utf-8')
    best=pd.DataFrame(selection.get('best_each_seed',[]))
    text=f'''# Experiment16 — Public Solution Audit & OOF Diagnostics

## A. Experiment15 → Experiment16

E15 đã hoàn tất18mainfits, chỉ raw24. E16 đọc historical artifacts và14 own OOF sources (8models seed42,6models seed2026 nếu đầy đủ). Không retrain E15, không meta learner hoặc public models. Trạng thái: **{state['status']}**. Candidate registry freeze trước metrics:28recipes seed42,20common recipes seed2026; cap36/seed.

## B. Public Techniques

Per-value m-estimate TE, digit hierarchy/length-prefix, sparse numerical/digit OHE GLM, GLM logit offset correction, ranked/logit stacking có actual source evidence. SourceA0 phân biệt stack0.95260 với90%borrowed file0.95417. Stack0.95260 vẫn có borrowed base banks. BPart12 dùng201members, phầnwide được load từ offline artifacts. Cell/formula/params/provenance trong public_methods_analysis.md vàsource extracts. Không execute public cells.

## C. Missing Techniques

E15 LR54encoded rawinputs không phải numerical-valueOHE hoặc GLM trênlogitTE. E14 crossed/modulo khác hierarchical coarse/leading vàper-value TE. A1tenths=floor(10x) khácpublicten=floor(x/10). DR2 nêu hierarchy/stacking boundaries; DR3 publicsource chưa verified, nay trích code được. DR3 candidatecap120 vàroadmapE17XGBoost42/E18tuning bị supersede bởi yêu cầu hiện tại:cap36 vàE17PVTE/E18offsetboost. Không mở literature review mới.

## D. Existing OOF Quality

Metric chính mean-fold AUC; pooled/AP riêng. Registry paths/hashes từ historical manifests, không hardcode missing file rồi giả đọc. OOF phải khớp IDs/targets/folds/data versions vàraw foldprediction hashes; D2 average đối chiếu từngrow với2learners. Các failures bị loại khỏi ensembles, không sửa predictions. Test predictions chỉ available nếu own saved registry xác minh; OOF không đồng nghĩa testpredictions có sẵn.

'''
    text+=md_table(metrics,['model_id','split_seed','mean_auc','mean_ap','pooled_auc','maximum_saved_metric_difference'])
    text+='''\n## E. Diversity Findings

Pairwise Pearson/Spearman trong model_diversity.csv. Ranking disagreements dùng200k positive-negative pairs/fold, fixedseed, cùngpairset cho tất cảmodels, chunk50k; exact AUC vẫn ranking/sorting, không enumerate all pairs. Ties tính0.5contribution vàreport riêng. ConditionalAUC chỉgroup có≥30positive/≥1000negative, diagnostic pooled, không chọn feature bằnggroup scores.

TabM learner seeds được audit riêng. Nếu rawvectors/aggregation/hash/IDs khớp vàfold means/logit quantiles khác, pooled gap phù hợp score-scale variation; không quy toàn bộgap cho một nguyên nhân chưa được intervention chứng minh. Fold-wise rank normalization chỉdiagnostic, giữ mỗifold AUC bất biến; pooled gain không chứng minh learner tốt hơn. Xemscore_scale_diagnostics.csv vàfold_normalization_diagnostic.csv.

'''
    if diversity is not None:
        a1pairs=diversity[(diversity.model_a=='A1')|(diversity.model_b=='A1')]
        text+=md_table(a1pairs,['split_seed','model_a','model_b','pearson','spearman'])
    if pairs is not None:
        paired=pairs.copy();paired['repaired_fraction']=paired.a1_wrong_challenger_correct/paired.pairs;paired['lost_fraction']=paired.a1_correct_challenger_wrong/paired.pairs
        repair=paired.groupby(['split_seed','challenger'],as_index=False)[['repaired_fraction','lost_fraction','sampled_delta_auc']].mean()
        text+='\nFraction means across3folds: repaired=A1wrong/challengercorrect, lost=A1correct/challengerwrong; đây làranking pairs, không classification accuracy.\n\n'+md_table(repair)
        text+='\nCB vàD2 sửa được một tậpA1rankingerrors dùstandalone thấp hơn; weightedmix mới là phépkiểmtra lợiích. LR xaA1 hơn vềcorrelation nhưngdiversityalone khôngđủ. Không gán significance cho sampled estimates.\n'
    if normalization is not None:text+=md_table(normalization[normalization.model_id.str.startswith('D2')],['model_id','split_seed','pooled_auc_before','pooled_auc_after'])
    text+='''\n## F. Ensemble Findings

Weights/score spaces predefined trong analysis_plan.json vàensemble_candidate_registry.csv. Probability/logit pointwise; rank/rank-logit dùngglobal unlabeled OOF ranks (average ties, (rank−.5)/n), không per-foldCDF. Rank recipes làdiagnostic_only vì chưa có frozen train-scope deploymentCDF/fullmember testpreds. Logit clipping1e-6 explicit vàclipping-induced ties được đo. Không meta fit hoặc optimization grid ngoài28/20recipes. Best rows dưới đây là exploratory selection, KHÔNG confirmed gain.

'''
    text+=md_table(best,['split_seed','recipe_id','space','members','weights','mean_auc','mean_delta_auc','worst_fold_delta','positive_folds','status']) if len(best) else 'Analysis chưa hoàn tất; không có blend result giả.\n'
    text+='''\nCommon pool cóA1/S2/CB/D2 trên42/2026; extended42 chỉLR/XGB. Seed42-only gain không được gán two-seed confirmation. Development seeds share dữ liệu, không independent confirmation. Có thể AUC tăng trong khiAP giảm; AP không automaticveto. Không cộngCVgain vào0.94979 để forecastPublic. Chi tiết tất cảrecipes/folds trong ensemble_comparison.csv vàensemble_fold_metrics.csv.

'''
    if ensembles is not None:
        extended=ensembles[ensembles.pool=='extended42']
        if len(extended):
            text+='\nExtended42 recipes riêng:\n\n'+md_table(extended.sort_values('mean_delta_auc',ascending=False),['recipe_id','members','space','mean_auc','mean_delta_auc','mean_ap'])
            text+='\nChỉ kếtluận trên8weights/spaces đãđăngký choLR24/XGB24; khôngsuyrằng LR/XGB42+TE tươnglai cũngnegative.\n'
    text+='''\n## G. Top Three Techniques to Reproduce

1. Per-value vàmultiscale/leading-key TE: B10/37/38/40, actual grouping/smoothing; mới relativeA1 vàkhácE14; matched local learner để tách representation effect. Parent-shrunk hierarchy B56negative nên loại khỏiinitial3variants; C2 chỉindependentlysmoothedkeys.
2. GLM-initialized shallow LightGBM: B74,bfit/bmargin; B76 matched source GLM0.95047→boost0.95137, but boundary adaptations/nesting cần local confirmation. Inference phải addexternaloffset exactlyonce.
3. Plain GLM trên TE logits +raw columns: B61/62/69, not E15rawLR. Stronger vànhẹhơnsourcejointOHK/spline design trênreportedCV. JointnumericalOHEGLM vẫnđượcaudit nhưngdeprioritize vìnegativeablationvàRAM, không mặcđịnhthêmvàoE18.

LM/CNN có diversity evidence nhưng full upstreamtraining/architecture absent vàGPUrequirements NR; chỉresearchnotes, chưa ưu tiêntrain. A76tokenTE owncode cógainmember.000076 nhưngwidestackgain.0000012 (belowbar), khôngmởthêmE17variant. Wide publicbanks không đủ điều kiện final ownpredictions.

## H. Experiment17 Specification

Đề xuấtC0exactA1(42),C1+PV24(66),C2multiscale/coarse/leadingkeys(84), independentm20/complementonly/CF5seed731; khôngparent-shrinkcascade đãnegative. SavedI/Jnested rounds, matchedS2. Exactsemantics, support, screening/budget/tests tạiexperiment17_specification.md. Chỉspec, chưaimplement/train.

## I. Experiment18 Specification

FullCFGLMbase logits +matchedLGBcorrection; p=sigmoid(z+δ). [Official tree prediction implementation](https://raw.githubusercontent.com/lightgbm-org/LightGBM/master/src/boosting/gbdt_prediction.cpp) vàsourceB74 tách per-rowexternalmargin khỏi treepredict; cầnlưuGLM riêng. Không dùng boost-onlysigmoid hoặcdoubleoffset. Exactnested populations/serialization/comparatorfitaccounting tạiexperiment18_specification.md. E16 chỉmath/staticAPI tests, khôngfitLightGBM.

## J. Scientific Limitations

Repeated development reuse/finite recipe selection cóselectionbias. Neither two splitseeds nor reused-base-OOF metaCV là independent confirmation. Externalpublic CV/Public scores khácsplit/representation/hardware vàassets; khôngphải matched local effects. Source Bglobal jointselection/all-datadesign/in-sampleoffset phảiđược sửa hoặc côngbố adaptation. Top5% cutoff chưaverified;0.955 khôngđảmbảoTop5%. Không expected Publicforecast.

## K. Submission Policy

Cho phép tham khảo/reimplement public methods; finalpredictions chỉtừmodels/predictionsprojecttựsinh. external_reference_only khôngđược vào localfinalcandidate registry. Pretrainedweights cầnquyếtđịnhriêng. E16 không tạosubmission hoặc gọiKaggle; A1incumbent giữnguyên.

## L. Next Step

**proceed_experiment17**, rồiE18 dùngrepresentation đãkiểmchứng; nếuE17negative, E18fallbackexactA1. Đây là sequencingproposal, chưaauthorize/trainmilestone tiếp theo. Mục tiêuPublic≥.95500 cần+ .00521 sovớiuser-reported.94979; khôngcó guarantee từE16exploratoryCV.
'''
    (out/'analysis.md').write_text(text,encoding='utf-8')
    (out/'revised_roadmap.md').write_text('# Revised roadmap\n\nE16 source/OOF audit → E17 bounded PV/hierarchical TE → E18 full-CF GLM offset correction → separate confirmation/final inference authorization.\n\nA1 backup unchanged. Không publicpredictionbanks, không automatic3407/submission. Không gán publictarget bằng cộngCVgain.\n',encoding='utf-8')
    # Scientific figures use measured saved tables only.
    if ensembles is not None and len(ensembles):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(12,5))
        for seed in sorted(ensembles.split_seed.unique()):
            r=ensembles[ensembles.split_seed==seed];ax.plot(r.recipe_id,r.mean_delta_auc,marker='o',label=f'split{seed}')
        ax.axhline(0,color='black',lw=1);ax.tick_params(axis='x',rotation=60);ax.set_ylabel('Mean-fold ΔROC-AUC vs A1');ax.set_title('Exploratory reused-OOF recipes; no independent confirmation');ax.legend();fig.tight_layout();fig.savefig(out/'ensemble_delta_auc.png',dpi=140);plt.close(fig)
    if diversity is not None and len(diversity):
        import matplotlib.pyplot as plt
        r=diversity[diversity.split_seed==42];names=sorted(set(r.model_a)|set(r.model_b));matrix=pd.DataFrame(1.,index=names,columns=names)
        for row in r.itertuples():matrix.loc[row.model_a,row.model_b]=matrix.loc[row.model_b,row.model_a]=row.spearman
        fig,ax=plt.subplots(figsize=(7,6));im=ax.imshow(matrix,vmin=.8,vmax=1,cmap='viridis');ax.set_xticks(range(len(names)),names,rotation=45);ax.set_yticks(range(len(names)),names);ax.set_title('Spearman — self-generated OOF, split42');fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(out/'correlation_seed42.png',dpi=140);plt.close(fig)
    path=root/'notebooks/16_public_methods_audit.ipynb';nb=nbformat.read(path,as_version=4) if path.exists() else nbformat.v4.new_notebook()
    old={c.metadata.get('audit_role'):c for c in nb.cells if c.metadata.get('audit_role')};cells=[]
    def add(role,kind,source):
        cell=old.get(role) or (nbformat.v4.new_code_cell() if kind=='code' else nbformat.v4.new_markdown_cell())
        cell.source=source;cell.metadata['audit_role']=role
        if kind=='code':cell.outputs=[];cell.execution_count=None
        cells.append(cell)
    add('title','markdown',f'# Experiment16 — Public Methods Audit\n\nTrạng thái: `{state["status"]}`. Run All chỉđọc savedartifacts.0modeltraining. Không publicpredictions dùng làm ensemblemember.')
    add('setup','code',"from pathlib import Path\nimport sys,json,pandas as pd\nfrom IPython.display import display,Markdown,Image\nROOT=Path.cwd() if (Path.cwd()/'results').exists() else Path.cwd().parent\nOUT=ROOT/'results/evaluations/experiment16_public_methods_audit'\nassert Path(sys.executable).resolve()==Path(r'D:\\UIT\\.venvs\\ml-gpu\\Scripts\\python.exe').resolve()\ndef show(name):\n    p=OUT/name\n    if not p.exists():\n        print('Artifact chưa có / analysis pending:',name);return\n    if p.suffix=='.json':display(json.loads(p.read_text(encoding='utf-8')))\n    elif p.suffix=='.md':display(Markdown(p.read_text(encoding='utf-8')))\n    else:\n        try:\n            d=pd.read_csv(p);display(d.astype(object).where(pd.notna(d),'NR'))\n        except pd.errors.EmptyDataError:print('Chưa có completed results:',name)\nprint('Saved artifacts only;0 estimator fits')")
    sections=[('Mục tiêu và bối cảnh','run_state.json'),('Tóm tắt Experiment15','e15'),('Public notebook sources','public_sources_manifest.json'),
        ('Provenance của public code','public_code_provenance.md'),('Trích xuất public techniques','technique_registry.csv'),('Đối chiếu E00–E15 và research','research_coverage_matrix.csv'),
        ('Per-value/hierarchical TE','experiment17_specification.md'),('GLM-initialized boosting và API','init_score_api_evidence.json'),('Ensemble/stacking public','public_methods_analysis.md'),
        ('Target-first LM/Digit CNN feasibility','missing_references.md'),('Own OOF registry','oof_inventory.csv'),('OOF integrity checks','oof_audit.json'),('Prediction diversity','model_diversity.csv'),
        ('Score-scale diagnostics','score_scale_diagnostics.csv'),('Pairwise ranking disagreements','pair_disagreements.csv'),('Ensemble recipes đãfreeze','ensemble_candidate_registry.csv'),
        ('Ensemble AUC comparison','ensemble_comparison.csv'),('Scientific vs exploratory interpretation','selection_manifest.json'),('Đặc tả E17','experiment17_specification.md'),
        ('Đặc tả E18','experiment18_specification.md'),('Kết luận và roadmap','analysis.md')]
    for i,(title,file) in enumerate(sections,1):
        add(f'h{i}','markdown',f'## {i}. {title}')
        code="display(pd.read_csv(ROOT/'results/evaluations/experiment15_classical_ml/benchmark_summary.csv'))" if file=='e15' else f'show({file!r})'
        add(f'c{i}','code',code)
    add('figures','code',"for name in ['ensemble_delta_auc.png','correlation_seed42.png']:\n    p=OUT/name\n    if p.exists():display(Image(filename=str(p)))\n    else:print('Chưa có actual chart:',name)")
    nb.cells=cells;nb.metadata.kernelspec=dict(name='python3',display_name='Python (ml-gpu)',language='python');nbformat.validate(nb)
    km=KernelManager(kernel_name='python3');km.kernel_spec.argv=[sys.executable,'-B','-X','utf8','-m','ipykernel_launcher','-f','{connection_file}'];client=None;errors=[];count=0
    with (out/'notebook_kernel.log').open('w',encoding='utf-8') as log:
        try:
            km.start_kernel(cwd=str(root),stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW);client=km.blocking_client();client.start_channels();client.wait_for_ready(timeout=60)
            for cell in nb.cells:
                if cell.cell_type!='code':continue
                def capture(m):
                    if m['header']['msg_type'] in ['stream','display_data','execute_result','error']:cell.outputs.append(nbformat.v4.output_from_msg(m))
                reply=client.execute_interactive(cell.source,timeout=120,output_hook=capture);cell.execution_count=reply['content']['execution_count'];count+=1
                if reply['content']['status']!='ok':errors.append(reply['content']);break
        except Exception as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
        finally:
            if km.has_kernel:km.shutdown_kernel(now=True)
            if client is not None:client.stop_channels()
    nbformat.validate(nb);nbformat.write(nb,path)
    save_json(out/'notebook_execution.json',dict(passed=not errors,code_cells_executed=count,errors=errors,python=sys.executable,estimator_fits=0));assert not errors,errors
    command="& 'D:\\UIT\\.venvs\\ml-gpu\\Scripts\\python.exe' -B -X utf8 'D:\\UIT\\CS116\\Credit_Card_Fraud\\scripts\\run_public_methods_audit.py'"
    (out/'resume_instructions.md').write_text('# Experiment16 — hướng dẫn\n\nChạy/resume analysis (không train):\n\n```powershell\n'+command+' --run\n```\n\nChỉ refresh reports/notebook từsaved artifacts:\n\n```powershell\n'+command+' --report\n```\n\n--run tựpreflight nếu chưa cóplan, skipseedanalysis đãverifycomplete và tựreport/execute notebook hiện có. CPU2,sequential,start3GiB/hard2GiB available,RSS3GiB,budget1800s. ThiếuRAM vẫnhoànthiệncode/sourceaudit, giữcode_ready_analysis_pending. Khôngnới guards hoặcđóngapps.\n\nNếu publicsource thiếu: đặt hai.ipynb đúngfilename trong references/public_s6e11/ (xempublic_sources_manifest.json), khôngsửacode, khôngexecute publicnotebooks; chạy--preflight trước khi analysisplan đượcfreeze. Sourceupdate saufreeze cầnrevision/audit lại, khôngghiđè scientificinputs. Khôngpublicpredictionbanks,khôngE17/E18training,3407hoặcsubmission.\n',encoding='utf-8')
    before=read('input_manifest.json',{});changed=[p for p,h in before.items() if not(root/p).exists() or sha256(root/p)!=h]
    save_json(out/'artifact_integrity.json',dict(passed=not changed,historical_files_checked=len(before),changed=changed));assert not changed,changed
    files=[p for p in out.rglob('*') if p.is_file() and p not in [out/'artifact_manifest.json',out/'files_created.md',out/'runner.lock']]
    files +=[path,root/'scripts/run_public_methods_audit.py',root/'src/public_methods_math.py',root/'src/public_methods_sources.py',root/'src/public_methods_reporting.py',root/'tests/test_public_methods_audit.py']
    files += list((root/'references/public_s6e11').glob('*.ipynb'))
    (out/'files_created.md').write_text('# Files Experiment16\n\n'+'\n'.join('- `'+str(p.relative_to(root))+'`' for p in files)+'\n',encoding='utf-8');files.append(out/'files_created.md')
    manifest={str(p.relative_to(root)):sha256(p) for p in files};save_json(out/'artifact_manifest.json',manifest)
    assert all(sha256(root/p)==h for p,h in manifest.items())
    print('Executed notebook16',count,'code cells;',state['status'],';0 estimator fits',flush=True)
