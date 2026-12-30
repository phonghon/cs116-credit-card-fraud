"""E25 hash-only full-data readiness, deterministic selection and E26 handoff."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.final_ensemble_core import *

def readiness():
    from src.r21_frozen_inference import no_fitting,audit_bundle,production_blend
    from src.self_generated_ensemble_sources import full_model_availability
    with no_fitting():
        availability=full_model_availability();bundles={m:audit_bundle(m) for m in ('GB','B3')}
    for m in ('GB','B3'):assert bundles[m]['passed'] and bundles[m]['persisted']['eligible'],('Full-data historical reproducibility unresolved',m)
    sub=ROOT/'results/submissions/submission_r21_01_gb75_b325.csv';manifest=read(sub.with_name(sub.stem+'_manifest.json'));assert sha256(sub)==manifest['output_csv_sha256']
    ids=pd.read_csv(ROOT/'data/raw/test.csv',usecols=['id']).id.to_numpy();r=pd.read_csv(sub,float_precision='round_trip');assert np.array_equal(r.id,ids)
    gb=pd.read_csv(ROOT/bundles['GB']['persisted']['csv'],usecols=['id','is_fraud'],float_precision='round_trip');b3=pd.read_csv(ROOT/bundles['B3']['persisted']['csv'],usecols=['id','is_fraud'],float_precision='round_trip');assert np.array_equal(gb.id,ids) and np.array_equal(b3.id,ids)
    expected=production_blend(gb.is_fraud.to_numpy(),b3.is_fraud.to_numpy());error=float(np.max(np.abs(expected-r.is_fraud.to_numpy())));assert error<=1e-12
    availability['CNN']=dict(available=False,physical_models=1,reason='Complete dev OOF and fold checkpoints; no frozen full-data CNN bundle/calibration')
    convergence={m:dict(reliable=True,evidence='E21/E24 hash-protected self-trained checkpoint provenance; selected model convergence recorded') for m in MODELS}
    tab=[]
    for path in (ROOT/'results/evaluations/experiment13_tabm/full_cv/fits').glob('D2_*_inner/complete.json'):
        m=read(path);selection=m['selection'];tab.append(dict(path=str(path.relative_to(ROOT)),sha256=sha256(path),seed=m['split_seed'],learner_seed=m['learner_seed'],fold=m['fold'],best_epoch=selection['best_epoch'],completed_epochs=m['completed_epochs'],converged=selection['converged'],stop_reason=selection['stop_reason']))
    assert len(tab)==12;convergence['TAB']=dict(reliable=all(r['converged'] for r in tab),records=tab,reason='Selected D2 uses arithmetic probability mean of learner42 and learner2909; no conflation with D0/D1')
    cnn=[]
    for row in read(E22/'fit_ledger.json'):
        if row['kind']=='train' and row['status']=='complete' and row['stage'].endswith('_inner'):
            path=ROOT/row['folder']/'metrics.json';m=read(path);cnn.append(dict(path=str(path.relative_to(ROOT)),sha256=sha256(path),seed=m['seed'],fold=m['fold'],best_epoch=m['best_epoch'],completed_epochs=len(m['history']),cap_hit=m['cap_hit'],reload_parity=m['parity']))
    assert len(cnn)==6;convergence['CNN']=dict(reliable=all(not r['cap_hit'] and r['reload_parity']<=1e-6 for r in cnn),cap_hit_inner_fits=sum(r['cap_hit'] for r in cnn),records=cnn,reason='Three of six inner CNN fits hit cap; convergence inconclusive; cannot strict-promote CNN blends')
    cat=pd.read_csv(ROOT/'results/evaluations/experiment12_catboost/resumed_20261115/fold_results.csv');convergence['CAT']=dict(reliable=bool(cat.converged.all()),evidence='Six selected depth2 inner/refit fold records',selected_rounds=cat['rounds'].tolist())
    inventory=pd.read_csv(OUT/'model_registry_verified.csv');proof_registry=pd.read_csv(E21/'model_registry.csv');current_checks=[]
    for model in ('B3','GB','G5','X1'):
        passed=True
        for row in proof_registry[proof_registry.model_id==model].itertuples():
            for proof in json.loads(row.proofs):
                folder=ROOT/proof['checkpoint'];complete=read(folder/'complete.json');passed &= bool(complete['converged']);job=read(folder/'job.json')
                item=dict(model=model,seed=row.seed,fold=proof['fold'],checkpoint=str(folder.relative_to(ROOT)),converged=complete['converged'])
                if model in ('B3','GB'):
                    glm=ROOT/job['glm_folder'];gm=read(glm/'complete.json');passed &= bool(gm['converged']);item['GLM_converged']=gm['converged'];item['GLM_checkpoint']=str(glm.relative_to(ROOT))
                current_checks.append(item)
        convergence[model]=dict(reliable=bool(passed),evidence='Current selected outer checkpoint and associated GLM convergence checked; no refit performed')
    plans={
      'CAT':dict(status='not_ready_requires_new_full_data_calibration',configuration='configs/experiment12_catboost_protocol.json',features='Exact42 A1 raw+leakage-safe digit TE; unchanged CatBoost depth2',iteration_policy='Future: lock ceil median of the six registered selected inner rounds, or original full-data calibration policy, before any new fit; no Public tuning',averaging='One registered selected CatBoost learner, not a substituted three-fold test ensemble',parity='Freeze full-label cross-fitted TE train values and full mapping for test; native vocabulary from full training only; checkpoint save/load parity',resources='CPU2 sequential; recorded historical development measurements only, full-data peak unmeasured'),
      'TAB':dict(status='not_ready_requires_new_full_data_calibration',configuration='configs/experiment13_tabm_protocol.json',features='Exact42 features and original D2 PLE/version/scaler fit scope',epoch_policy='Future: derive fixed epochs separately per learner from its six D2 inner best epochs; freeze deterministic aggregation before fitting',averaging='Preserve50/50 arithmetic probability mean of learner42 and learner2909; no logit substitution',parity='Train-local PLE/encoder/scaling; test unknown handling and checkpoint parity before full inference',resources='Two sequential learners, original architecture/effective batches; paging/microbatching only operational changes; full-data VRAM unmeasured'),
      'X1':dict(status='not_ready_requires_new_full_data_calibration',configuration='results/evaluations/experiment19_xgboost_digit_te/frozen_protocol.json',features='Frozen X1 matched42 A1 representation; same categorical and target encoding semantics',iteration_policy='Future: use original inner-only selected iteration records, lock aggregation/calibration before full refit; no outer/test label selection',averaging='Registered single learner; do not silently replace with CV-fold averaging',parity='Encoder train/test scope, model save/load and positive-score orientation verified before test inference',resources='CPU2 sequential and original tree settings; no RAM threshold, full-data allocation measurement still required'),
      'CNN':dict(status='not_ready_and_convergence_inconclusive',configuration='results/evaluations/experiment22_shared_digit_cnn/frozen_protocol.json',features='Lossless raw numerical lexemes, frozen character/column/category/boolean representation',epoch_policy='Future: resolve/report existing cap limitation without silently retuning E22; if authorized, freeze full-data calibration derived from registered inner best epochs before training',averaging='One original shared-digit architecture; no extra learners/architectures or order averaging',parity='Train-only category vocabulary; lossless lexical encoder; same tensor schema and checkpoint parity',resources='Original effective batch/architecture, operational microbatch/accumulation if needed; CPU2/sequential, no minimum Available RAM'),
    }
    costs={'A1':1,'B3':2,'G5':1,'GB':2,'CAT':1,'TAB':2,'X1':1,'CNN':1};recipes=read(PROTOCOL)['E21_recipes'];recipe_readiness={}
    for name,w in recipes.items():recipe_readiness[name]=dict(ready=all(availability[m]['available'] for m in w),existing_full_bundle=all(availability[m]['available'] for m in w),physical_predictors=sum(costs[m] for m in w),reliable=all(convergence[m]['reliable'] for m in w),members=list(w))
    for name in ('R22-A','R22-B','R22-C'):recipe_readiness[name]=dict(ready=False,existing_full_bundle=False,physical_predictors=5,reliable=False,members=['GB','B3','CNN'],reason='CNN full-data bundle unavailable and inner convergence unresolved')
    result=dict(passed=True,model_fits=0,new_model_inference_runs=0,new_test_predictions_or_submissions=0,bundles=bundles,full_availability=availability,convergence=convergence,selected_checkpoint_checks=current_checks,future_nonfinalist_plans=plans,recipe_readiness=recipe_readiness,R21_existing_submission=dict(path=str(sub.relative_to(ROOT)),sha256=sha256(sub),rows=299984,max_error_vs_existing_members=error,interpretation='Newly checked existing saved-vector parity only; no new model inference'),historical_probe_reference=read(ROOT/'results/evaluations/milestone21_5_frozen_ensemble_submission/final_validation.json'),no_dev_checkpoint_assumed_full_data=True)
    save(OUT/'full_data_readiness.json',result);return [OUT/'full_data_readiness.json']

def select_finalist():
    summary=pd.read_csv(OUT/'frozen_ensemble_results.csv',float_precision='round_trip');folds=pd.read_csv(OUT/'ensemble_fold_deltas.csv',float_precision='round_trip');ready=read(OUT/'full_data_readiness.json');protocol=read(PROTOCOL);rows=[]
    for name in protocol['candidate_allowlist']:
        if name=='R21-01':continue
        metadata=ready['recipe_readiness'][name];d=np.array([[float(folds[(folds.model==name)&(folds.seed==seed)&(folds.fold==fold)].delta_AUC.iloc[0]) for fold in (1,2,3)] for seed in SEEDS]);decision=classify(d,ready=metadata['ready'],reliable=metadata['reliable'],promotable=name!='R22-C')
        decision.update(recipe=name,physical_predictors=metadata['physical_predictors'],existing_full_bundle=metadata['existing_full_bundle'],mean_AP_delta_seed42=float(summary[(summary.model==name)&(summary.seed==42)].delta_mean_AP.iloc[0]),mean_AP_delta_seed2026=float(summary[(summary.model==name)&(summary.seed==2026)].delta_mean_AP.iloc[0]));rows.append(decision)
    finalist=select_one(rows);assert finalist in protocol['candidate_allowlist'] and finalist!='R22-C'
    recipe=protocol['E21_recipes'][finalist] if finalist.startswith('R21-') else protocol['candidate_allowlist'][finalist]['formula']
    result=dict(status='incumbent_retained' if finalist=='R21-01' else 'strict_challenger_promoted',finalist=finalist,incumbent='R21-01',weights=recipe,space='clipped logit',epsilon=1e-6,protocol_sha256=sha256(PROTOCOL),strict_qualified=[r['recipe'] for r in rows if r['strict_promoted']],exploratory_not_promoted=[r['recipe'] for r in rows if r['status']=='exploratory_small_gain_not_promoted'],selection_uses_Public=False,selection_uses_bootstrap_CI=False,weights_optimized=False,independent_training_examples=699960,development_seeds=[42,2026],confirmation_seed_accessed=False,model_fits=0,E26_executed=False,reason='No challenger meets every frozen strict gain/reliability/full-data gate; retain incumbent' if finalist=='R21-01' else 'Passed every frozen strict criterion; deterministic tie-break applied',locked_unix=time.time())
    csv_save(OUT/'candidate_decisions.csv',rows);save(OUT/'finalist_decision.json',result)
    components={m:dict(bundle=ready['bundles'][m]['bundle'],bundle_manifest_sha256=ready['bundles'][m]['bundle_manifest_sha256'],protocol_sha256=ready['bundles'][m]['source_protocol_sha256'],selected_full_data_rounds=ready['bundles'][m]['selected_rounds'],inference_entrypoint=ready['bundles'][m]['inference_entrypoint']) for m in ('GB','B3')}
    save(OUT/'locked_finalist_recipe.json',dict(finalist=finalist,incumbent='R21-01',weights=recipe,epsilon=1e-6,space='clipped-logit, sigmoid optional for output',components=components,E25_protocol_sha256=sha256(PROTOCOL),train_sha256=protocol['dataset']['train_sha256'],locked_before_confirmation=True,confirmation_not_run=True))
    plan=f'''# Finalist inference plan — {finalist}

Decision: `{result['status']}`. Incumbent R21-01=75%completeGB+25%completeB3, clipped-logit EPS1e-6, float64. See `locked_finalist_recipe.json` for exact bundles/config hashes. Each tree correction has42 A1 inputs; GB additionally uses the separate frozen wide m50 G5 GLM design/encoder for its initialization. Do not substitute encoder statistics or combine a GLM with another correction checkpoint.

The existing GB/B3 full-data bundles were hash/schema/config/environment checked; existing saved test IDs/probabilities and margins retain their provenance. Their saved probabilities reproduce the existing R21 submission with maxerror={error_text(ready)}. This is existing-vector verification; no fresh model inference or submission was generated. Existing full-model rounds: GB279, B31110. They are full-data budgets from their own locked calibration, not arbitrary development-fold averages.

For the retained incumbent, no new full-data refit is needed merely to preserve current predictions. A future authorized inference run must transform only with unchanged fitted designs/encoders, check chunk/save-load parity, retain column order and IDs, and use the exact frozen recipe. Existing verified probabilities may be reused with lineage checks. Do not replace full-data bundles with a3fold test ensemble or perform test-label fitting. New finalist confirmation, if requested, uses fresh fold-local training under original GB/B3 protocols rather than these all-row full-data bundles on validation rows.

Nonfinalist CAT/TAB/X1/CNN full-data plans and readiness gaps are explicit in `full_data_readiness.json`. No calibration/refit is performed in E25 and no missing full-data model is treated as already available. E26/E27 require separate execution authorization; E25 creates no submission.
'''
    (OUT/'finalist_inference_plan.md').write_text(plan,encoding='utf8')
    handoff=f'''# E26 — Locked Finalist Confirmation: handoff, not execution

**Locked finalist: {finalist}.** Incumbent:R21-01. Exact weights `{json.dumps(recipe)}`, clipped probability-logits EPS1e-6, float64. Lock:`locked_finalist_recipe.json`; E25 protocol SHA256 `{sha256(PROTOCOL)}`. Public0.95098 is user-reported and is neither a selection input nor a confirmation target.

## Exact sources and schemas

Training data:`data/raw/train.csv`, SHA256 `{protocol['dataset']['train_sha256']}`,699960rows/24rawfeatures/id/is_fraud. See the42 ordered A1 correction features in existing bundle manifests and `configs/experiment10_digit_te_protocol.json`. G5 uses the separate60-key m50 cross-fitted TE + train-local sparse joint-one-hot GLM design, not a changed42-feature tree input. B3 uses its original B2 GLM initialization procedure. Exact full-data source bundles/config hashes:

```json
{json.dumps(components,indent=2)}
```

Relevant frozen development protocols:`results/evaluations/experiment20_plain_joint_glm/frozen_protocol.json` (GB/G5), `results/evaluations/experiment18_glm_initialized_lightgbm/frozen_protocol.json` (B3), `configs/experiment10_digit_te_protocol.json` (A1 digit keys/TE and source splits). Their current hashes are pinned in E25 protocol inputs/registry. Reuse each original train-local preprocessing/TE/GLM/LightGBM training code; do not alter hyperparameters, source semantics, raw/log1p design, C, smoothing or GLM initialization.

## Future seed3407 confirmation protocol

**Not executed or accessed in E25.** Only after this finalist lock and an explicit E26 execution request: create/use the reserved3outer-fold stratified confirmation partition with seed3407 under the original saved split-generation convention; use its inner I/J splits for selection and fresh outer T refits. All target encodings/GLM/scalers/vocabularies use permitted I/T only. Never evaluate a full-data699960model or an old development-fold checkpoint on confirmation V as if held out. Use original frozen learner-seed policies, stopping/refit rules and GLM convergence/init_score/eval_init_score/inference-parity checks.

Report each GB/B3/R21 outer AUC/AP, arithmetic mean of3foldROC-AUC primary, mean-foldAP secondary, pooledOOFdiagnostic, exactly one valid held-out prediction per699960ID. Do not blend predictions from different seeds or treat repeated partitions as independent datasets. This is a new locked partition of reused examples, not a new independent dataset or fully selection-bias-free holdout.

Freeze all E26 parameters/splits/checkpoint identities before confirmation scores. No alternative recipe, new weights, HPO or threshold search after seeing confirmation AUC. The incumbent retained in E25 has no claimed gain to reselect; adverse confirmation results must be documented/investigated without retroactive tuning.

## Stop conditions and recovery

Stop for true correctness/provenance/ID/target/fold mismatch, unresolved GLM or early-stopping reliability failure, nonfinite scores, failed init-score/inference parity, actual allocation/disk failure or severe system instability. Keep durable completed folds; resume only matching protocol/data/model/preprocessor/split identities with a single worker, CPU2, no minimum Available RAM/RSS/time gate. Do not close user applications or silently reduce rows/folds/epochs/architecture. Keep confirmation labels sealed until recipe lock; never repeatedly use them for feature/model selection.

## Refit/submission plan

Existing full-data GB/B3 bundles and current incumbent predictions are available and unchanged; no new refit is necessary solely to retain R21. If a future milestone authorizes inference, verify original calibration budgets (GB279/B31110), exact encoder/GLM/tree pairing, save-load/chunk parity, inputtest/template SHA and row-ID order. Reuse only self-generated predictions with matching lineage, or perform inference with the unchanged bundles. Do not silently switch between full-data refit and fold-model averaging. No new submission, Kaggle upload, GitHub push or E26 fit is performed by E25.
'''
    (OUT/'experiment26_handoff.md').write_text(handoff,encoding='utf8')
    return [OUT/n for n in ('candidate_decisions.csv','finalist_decision.json','locked_finalist_recipe.json','finalist_inference_plan.md','experiment26_handoff.md')]

def error_text(ready):return str(ready['R21_existing_submission']['max_error_vs_existing_members'])
