"""Experiment11:5-fold rounds calibration, full-data CF Digit-TE và candidate riêng."""
import argparse,gc,logging,sys,io,unittest
from contextlib import contextmanager
from datetime import datetime,timezone
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import joblib
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from src.common import ROOT,load_config,load_data,fit_schema,transform,save_json,sha256,check_raw_schema
from src.digit_key_target_encoder import SOURCE_COLUMNS,KEY_TYPES,FEATURE_NAMES,SMOOTHING,ENCODER_SEED,make_keys,RiskMapping,crossfit_encode,index_hash
from src.digit_key_training import prepare_phase,ResourceBudget
from src.final_digit_te_inference import encode_inference,load_predict
from src.shallow_training import inspect_model
from scripts import run_cv as cv
from scripts.run_stage4a import parameters
from scripts.run_stage4a2 import reference_s2
from scripts.train_final_s2 import calibration_fit,select_rounds,prediction_stats
from scripts.run_baseline import validate_submission
from src.cv_analysis import summarize

OUT=ROOT/'results/evaluations/experiment11'
PROTOCOL=ROOT/'configs/experiment11_final_digit_te.json'
DRAFT=ROOT/'configs/experiment11_confirmation_draft.json'
MODEL_DIR=ROOT/'results/models/s2_digit_te_final'
MODEL=MODEL_DIR/'model.joblib'
ENCODER=MODEL_DIR/'encoder.joblib'
SUBMISSION=ROOT/'results/submissions/submission_s2_digit_te.csv'


def preserve():
    old=cv.read_json(OUT/'prior_project_snapshot.json')
    changed=[p for p,h in old.items() if not (ROOT/p).is_file() or sha256(ROOT/p)!=h]
    result=dict(files_checked=len(old),unchanged=not changed,changed=changed)
    save_json(OUT/'preservation.json',result)
    if changed:raise ValueError(f'Protected artifacts thay đổi: {changed}')
    return result


def preflight():
    load_config();preserve()
    p10=cv.read_json(ROOT/'configs/experiment10_digit_te_protocol.json')
    used=cv.read_json(ROOT/'results/evaluations/experiment10_digit_te/experiment_config.json')
    if sha256(ROOT/'configs/experiment10_digit_te_protocol.json')!=used['protocol_sha256']:raise ValueError('Exp10 protocol khác')
    for path,h in used['source_sha256'].items():
        if sha256(ROOT/path)!=h:raise ValueError(f'Exp10 implementation khác: {path}')
    manifest=cv.read_json(ROOT/'results/evaluations/experiment10_digit_te/artifact_manifest.json')
    if any(sha256(ROOT/path)!=h for path,h in manifest.items()):raise ValueError('Exp10 manifest khác')
    params=parameters(cv.read_json(ROOT/'configs/stage4_protocol.json'),'S2')
    if params!=p10['parameters'] or SOURCE_COLUMNS!=p10['source_columns'] or FEATURE_NAMES!=p10['new_features'] or SMOOTHING!=20 or ENCODER_SEED!=731:raise ValueError('A1 definitions/params khác')
    summary=cv.read_json(ROOT/'results/evaluations/experiment10_digit_te/experiment_summary.json')
    if summary['selection']['status']!='improvement_candidate':raise ValueError('A1 chưa đủ gate')
    if not cv.read_json(ROOT/'results/evaluations/experiment10_digit_te/test_results.json')['passed']:raise ValueError('Exp10 tests không đạt')
    # Saved OOF validation, không train hoặc chạy lại Experiment10.
    truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud']);verified={}
    for seed in [42,2026]:
        splits,_,_=reference_s2(seed)
        rows=cv.read_json(ROOT/f'results/evaluations/experiment10_digit_te/fold_results_digit_te_seed{seed}.json')
        oof=pd.read_csv(ROOT/f'results/evaluations/experiment10_digit_te/oof_digit_te_seed{seed}.csv')
        cv.validate_oof(oof,truth.is_fraud.to_numpy(),splits,rows);np.testing.assert_array_equal(oof.id,truth.id)
        verified[str(seed)]=summarize(rows,oof)
    metrics=cv.read_json(ROOT/'results/evaluations/stage4a_final/final_training_metrics.json')
    if sha256(ROOT/'results/models/lightgbm_s2_final.joblib')!=metrics['model_sha256']:raise ValueError('S2 model khác')
    import nbformat
    nb=nbformat.read(ROOT/'notebooks/10_digit_key_target_encoding.ipynb',as_version=4);nbformat.validate(nb)
    if any(o.output_type=='error' for c in nb.cells if c.cell_type=='code' for o in c.outputs):raise ValueError('Exp10 notebook có lỗi')
    result=dict(valid=True,encoder_reused='src/digit_key_target_encoder.py / src/digit_key_training.py unchanged',
                experiment10_protocol_sha256=used['protocol_sha256'],parameters=params,original_features=p10['original_features'],feature_names=p10['original_features']+FEATURE_NAMES,
                source_columns=SOURCE_COLUMNS,key_rules=p10['key_rules'],key_policy=p10['key_policy'],verified_Exp10=verified,resources=cv.resources(),
                old_S2_model_sha256=metrics['model_sha256'],old_S2_submission_sha256=sha256(ROOT/'results/submissions/submission_s2_shallow.csv'),
                versions={p:cv.metadata.version(p) for p in ['lightgbm','pandas','numpy','scikit-learn','joblib','psutil']})
    save_json(OUT/'preflight.json',result);return result


def lock_protocol(pre):
    if PROTOCOL.exists():
        p=cv.read_json(PROTOCOL)
        if p['parameters']!=pre['parameters'] or p['experiment10_protocol_sha256']!=pre['experiment10_protocol_sha256']:raise ValueError('Final protocol khác reference')
        return p
    p=dict(experiment_id='Experiment11_full_data_digit_TE_candidate',revision=1,locked_at_utc=datetime.now(timezone.utc).isoformat(),
           experiment10_protocol_sha256=pre['experiment10_protocol_sha256'],original_features=pre['original_features'],features=pre['feature_names'],
           source_columns=SOURCE_COLUMNS,key_rules=pre['key_rules'],key_policy=pre['key_policy'],smoothing=20,encoder_folds=5,encoder_seed=731,
           parameters=pre['parameters'],learner_seed=42,calibration=dict(splitter='StratifiedKFold',n_splits=5,shuffle=True,seed=42,max_rounds=6000,patience=200,
           selection='integer median of all5 best iterations; no scaling or best-score selection',failure='Any cap-limited/unknown convergence or methodological failure stops before full refit',independent_evaluation=False),
           full_training='Exactly one model; original24 +18 cross-fitted TE on all labelled rows, not full-map training TE',
           inference='RiskMapping fit on full labelled training only; no test statistics; unseen=full training prior',
           categorical='Observed training vocabulary per calibration subset, full labelled vocabulary for final; unknown -> missing as S2',
           resource_limits=dict(threads=2,device='cpu',sequential=True,minimum_start_available_mib=1536,minimum_phase_available_mib=1024,max_rss_mib=2048,active_wall_budget_seconds=2700),
           submission=dict(path=str(SUBMISSION),schema=['id','is_fraud'],rows=299984,template='data/raw/sample_submission.csv',automatic_upload=False),
           reload_tolerance=dict(rtol=1e-12,atol=1e-12,subset='first1000 official test rows'),
           failure_policy='Dừng an toàn, giữ checkpoints, không thay cap/patience/definitions; unverified existing candidate files không ghi đè',
           protected='Stage1–4B,Exp10,research,S2model/submission immutable',confirmation_seed_executed=False,
           scope='5 calibration model fits +1 full model fit; no HPO/external/ensemble/3407 execution')
    save_json(PROTOCOL,p);return p


def confirmation_draft(protocol):
    draft=dict(status='draft_not_frozen_not_executed',reference='S2 original24, Stage4A1 procedure',candidate='A1 fixed42 features, Experiment10 procedure',
               candidate_protocol_sha256=sha256(ROOT/'configs/experiment10_digit_te_protocol.json'),full_training_protocol_sha256=sha256(PROTOCOL),
               proposed_outer_seed=3407,n_splits=3,shuffle=True,inner_validation_fraction=.2,inner_seed_rule='outer_seed + fold_number',
               encoder=dict(folds=5,seed=731,smoothing=20,fit_scope='Inner training complement-only CF then outer training CF separately'),
               rounds='Each model/fold uses inner early stopping6000/200 then outer refit; neither full-data final rounds used',full_data_rounds_used=False,
               primary_metric='Mean paired outer-fold Delta ROC-AUC',secondary=['AP','pooled OOF AUC/AP','convergence','resources'],
               bootstrap=dict(replicates=2000,seed=110731,paired=True,stratified_by=['outer_fold','target'],same_resampled_rows_for_both_models=True,
                   estimator='Mean of3 fold-level paired AUC differences',interval='95% percentile CI2.5/97.5',role='Diagnostic, not extra post-hoc selection threshold',
                   limitation='Conditional on fitted predictions; row resampling does not capture retraining variability/dependent training folds'),
               practical_gate=dict(mean_delta_auc_min=.0005,positive_folds_min=2,worst_fold_delta_min=-.001,valid_convergence=True,no_methodological_failure=True),
               model_selection='Gate pass => robustness-supported finalist for explicit later decision, not independent-test verified winner; otherwise retain original S2',
               failure='Stop technical/resource/cap/leakage failures, preserve evidence; no key/smoothing/weight retries on confirmation labels',
               locking='After permitted development ends, freeze separate confirmation protocol and code/data/finalist checksums before creating splits; draft is not execution authorization',
               resource_limits=protocol['resource_limits'],execute=False,split_indices_created=False,metrics_computed=False,
               warning='Same labelled rows/new seed is robustness confirmation, not independent test')
    if DRAFT.exists() and cv.read_json(DRAFT)!=draft:raise ValueError('Confirmation draft đã khác; không âm thầm ghi đè')
    if not DRAFT.exists():save_json(DRAFT,draft)
    text='# Finalist confirmation — DRAFT, CHƯA CHẠY\n\nReference S2 original; candidate A1 fixed Digit-TE procedure. Proposed seed3407,3-fold stratified shuffle. Chưa tạo indices, fit, predict hoặc tính metrics seed3407. Đây là robustness trên cùng labelled rows, không independent test.\n\n'
    text+='Mỗi model/fold chọn rounds qua inner20% validation, cap6000/patience200, rồi outer refit; không dùng2249 củaS2 hoặc final median củaA1. Encoding và native vocabulary fit trong đúng inner/outer training subsets; CF5fold seed731,m20,complement-only prior/count/sum. Cần train reference/candidate trên cùng proposed folds khi được phép ở milestone sau; không dùng OOF42/2026 thay reference confirmation.\n\n'
    text+='Primary estimator: mean3 paired fold Delta ROC-AUC. Gate: mean delta≥+0.0005,≥2/3 positive folds,worst delta≥−0.001,convergence/method hợp lệ. AP/pooled AUC/resources diagnostics. Bootstrap2000 replicates,seed110731,stratified theo outer fold và target; dùng cùng sampled rows choA0/A1, tính fold deltas rồi mean,95% percentile CI. CI chỉ diagnostic, không thêm threshold sau khi xem kết quả. Bootstrap conditional on fixed predictions, không capture retraining variance hoặc dependent-fold uncertainty.\n\n'
    text+='Gate pass => robustness-supported finalist, không tự xác nhận final winner. Gate fail => giữS2; technical/convergence/resource/leakage fail => dừng, không mở variants trên confirmation labels. Sau development phải freeze riêng protocol/code/data/finalist hashes trước khi tạo splits. Draft này không chạy confirmation và không mặc định candidate submission là winner.\n'
    path=OUT/'confirmation_protocol_draft.md'
    if path.exists() and path.read_text(encoding='utf-8')!=text:raise ValueError('Draft document khác')
    if not path.exists():path.write_text(text,encoding='utf-8')


@contextmanager
def guarded_fits(budget):
    original=lgb.LGBMClassifier.fit
    def fit(model,*args,**kwargs):
        budget.check()
        def guard(env):
            if env.iteration%25==0:budget.check()
        guard.order=5;guard.before_iteration=True
        kwargs['callbacks']=list(kwargs.get('callbacks') or [])+[guard]
        return original(model,*args,**kwargs)
    try:lgb.LGBMClassifier.fit=fit;yield
    finally:lgb.LGBMClassifier.fit=original


def persist_encoding(prefix,proof,assigned,diagnostics):
    path=OUT/f'{prefix}_encoding_folds.npy';np.save(path,assigned)
    proof=dict(proof,assignment_path=str(path),assignment_sha256=sha256(path),protocol_sha256=sha256(PROTOCOL))
    save_json(OUT/f'{prefix}_encoding_integrity.json',proof)
    pd.DataFrame(diagnostics).to_csv(OUT/f'{prefix}_encoding_diagnostics.csv',index=False)
    return proof


def select_final_rounds(rows):
    if any(r['cap_limited'] or not r['early_stopping_triggered'] for r in rows):
        raise ValueError('Calibration convergence không hợp lệ; dừng trước final refit')
    return select_rounds(rows)


def calibrate(frame,y,protocol,budget):
    folds={}
    for fold,(ti,vi) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(frame,y),1):folds[f'train_{fold}']=ti;folds[f'validation_{fold}']=vi
    path=OUT/'calibration_splits.npz'
    if path.exists():
        saved=dict(np.load(path))
        if set(saved)!=set(folds) or any(not np.array_equal(saved[k],folds[k]) for k in folds):raise ValueError('Calibration indices khác')
    else:np.savez_compressed(path,**folds)
    rows=[]
    for fold in range(1,6):
        checkpoint=OUT/f'calibration_fold{fold}.json'
        if checkpoint.exists():
            row=cv.read_json(checkpoint)
            if row['protocol_sha256']!=sha256(PROTOCOL):raise ValueError('Calibration checkpoint protocol khác')
            proof=cv.read_json(row['integrity_path'])
            if sha256(proof['assignment_path'])!=proof['assignment_sha256']:raise ValueError('Calibration assignment khác')
            rows.append(row);logging.info('Reuse calibration fold%d',fold);continue
        cv.require_memory(f'calibration fold{fold}',1536);budget.check()
        save_json(OUT/'run_state.json',dict(status='running',phase='calibration',fold=fold))
        ti,vi=folds[f'train_{fold}'],folds[f'validation_{fold}']
        with cv.MemorySample() as memory:
            tx,vx,schema,diag,proof,assigned=prepare_phase(frame,ti,vi,y[ti],'calibration',budget.check)
            persist_encoding(f'calibration_fold{fold}',proof,assigned,diag)
            cv.require_memory('calibration model fit',1024);budget.check()
            row,curve=calibration_fit(tx,y[ti],vx,y[vi],protocol['parameters'])
            budget.check()
        save_json(OUT/f'calibration_curve{fold}.json',dict(validation_auc=curve))
        row.update(fold=fold,training_samples=len(ti),validation_samples=len(vi),schema=schema,parameters=protocol['parameters'],protocol_sha256=sha256(PROTOCOL),
                   integrity_path=str(OUT/f'calibration_fold{fold}_encoding_integrity.json'),**memory.result)
        save_json(checkpoint,row);rows.append(row)
        del tx,vx,curve,assigned;gc.collect()
        pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v,(dict,list))} for r in rows]).to_csv(OUT/'calibration_folds.csv',index=False)
        logging.info('Calibration fold%d AUC=%.8f AP=%.6f best=%d cap=%s',fold,row['roc_auc'],row['average_precision'],row['best_iteration'],row['cap_limited'])
    selected=select_final_rounds(rows);save_json(OUT/'final_rounds_selection.json',selected)
    return selected


def mapping_metadata(mapping,protocol,schema):
    return dict(n_labelled_rows=mapping.n,prior=mapping.prior,smoothing=20,source_columns=SOURCE_COLUMNS,key_rules=protocol['key_rules'],key_policy=protocol['key_policy'],
                feature_order=schema['features'],encoded_feature_order=FEATURE_NAMES,encoder_source_sha256=sha256(ROOT/'src/digit_key_target_encoder.py'),encoder_sha256=sha256(ENCODER),
                role='Inference only: full labelled mapping; never used for final training encodings',protocol_sha256=sha256(PROTOCOL))


def full_candidate(frame,y,test,sample,protocol,selected,budget):
    MODEL_DIR.mkdir(parents=True,exist_ok=True)
    model_metrics=OUT/'final_training_metrics.json';metadata_path=MODEL_DIR/'encoder_metadata.json'
    config=dict(parameters=dict(protocol['parameters'],n_estimators=selected['final_rounds']),features=protocol['features'],training_rows=len(frame),
                encoder=dict(folds=5,seed=731,smoothing=20),protocol_sha256=sha256(PROTOCOL),original_dtypes={c:str(frame[c].dtype) for c in frame})
    config_path=OUT/'final_training_config.json'
    if config_path.exists() and cv.read_json(config_path)!=config:raise ValueError('Final config khác')
    save_json(config_path,config)
    if MODEL.exists() and not model_metrics.exists():raise FileExistsError('Model file có nhưng chưa có verified checkpoint; không ghi đè')
    if MODEL.exists():
        metrics=cv.read_json(model_metrics)
        if sha256(MODEL)!=metrics['model_sha256'] or sha256(MODEL_DIR/'schema.json')!=metrics['schema_sha256']:raise ValueError('Final model/schema checksum khác')
        model=joblib.load(MODEL);schema=cv.read_json(MODEL_DIR/'schema.json')
        logging.info('Reuse final model đã fit, không retrain')
    else:
        cv.require_memory('full-data cross-fitting',1536);budget.check();indices=np.arange(len(frame))
        save_json(OUT/'run_state.json',dict(status='running',phase='full_data_crossfit'))
        with cv.MemorySample() as memory:
            # Existing helper trả thêm full-map probe; probe chỉ inference, không dùng fit.
            a,probe,diag,proof,assigned=crossfit_encode(frame,y,test.iloc[:1000],indices,np.arange(len(frame),len(frame)+1000),check=budget.check)
            persist_encoding('full_training',proof,assigned,diag)
            tx=pd.concat([frame,pd.DataFrame(a,index=frame.index,columns=FEATURE_NAMES)],axis=1)
            schema=fit_schema(tx);tx=transform(tx,schema)
            del a,probe,assigned;gc.collect()
            cv.require_memory('full-data model fit',1024);budget.check()
            model=lgb.LGBMClassifier(**config['parameters']);started=perf_counter()
            model.fit(tx,y,categorical_feature=list(schema['categories']))
            seconds=perf_counter()-started;budget.check();info=inspect_model(model)
            if info['tree_count']!=selected['final_rounds'] or info['actual_depth_max']>2 or info['actual_leaves_max']>4:raise ValueError('Final model cấu trúc/rounds khác')
            joblib.dump(model,MODEL,compress=3);save_json(MODEL_DIR/'schema.json',schema)
            del tx;gc.collect()
        metrics=dict(rows=len(frame),features=42,final_rounds=selected['final_rounds'],training_seconds=seconds,model_info=info,
                     model_sha256=sha256(MODEL),schema_sha256=sha256(MODEL_DIR/'schema.json'),protocol_sha256=sha256(PROTOCOL),**memory.result)
        save_json(model_metrics,metrics)
    if ENCODER.exists() and not metadata_path.exists():raise FileExistsError('Encoder file chưa có verified metadata; không ghi đè')
    budget.check()
    if ENCODER.exists():
        metadata=cv.read_json(metadata_path)
        if sha256(ENCODER)!=metadata['encoder_sha256']:raise ValueError('Encoder checksum khác')
        mapping=joblib.load(ENCODER)
    else:
        cv.require_memory('full labelled inference mapping',1024)
        mapping=RiskMapping().fit(make_keys(frame),y)
        joblib.dump(mapping,ENCODER,compress=3);save_json(metadata_path,mapping_metadata(mapping,protocol,schema))
    if mapping.n!=len(frame) or mapping.prior!=float(y.mean()):raise ValueError('Final mapping prior/population khác')
    cv.require_memory('official test inference',1024);budget.check()
    with cv.MemorySample() as memory:
        vx,diagnostics=encode_inference(test[protocol['original_features']],mapping,schema)
        prediction=model.predict_proba(vx)[:,1];before=prediction[:1000].copy()
        gains=model.booster_.feature_importance('gain');pd.DataFrame(dict(feature=schema['features'],gain=gains,group=['TE' if c in FEATURE_NAMES else 'original' for c in schema['features']])).to_csv(OUT/'feature_importance.csv',index=False)
        unknown={c:int((test[c].notna()&vx[c].isna()).sum()) for c in schema['categories']}
        del vx,model,mapping;gc.collect()
        reloaded,reloaded_diagnostics=load_predict(MODEL_DIR,test[protocol['original_features']].iloc[:1000])
        tol=protocol['reload_tolerance'];np.testing.assert_allclose(before,reloaded,rtol=tol['rtol'],atol=tol['atol'])
    save_json(OUT/'model_reload_validation.json',dict(passed=True,subset_rows=1000,maximum_absolute_difference=float(np.max(np.abs(before-reloaded))),tolerance=tol,feature_order_verified=True,model_sha256=sha256(MODEL),encoder_sha256=sha256(ENCODER)))
    save_json(OUT/'inference_mapping_diagnostics.json',dict(full_training_mapping_rows=len(frame),full_training_prior=float(y.mean()),crossfit_complement_rows=[p['fit_rows'] for p in cv.read_json(OUT/'full_training_encoding_integrity.json')['encoder_folds']],
        original_dtypes=config['original_dtypes'],features=42,unknown_test_categories=unknown,test_features=diagnostics,
        distribution_shift_note='Training CF mappings dùng559968 rows; inference mapping699960 rows,25% lớn hơn. Support/shrinkage/unseen có thể khác; không dùng full mapping để train.',**memory.result))
    if SUBMISSION.exists():
        if not (OUT/'submission_validation.json').exists():raise FileExistsError('Candidate đã tồn tại chưa verified; không ghi đè')
        np.testing.assert_allclose(pd.read_csv(SUBMISSION).is_fraud,prediction,rtol=1e-12,atol=1e-12)
    else:
        candidate=sample.copy();candidate['is_fraud']=prediction;candidate.to_csv(SUBMISSION,index=False)
    status=validate_submission(SUBMISSION,test,sample,load_config());status.update(sha256=sha256(SUBMISSION),model_reload_passed=True)
    save_json(OUT/'submission_validation.json',status)
    oof={str(seed):prediction_stats(pd.read_csv(ROOT/f'results/evaluations/experiment10_digit_te/oof_digit_te_seed{seed}.csv').prediction.to_numpy()) for seed in [42,2026]}
    save_json(OUT/'prediction_diagnostics.json',dict(test=prediction_stats(prediction),Experiment10_oof=oof,notes='Distribution diagnostic only; no tuning/threshold or Public Score decision'))


def validate_saved():
    load_config();preserve();protocol=cv.read_json(PROTOCOL);metrics=cv.read_json(OUT/'final_training_metrics.json');metadata=cv.read_json(MODEL_DIR/'encoder_metadata.json')
    if sha256(MODEL)!=metrics['model_sha256'] or sha256(ENCODER)!=metadata['encoder_sha256'] or sha256(MODEL_DIR/'schema.json')!=metrics['schema_sha256']:raise ValueError('Saved model/mapping/schema hash khác')
    test=pd.read_csv(ROOT/'data/raw/test.csv');sample=pd.read_csv(ROOT/'data/raw/sample_submission.csv')
    status=validate_submission(SUBMISSION,test,sample,load_config())
    p,_=load_predict(MODEL_DIR,test[protocol['original_features']].iloc[:1000]);expected=pd.read_csv(SUBMISSION).is_fraud.to_numpy()[:1000]
    np.testing.assert_allclose(p,expected,rtol=1e-12,atol=1e-12)
    return dict(valid=True,rows=len(test),subset_rows=1000,model_sha256=sha256(MODEL),encoder_sha256=sha256(ENCODER),submission_sha256=sha256(SUBMISSION))


def run(args):
    if args.validate_only:
        result=validate_saved();save_json(OUT/'saved_candidate_validation.json',result);logging.info('%s',result);return
    pre=preflight();protocol=lock_protocol(pre);confirmation_draft(protocol)
    if args.preflight_only:
        save_json(OUT/'run_state.json',dict(status='preflight_complete_protocol_locked',resources=cv.resources(),confirmation_executed=False));return
    sources=['scripts/train_final_digit_te.py','src/final_digit_te_inference.py','src/digit_key_target_encoder.py','src/digit_key_training.py','src/shallow_training.py','src/common.py','scripts/train_final_s2.py']
    config=dict(protocol_sha256=sha256(PROTOCOL),raw_sha256={n:sha256(ROOT/f'data/raw/{n}.csv') for n in ['train','test','sample_submission']},
                source_sha256={p:sha256(ROOT/p) for p in sources},versions=pre['versions'])
    lock=OUT/'experiment_config.json'
    if lock.exists() and cv.read_json(lock)!=config:raise ValueError('Code/data/protocol khác checkpoint')
    save_json(lock,config)
    cv.require_memory('Experiment11 trước load',1536)
    if not (OUT/'pretraining_tests.json').exists():
        stream=io.StringIO();result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('tests.test_final_digit_te.FinalProtocolTests'))
        (OUT/'pretraining_tests.txt').write_text(stream.getvalue(),encoding='utf-8');save_json(OUT/'pretraining_tests.json',dict(passed=result.wasSuccessful(),tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped)))
        if not result.wasSuccessful():raise ValueError('Pretraining tests failed')
    elif not cv.read_json(OUT/'pretraining_tests.json')['passed']:raise ValueError('Pretraining tests chưa đạt')
    usage=cv.read_json(OUT/'resource_usage.json') if (OUT/'resource_usage.json').exists() else dict(before=cv.resources(),active_wall_consumed_seconds=0,limits=protocol['resource_limits'])
    budget=ResourceBudget(2700-usage['active_wall_consumed_seconds']);save_json(OUT/'resource_usage.json',usage)
    try:
        train,test,sample=load_data();features=check_raw_schema(train,test,sample,load_config())
        if features!=protocol['original_features'] or len(train)!=699960:raise ValueError('Raw schema khác')
        frame=train[features];y=train.is_fraud.astype('uint8').to_numpy();del train;gc.collect()
        with guarded_fits(budget):
            selected=calibrate(frame,y,protocol,budget)
            full_candidate(frame,y,test,sample,protocol,selected,budget)
        preserve();save_json(OUT/'run_state.json',dict(status='complete',submission_ready=True,submission=str(SUBMISSION),confirmation_executed=False,after=cv.resources()))
    finally:
        usage['active_wall_consumed_seconds']+=perf_counter()-budget.started;usage['after']=cv.resources();save_json(OUT/'resource_usage.json',usage)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--preflight-only',action='store_true');parser.add_argument('--validate-only',action='store_true');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',handlers=[logging.FileHandler(OUT/'run_log.txt',encoding='utf-8'),logging.StreamHandler()],force=True)
    try:run(args)
    except Exception as exc:
        state=cv.read_json(OUT/'run_state.json') if (OUT/'run_state.json').exists() else {}
        state.update(status='blocked_memory' if isinstance(exc,MemoryError) else 'stopped_budget' if isinstance(exc,TimeoutError) else 'failed',error=f'{type(exc).__name__}: {exc}',resources=cv.resources(),submission_ready=False,confirmation_executed=False)
        save_json(OUT/'run_state.json',state);logging.exception('Experiment11 dừng an toàn, giữ checkpoints, không submit')
        sys.exit(2 if isinstance(exc,MemoryError) else 1)
