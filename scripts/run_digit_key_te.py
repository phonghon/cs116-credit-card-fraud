"""Experiment10: một fixed A1, strict phase-local CF target encoding, CPU2 và resume."""
import argparse,gc,logging,sys,io,unittest
from datetime import datetime,timezone
from decimal import Decimal,ROUND_FLOOR,ROUND_HALF_EVEN
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from src.common import ROOT,load_config,load_data,save_json,sha256
from scripts import run_cv as cv
from scripts.run_stage4a import parameters
from scripts.run_stage4a2 import reference_s2
from src.cv_analysis import summarize
from src.digit_key_target_encoder import SOURCE_COLUMNS,KEY_TYPES,FEATURE_NAMES,make_keys,index_hash

OUT=ROOT/'results/evaluations/experiment10_digit_te'
PROTOCOL=ROOT/'configs/experiment10_digit_te_protocol.json'
SOURCE=ROOT/'results/research/public_pipeline_gap_audit/source_snapshots/B_source_v369071572.txt'


def preserve():
    old=cv.read_json(OUT/'prior_project_snapshot.json')
    changed=[p for p,h in old.items() if not (ROOT/p).is_file() or sha256(ROOT/p)!=h]
    result=dict(files_checked=len(old),unchanged=not changed,changed=changed)
    save_json(OUT/'preservation.json',result)
    if changed:raise ValueError(f'Artifacts cũ thay đổi: {changed}')
    return result


def preflight():
    load_config();preserve();cv.require_memory('Experiment10 preflight',1536)
    stage=cv.read_json(ROOT/'configs/stage4_protocol.json');params=parameters(stage,'S2')
    if params!=cv.read_json(ROOT/'configs/stage4a2_protocol.json')['parameters'] or params!=cv.read_json(ROOT/'configs/stage4b_protocol.json')['parameters']:raise ValueError('S2 params khác')
    truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud'])
    features=stage['features']
    if len(features)!=24 or len(truth)!=699960 or any(c in features for c in ['id','is_fraud']):raise ValueError('Feature/data schema khác')
    verified={};split_hashes={}
    for seed in [42,2026]:
        splits,rows,oof=reference_s2(seed);y=truth.is_fraud.to_numpy()
        cv.validate_splits(splits,y);expected=cv.make_splits(y,dict(cv.read_json(ROOT/'configs/cv.json'),seed=seed))
        if set(expected)!=set(splits) or any(not np.array_equal(expected[k],splits[k]) for k in splits):raise ValueError('Splits khác')
        cv.validate_oof(oof,y,splits,rows);np.testing.assert_array_equal(oof.id,truth.id)
        for r in rows:
            if r['parameters']!=params or any(r[k]['features']!=features for k in ['inner_schema','outer_schema']):raise ValueError('A0 schema/params khác')
        verified[str(seed)]=summarize(rows,oof);split_hashes[str(seed)]={k:index_hash(v) for k,v in splits.items()}
    nb=cv.read_json(SOURCE);source=''.join(nb['cells'][39]['source'])
    for token in ['FLOATS6','np.floor(x + 1e-9)','np.round(x * 100)','np.floor(x * 10 + 1e-6)']:
        if token not in source:raise ValueError('Source key definitions không đủ/khác snapshot')
    import ast,re
    columns=ast.literal_eval(re.search(r'FLOATS6\s*=\s*(\[[^\]]+\])',source).group(1))
    if columns!=SOURCE_COLUMNS:raise ValueError('Source columns khác')
    research=ROOT/'results/research/public_pipeline_gap_audit'
    for name in ['recommended_experiments.md','research_decision.md','source_verification.md']:
        if not (research/name).is_file():raise FileNotFoundError(name)
    result=dict(valid=True,reference='S2 original24 Stage4A1 OOF',parameters=params,features=features,verified=verified,split_hashes=split_hashes,
                source_url='https://www.kaggle.com/kernels/scriptcontent/369071572/download',source_version=369071572,source_cell=39,source_sha256=sha256(SOURCE),
                experiment_adaptation='Compact18TE features, không raw cents/other keys/pairs/external lookup. Encoder seed731 theo user, khác audit draft0.',
                versions={p:cv.metadata.version(p) for p in ['lightgbm','pandas','numpy','scikit-learn','psutil']},resources=cv.resources())
    save_json(OUT/'preflight.json',result)
    return result


def audit_keys():
    facts=[]
    for name in ['train','test']:
        raw=pd.read_csv(ROOT/f'data/raw/{name}.csv',usecols=SOURCE_COLUMNS,dtype=str,keep_default_na=False)
        numeric=pd.read_csv(ROOT/f'data/raw/{name}.csv',usecols=SOURCE_COLUMNS);keys=make_keys(numeric)
        for col in SOURCE_COLUMNS:
            tokens=raw[col].unique();definitions={};max_precision=0
            for token in tokens:
                d=Decimal(token)
                if not d.is_finite():raise ValueError('CSV nonfinite')
                max_precision=max(max_precision,max(0,-d.as_tuple().exponent))
                definitions[token]=(int((d+Decimal('1e-9')).to_integral_value(rounding=ROUND_FLOOR)),
                                    int((10*d+Decimal('1e-6')).to_integral_value(rounding=ROUND_FLOOR)),
                                    int((100*d).to_integral_value(rounding=ROUND_HALF_EVEN))%100)
            for j,key in enumerate(KEY_TYPES):
                expected=raw[col].map({t:v[j] for t,v in definitions.items()}).to_numpy(dtype='int64')
                np.testing.assert_array_equal(keys[f'{col}__{key}'],expected)
            facts.append(dict(dataset=name,column=col,dtype=str(numeric[col].dtype),minimum=float(numeric[col].min()),maximum=float(numeric[col].max()),
                              negative_rows=int((numeric[col]<0).sum()),max_csv_decimal_places=max_precision,decimal_reference_matches=True))
        del raw,numeric,keys;gc.collect()
    save_json(OUT/'key_definition_audit.json',facts)
    text='# Exact digit-key definitions trước training\n\nSource cố định scriptVersion369071572, Cell39; source chỉ đọc, không execute. Compact adaptation đúng6columns×3keys, không full public reproduction.\n\n'
    text+='Columns: '+', '.join(SOURCE_COLUMNS)+'.\n\n| Key | Float64 operation | Output |\n|---|---|---|\n| integer | floor(x+1e-9) | int64 |\n| tenths | floor(10*x+1e-6) | int64 |\n| cents | rint(100*x) modulo100, ties-to-even | int64,0–99 |\n\n'
    text+='Số âm: floor theo toán học, không truncate-toward-zero; cents dùng Euclidean modulo100. Missing/Inf/int64 overflow dừng; không impute. Không thay dtype/values originals. TE giữfloat64, không cần float32 approximation. Key order column-major integer/tenths/cents;18names khóa trong protocol.\n\n'
    text+='CSV train/test numeric keys đã được đối chiếu exact Decimal operations trên raw tokens; không phát hiện collision/boundary mismatch ngoài grouping chủ ý. Đối chiếu test chỉ arithmetic/precision, không fit mapping/statistics hoặc lựa chọn features. Không suy luận target association.\n\n| Data | Column | Range | Decimal places tối đa | Negative rows | Reference match |\n|---|---|---|---:|---:|---|\n'
    for f in facts:text+=f"| {f['dataset']} | {f['column']} | {f['minimum']}–{f['maximum']} | {f['max_csv_decimal_places']} | {f['negative_rows']} | {f['decimal_reference_matches']} |\n"
    (OUT/'key_definition_audit.md').write_text(text,encoding='utf-8')
    return facts


def lock_protocol(pre):
    if PROTOCOL.exists():
        p=cv.read_json(PROTOCOL)
        if p['parameters']!=pre['parameters'] or p['split_hashes']!=pre['split_hashes'] or p['key_audit_sha256']!=sha256(OUT/'key_definition_audit.json'):raise ValueError('Preflight khác locked protocol')
        return p
    base=cv.read_json(ROOT/'configs/stage4a2_protocol.json')
    p=dict(experiment_id='Experiment10_compact_digit_key_cross_fitted_TE',revision=1,locked_at_utc=datetime.now(timezone.utc).isoformat(),
           hypothesis='Smoothed conditional risk theo digit groups có thể bổ sung S2; không mặc định có gain',
           original_features=pre['features'],source_columns=SOURCE_COLUMNS,key_types=KEY_TYPES,new_features=FEATURE_NAMES,total_features=42,
           key_rules=dict(integer='np.floor(float64(x)+1e-9).astype(int64)',tenths='np.floor(10*float64(x)+1e-6).astype(int64)',cents='np.rint(100*float64(x)).astype(int64) % 100'),
           key_policy=dict(negative='Mathematical floor, Euclidean modulo100',rounding='rint ties-to-even only cents; integer/tenths floor',missing_inf='stop',overflow='stop before int64 cast',output_dtype='int64',te_dtype='float64'),
           encoding=dict(smoothing=20,crossfit_folds=5,crossfit_seed=731,shuffle=True,splitter='StratifiedKFold',formula='(positive_sum+20*complement_prior)/(count+20)',
                         prior_scope='Encoder fit complement only, including unseen fallback; validation mapping fit on whole permitted training subset',
                         unseen='encoder training prior',reuse_across_populations=False),
           outer_seeds=[42,2026],learner_seed=42,split_hashes=pre['split_hashes'],parameters=pre['parameters'],early_stopping_rounds=200,final_rounds_2249_used=False,
           selection=base['selection'],convergence=base['convergence'],primary_metric='ROC-AUC',secondary_metric='Average Precision',
           diagnostics=dict(prior_close_abs_tolerance=1e-5,nearly_constant_std_threshold=1e-8,rare_group_support_lt=5,drop_constant_features=False),
           resource_limits=dict(base['resource_limits'],maximum_rss_mib=2048,active_wall_budget_seconds=2700,sequential=True),
           budget=dict(configurations=1,new_outer_evaluations=6,inner_fits=6,outer_refits=6,encoding_operations_not_model_fits=True,toy_leakage_test_fits=2),
           failure_policy='Dừng an toàn; giữ checkpoints; không sửa parameters/keys/m. Bug sau model score phải log revision và scores đã xem, không trộn cùng experiment.',
           key_audit_sha256=sha256(OUT/'key_definition_audit.json'),source_sha256=pre['source_sha256'],
           scope='Một group18TE; không subsets/HPO/external/ensemble/seed3407/full-data/submission. Hai seeds không independent; practical gate không significance test.')
    save_json(PROTOCOL,p);return p


def run_tests(names,filename):
    stream=io.StringIO();suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(n) for n in names)
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    (OUT/f'{filename}.txt').write_text(stream.getvalue(),encoding='utf-8')
    info=dict(tests_run=result.testsRun,passed=result.wasSuccessful(),failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),test_source_sha256=sha256(ROOT/'tests/test_digit_key_te.py'))
    save_json(OUT/f'{filename}.json',info);print(stream.getvalue())
    if not result.wasSuccessful():raise ValueError('Tests không đạt; không train')
    return info


def run(args):
    pre=preflight()
    if not (OUT/'key_definition_audit.json').exists():audit_keys()
    protocol=lock_protocol(pre)
    if args.preflight_only:
        save_json(OUT/'run_state.json',dict(status='preflight_complete_protocol_locked',new_outer_fits=0));return
    from src.digit_key_training import ResourceBudget,run_fold
    from src import shallow_training
    from src.frequency_training import inspect_with_importance
    from src.digit_key_reporting import report
    sources=['scripts/run_digit_key_te.py','src/digit_key_target_encoder.py','src/digit_key_training.py','src/frequency_training.py','src/shallow_training.py','src/common.py','scripts/run_cv.py']
    config=dict(protocol=protocol,protocol_sha256=sha256(PROTOCOL),raw_sha256=sha256(ROOT/'data/raw/train.csv'),versions=pre['versions'],source_sha256={p:sha256(ROOT/p) for p in sources})
    lock=OUT/'experiment_config.json'
    if lock.exists() and cv.read_json(lock)!=config:raise ValueError('Code/data/protocol khác checkpoint; phải log revision, không trộn run')
    save_json(lock,config)
    if not (OUT/'pretraining_tests.json').exists():run_tests(['tests.test_digit_key_te.EncoderTests','tests.test_digit_key_te.OuterValidationPerturbationTests'],'pretraining_tests')
    else:
        t=cv.read_json(OUT/'pretraining_tests.json')
        if not t['passed'] or t['test_source_sha256']!=sha256(ROOT/'tests/test_digit_key_te.py'):raise ValueError('Pretraining tests/code khác; cần review')
    usage=cv.read_json(OUT/'resource_usage.json') if (OUT/'resource_usage.json').exists() else dict(before=cv.resources(),active_wall_consumed_seconds=0,resource_limits=protocol['resource_limits'])
    budget=ResourceBudget(2700-usage['active_wall_consumed_seconds']);save_json(OUT/'resource_usage.json',usage)
    old_out,old_fold,old_inspect=cv.OUT,cv.run_fold,shallow_training.inspect_model
    try:
        cv.require_memory('Experiment10 trước load',1536);budget.check()
        train,test,sample=load_data();del test,sample;gc.collect()
        frame=train[protocol['original_features']].copy();y=train.is_fraud.astype('uint8').to_numpy();ids=train.id.to_numpy();del train;gc.collect()
        cv.OUT,cv.run_fold,shallow_training.inspect_model=OUT,run_fold,inspect_with_importance
        for seed in ([42,2026] if args.seed=='both' else [int(args.seed)]):
            cv.require_memory(f'Experiment10 seed{seed}',1536);budget.check()
            splits,_,_=reference_s2(seed);name=f'digit_te_seed{seed}'
            cfg=dict(cv.read_json(ROOT/'configs/cv.json'),seed=seed,config_id='A1',experiment_name=name,output_dir=str(OUT),early_stopping_rounds=200,protocol_sha256=sha256(PROTOCOL),_budget=budget)
            cv.run_experiment(name,'lightgbm',frame,y,ids,splits,protocol['parameters'],cfg)
            report(protocol);preserve();gc.collect()
        summary=report(protocol);preserve()
        save_json(OUT/'run_state.json',dict(status='complete' if len(summary['seeds'])==2 else 'partial_requested_subset',completed_seeds=list(summary['seeds']),after=cv.resources()))
    finally:
        cv.OUT,cv.run_fold,shallow_training.inspect_model=old_out,old_fold,old_inspect
        usage['active_wall_consumed_seconds']+=perf_counter()-budget.started;usage['after']=cv.resources();save_json(OUT/'resource_usage.json',usage)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--preflight-only',action='store_true');parser.add_argument('--seed',choices=['both','42','2026'],default='both');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',handlers=[logging.FileHandler(OUT/'run_log.txt',encoding='utf-8'),logging.StreamHandler()],force=True)
    try:run(args)
    except Exception as exc:
        state=cv.read_json(OUT/'run_state.json') if (OUT/'run_state.json').exists() else {}
        state.update(status='blocked_memory' if isinstance(exc,MemoryError) else 'stopped_budget' if isinstance(exc,TimeoutError) else 'failed',error=f'{type(exc).__name__}: {exc}',resources=cv.resources())
        save_json(OUT/'run_state.json',state);logging.exception('Experiment10 dừng; giữ partial/checkpoints, không auto thay method')
        sys.exit(2 if isinstance(exc,MemoryError) else 1)
