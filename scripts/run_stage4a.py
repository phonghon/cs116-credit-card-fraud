"""Stage 4A1: grid đã đăng ký trước, reuse CV và immutable references."""
import argparse
import gc
import logging
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import ROOT,load_config,load_data,save_json,sha256
from scripts import run_cv as cv
from scripts.run_hpo import reference
from src.cv_analysis import summarize
from src import shallow_training
import numpy as np
import pandas as pd

OUT=ROOT/'results/evaluations/stage4a'
PROTOCOL=ROOT/'configs/stage4_protocol.json'


def preserve():
    before=cv.read_json(OUT/'prior_stages_snapshot.json')
    changed=[p for p,h in before.items() if not (ROOT/p).exists() or sha256(ROOT/p)!=h]
    save_json(OUT/'preservation.json',dict(files_checked=len(before),unchanged=not changed,changed=changed))
    if changed:raise ValueError(f'Artifacts cũ thay đổi: {changed}')


def parameters(protocol,config_id):
    if config_id not in protocol['grid']:raise ValueError('Ngoài shallow grid')
    return dict(protocol['baseline_parameters'],**protocol['grid'][config_id],n_estimators=protocol['changed_parameters']['n_estimators'])


def preflight(protocol):
    base=load_config();preserve();cv.verify_saved_run(base)
    if base['model']!=protocol['baseline_parameters']:raise ValueError('Baseline params khác protocol')
    truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud'])
    if len(truth)!=699960 or truth.is_fraud.isna().any() or set(truth.is_fraud.unique())!={0,1}:raise ValueError('Dataset/target khác')
    features=cv.read_json(ROOT/'results/evaluations/dataset_audit.json')['features']
    if features!=protocol['features'] or len(features)!=24 or any(f in features for f in ['id','is_fraud']):raise ValueError('Features khác protocol')
    verified={}
    for seed in protocol['outer_seeds']:
        if seed not in [42,2026]:raise ValueError('Seed chưa được phép')
        splits,baseline_rows,baseline_oof=reference(seed)
        cv.validate_splits(splits,truth.is_fraud.to_numpy())
        cfg=dict(cv.read_json(ROOT/'configs/cv.json'),seed=seed)
        expected=cv.make_splits(truth.is_fraud.to_numpy(),cfg)
        if set(expected)!=set(splits) or any(not np.array_equal(expected[k],splits[k]) for k in splits):raise ValueError('Splits mismatch')
        rows=cv.read_json(ROOT/f'results/evaluations/stage3b/fold_results_seed{seed}.json')
        tuned=pd.read_csv(ROOT/f'results/evaluations/stage3b/oof_lightgbm_hpo_seed{seed}.csv')
        for label,records,oof in [('baseline',baseline_rows,baseline_oof),('tuned',rows,tuned)]:
            cv.validate_oof(oof,truth.is_fraud.to_numpy(),splits,records);np.testing.assert_array_equal(oof.id,truth.id)
            for row in records:
                if row['inner_schema']['features']!=features or row['outer_schema']['features']!=features:raise ValueError('Reference feature schema khác')
            stats=summarize(records,oof)
            saved=cv.read_json(ROOT/'results/evaluations/stage3b/experiment_summary.json')['seeds'][str(seed)][label]
            for metric in ['mean_cv_auc','std_cv_auc','pooled_oof_auc','mean_ap']:
                if abs(saved[metric]-stats[metric])>1e-12:raise ValueError('Reference metric khác OOF')
            verified[f'{label}_{seed}']=stats
    save_json(OUT/'preflight.json',dict(valid=True,verified=verified,feature_count=len(features),methodology='Outer/inner indices cũ khớp reconstruction. Vocabulary fit inner train rồi outer train. Outer labels chỉ chấm sau predict. References đã quan sát trong quá khứ, không phải test độc lập. Không phát hiện flaw nghiêm trọng trong phạm vi kiểm tra.',versions={p:cv.metadata.version(p) for p in ['lightgbm','pandas','numpy','scikit-learn','psutil']}))


def run(args):
    protocol=cv.read_json(PROTOCOL);preflight(protocol)
    lock=dict(protocol=protocol,protocol_sha256=sha256(PROTOCOL),raw_sha256=sha256(ROOT/'data/raw/train.csv'),versions=cv.read_json(OUT/'preflight.json')['versions'],
              source_sha256={p:sha256(ROOT/p) for p in ['src/shallow_training.py','scripts/run_cv.py','src/common.py']})
    path=OUT/'experiment_config.json'
    if path.exists() and cv.read_json(path)!=lock:raise ValueError('Protocol/code/data/version khác checkpoint; không trộn run')
    save_json(path,lock)
    save_json(OUT/'resource_audit.json',dict(before=cv.resources(),limits=protocol['resource_limits']))
    cv.require_memory('Stage4A1 trước load',protocol['resource_limits']['minimum_start_available_mib'])
    train,test,sample=load_data();del test,sample;gc.collect()
    frame=train[protocol['features']].copy();y=train.is_fraud.astype('uint8').to_numpy();ids=train.id.to_numpy();del train;gc.collect()
    old_out,old_fold=cv.OUT,cv.run_fold
    from src.shallow_reporting import report
    try:
        cv.OUT,cv.run_fold=OUT,shallow_training.run_fold
        for config_id in (list(protocol['grid']) if args.config=='all' else [args.config]):
            for seed in (protocol['outer_seeds'] if args.seed=='both' else [int(args.seed)]):
                name=f"shallow_{protocol['grid'][config_id]['num_leaves']}_seed{seed}"
                save_json(OUT/'run_state.json',dict(status='running',config_id=config_id,seed=seed,phase='resource_check'))
                cv.require_memory(name,protocol['resource_limits']['minimum_start_available_mib'])
                splits,_,_=reference(seed)
                cfg=dict(cv.read_json(ROOT/'configs/cv.json'),seed=seed,early_stopping_rounds=protocol['changed_parameters']['early_stopping_rounds'],config_id=config_id,experiment_name=name,output_dir=str(OUT))
                cv.run_experiment(name,'lightgbm',frame,y,ids,splits,parameters(protocol,config_id),cfg)
                report(OUT,protocol);preserve();gc.collect()
    finally:cv.OUT,cv.run_fold=old_out,old_fold
    summary=report(OUT,protocol)
    preserve()
    save_json(OUT/'run_state.json',dict(status='complete' if len(summary['experiments'])==8 else 'partial_requested_subset',completed_experiments=list(summary['experiments']),after=cv.resources(),protocol_sha256=sha256(PROTOCOL)))


def prepare_output(path):
    path=path.resolve();default=ROOT/'results/evaluations/stage4a'
    for protected in [ROOT/'data',ROOT/'results/models',ROOT/'results/submissions']+[ROOT/f'results/evaluations/{x}' for x in ['stage2','stage3a','stage3b']]:
        if path==protected or protected in path.parents:raise ValueError('Output thuộc Stage cũ/dữ liệu')
    if path!=default and path.exists() and any(path.iterdir()) and not (path/'prior_stages_snapshot.json').exists():raise ValueError('Output không rỗng và không có snapshot')
    path.mkdir(parents=True,exist_ok=True)
    if not (path/'prior_stages_snapshot.json').exists():save_json(path/'prior_stages_snapshot.json',cv.read_json(default/'prior_stages_snapshot.json'))
    return path


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--seed',choices=['both','42','2026'],default='both');parser.add_argument('--config',choices=['all','S1','S2','S3','S4'],default='all');parser.add_argument('--output-dir',type=Path,default=OUT);args=parser.parse_args()
    OUT=prepare_output(args.output_dir)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',handlers=[logging.FileHandler(OUT/'run_log.txt',encoding='utf-8'),logging.StreamHandler()],force=True)
    try:run(args)
    except Exception as exc:
        state=cv.read_json(OUT/'run_state.json') if (OUT/'run_state.json').exists() else dict(phase='preflight')
        state.update(status='blocked_memory' if isinstance(exc,MemoryError) else 'failed',error=f'{type(exc).__name__}: {exc}',resources=cv.resources());save_json(OUT/'run_state.json',state)
        logging.exception('Stage4A1 dừng, giữ checkpoints');sys.exit(2 if isinstance(exc,MemoryError) else 1)
