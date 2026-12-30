"""Stage 4B: audit unsupervised, protocol khóa, một A1 frequency encoding."""
import argparse
import gc
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from src.common import ROOT, load_config, load_data, save_json, sha256
from scripts import run_cv as cv
from scripts.run_stage4a import parameters
from scripts.run_stage4a2 import reference_s2
from src.cv_analysis import summarize
from src.exact_value_audit import audit_exact_values
from src.frequency_encoding import select_columns

OUT = ROOT/'results/evaluations/stage4b'
PROTOCOL = ROOT/'configs/stage4b_protocol.json'
RULES = ROOT/'configs/stage4b_audit_rules.json'


def preserve():
    before = cv.read_json(OUT/'prior_stages_snapshot.json')
    changed = [p for p, h in before.items() if not (ROOT/p).is_file() or sha256(ROOT/p) != h]
    result = dict(files_checked=len(before), unchanged=not changed, changed=changed)
    save_json(OUT/'preservation.json', result)
    if changed:
        raise ValueError(f'Artifacts cũ thay đổi: {changed}')
    return result


def preflight():
    load_config(); preserve()
    p4a = cv.read_json(ROOT/'configs/stage4_protocol.json')
    p4a2 = cv.read_json(ROOT/'configs/stage4a2_protocol.json')
    params = parameters(p4a, 'S2')
    if params != p4a2['parameters'] or p4a['features'] != p4a2['original_features']:
        raise ValueError('Reference parameters/features khác')
    truth = pd.read_csv(ROOT/'data/raw/train.csv', usecols=['id','is_fraud'])
    if len(truth) != 699960 or len(p4a['features']) != 24:
        raise ValueError('Dataset/features khác')
    verified, split_hashes = {}, {}
    for seed in [42,2026]:
        splits, rows, oof = reference_s2(seed)
        cv.validate_splits(splits, truth.is_fraud.to_numpy())
        expected = cv.make_splits(truth.is_fraud.to_numpy(), dict(cv.read_json(ROOT/'configs/cv.json'), seed=seed))
        if set(expected) != set(splits) or any(not np.array_equal(expected[k],splits[k]) for k in splits):
            raise ValueError('CV splits mismatch')
        cv.validate_oof(oof, truth.is_fraud.to_numpy(), splits, rows)
        np.testing.assert_array_equal(oof.id,truth.id)
        for row in rows:
            if row['parameters'] != params or any(row[k]['features'] != p4a['features'] for k in ['inner_schema','outer_schema']):
                raise ValueError('S2 parameters/schema mismatch')
        verified[str(seed)] = summarize(rows, oof)
        import hashlib
        split_hashes[str(seed)] = {k:hashlib.sha256(v.astype('<i8').tobytes()).hexdigest() for k,v in splits.items()}
    # Verify manifests read-only; không gọi preserve() của các stages cũ vì có side effect.
    manifests = {}
    for folder in ['stage4a','stage4a_final','stage4a2']:
        path = ROOT/f'results/evaluations/{folder}/artifact_manifest.json'
        if path.exists():
            entries = cv.read_json(path)
            changed = [p for p,h in entries.items() if not (ROOT/p).is_file() or sha256(ROOT/p) != h]
            if changed: raise ValueError(f'Manifest {folder} khác: {changed}')
            manifests[folder] = dict(files_checked=len(entries), unchanged=True)
    if cv.read_json(ROOT/'results/evaluations/stage4a2/experiment_summary.json')['selection']['selected'] != 'A0':
        raise ValueError('Cần reference S2 original')
    import nbformat
    notebooks = {}
    for name in ['05_shallow_lightgbm.ipynb','07_targeted_feature_engineering.ipynb']:
        nb = nbformat.read(ROOT/'notebooks'/name,as_version=4); nbformat.validate(nb)
        errors = sum(o.output_type=='error' for c in nb.cells if c.cell_type=='code' for o in c.outputs)
        if errors: raise ValueError('Notebook reference có error')
        notebooks[name] = dict(valid=True, error_outputs=errors)
    result = dict(valid=True, reference='S2 original 24 features, Stage4A1 OOF', parameters=params,
                  features=p4a['features'], verified=verified, split_hashes=split_hashes, manifests=manifests,
                  notebooks=notebooks, versions={p:cv.metadata.version(p) for p in ['lightgbm','pandas','numpy','scikit-learn','psutil']},
                  preprocessing='Vocabulary chỉ fit inner training rồi outer training. Encoder sẽ fit riêng cùng subset; không dùng final rounds2249.')
    save_json(OUT/'preflight.json', result)
    return result


def audit(pre):
    rules = cv.read_json(RULES)
    cv.require_memory('Stage4B audit',1536)
    # Function audit chỉ nhận feature names/rules, không được truyền labels.
    table, selected = audit_exact_values(pre['features'], rules, OUT)
    logging.info('Unsupervised selected columns: %s', selected)
    return table, selected


def lock_protocol(pre, table, selected):
    if selected != select_columns(table, cv.read_json(RULES)):
        raise ValueError('Selected columns khác unsupervised rule')
    if PROTOCOL.exists():
        p = cv.read_json(PROTOCOL)
        if p['selected_columns'] != selected or p['audit_sha256'] != sha256(OUT/'exact_value_audit.csv'):
            raise ValueError('Audit/columns khác protocol đã khóa')
        return p
    p4a2 = cv.read_json(ROOT/'configs/stage4a2_protocol.json')
    protocol = dict(experiment_id='Stage4B_train_only_LOO_frequency',version=1,locked_at_utc=datetime.now(timezone.utc).isoformat(),
        hypothesis='Exact-value repetition có thể bổ sung tín hiệu cho S2; kiểm định một nhóm frequency features',
        eligibility=cv.read_json(RULES), selected_columns=selected,
        new_features=[f'{c}_loo_frequency' for c in selected], original_features=pre['features'],
        encoding=dict(training='(count_training(v)-1)/(N_training-1)', validation='count_training(v)/N_training',
                      unseen=0, rounding=False, target_used=False, missing_policy='Dừng nếu selected column có missing/Inf',
                      fit_scope='Inner training riêng; outer training riêng; không fit toàn train trước CV, không train+test'),
        outer_seeds=[42,2026], learner_seed=42, inner_seed_rule='outer_seed + fold_number',
        validation='Nguyên outer/inner splits Stage2/3A; per-fold inner early stopping rồi outer refit',
        split_hashes=pre['split_hashes'], parameters=pre['parameters'], early_stopping_rounds=200,
        final_rounds_2249_used=False, primary_metric='ROC-AUC', selection=p4a2['selection'],
        convergence=p4a2['convergence'], resource_limits=p4a2['resource_limits'],
        budget=dict(new_configurations=1,maximum_outer_evaluations=6,maximum_inner_and_refit_fits=12,no_extra_search=True),
        audit_sha256=sha256(OUT/'exact_value_audit.csv'), audit_rules_sha256=sha256(RULES),
        selected_columns_sha256=sha256(OUT/'selected_columns.json'),
        limitations='LOO train/validation distribution shift; hai seeds không độc lập; outer folds đã quan sát; practical criteria không phải significance test',
        forbidden=['HPO','target encoding','external lookup','ensemble','third seed','full-data candidate','submission','LB selection','A2 variants'])
    save_json(PROTOCOL,protocol)
    return protocol


def run(args):
    before = cv.resources()
    pre = preflight()
    if (OUT/'exact_value_audit.csv').exists():
        table = pd.read_csv(OUT/'exact_value_audit.csv')
        selected = cv.read_json(OUT/'selected_columns.json')['columns']
        if selected != select_columns(table,cv.read_json(RULES)): raise ValueError('Cached selection khác')
    else:
        table, selected = audit(pre)
    if not selected:
        save_json(OUT/'run_state.json', dict(status='audit_complete_no_eligible_features',selected_columns=[],new_models_trained=0))
        preserve(); return
    protocol = lock_protocol(pre,table,selected)
    if args.audit_only:
        save_json(OUT/'run_state.json',dict(status='audit_complete_protocol_locked',selected_columns=selected,new_models_trained=0))
        preserve(); return
    from src.frequency_training import run_fold, inspect_with_importance
    from src import shallow_training
    from src.frequency_reporting import report
    config = dict(protocol_sha256=sha256(PROTOCOL),protocol=protocol,versions=pre['versions'],
                  raw_sha256={n:sha256(ROOT/f'data/raw/{n}.csv') for n in ['train','test']},
                  source_sha256={p:sha256(ROOT/p) for p in ['src/frequency_encoding.py','src/frequency_training.py','src/shallow_training.py','src/common.py','scripts/run_cv.py']})
    lock = OUT/'experiment_config.json'
    if lock.exists() and cv.read_json(lock) != config: raise ValueError('Code/data/protocol khác checkpoint')
    save_json(lock,config)
    if not (OUT/'resource_audit.json').exists():
        save_json(OUT/'resource_audit.json',dict(before=before,limits=protocol['resource_limits']))
    cv.require_memory('Stage4B trước load',1536)
    train,test,sample = load_data(); del test,sample; gc.collect()
    frame = train[protocol['original_features']].copy()
    y = train.is_fraud.astype('uint8').to_numpy(); ids=train.id.to_numpy(); del train; gc.collect()
    old_out,old_fold,old_inspect = cv.OUT,cv.run_fold,shallow_training.inspect_model
    try:
        cv.OUT,cv.run_fold,shallow_training.inspect_model = OUT,run_fold,inspect_with_importance
        for seed in ([42,2026] if args.seed=='both' else [int(args.seed)]):
            cv.require_memory(f'A1 seed{seed}',1536)
            splits,_,_ = reference_s2(seed); name=f'frequency_seed{seed}'
            cfg = dict(cv.read_json(ROOT/'configs/cv.json'),seed=seed,config_id='A1',experiment_name=name,output_dir=str(OUT),
                       early_stopping_rounds=200,frequency_columns=selected)
            cv.run_experiment(name,'lightgbm',frame,y,ids,splits,protocol['parameters'],cfg)
            report(protocol); preserve(); gc.collect()
    finally:
        cv.OUT,cv.run_fold,shallow_training.inspect_model = old_out,old_fold,old_inspect
    summary=report(protocol);preserve()
    save_json(OUT/'run_state.json',dict(status='complete' if len(summary['seeds'])==2 else 'partial_requested_subset',completed_seeds=list(summary['seeds']),after=cv.resources()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-only',action='store_true')
    parser.add_argument('--seed',choices=['both','42','2026'],default='both')
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.FileHandler(OUT/'run_log.txt',encoding='utf-8'),logging.StreamHandler()],force=True)
    try:run(args)
    except Exception as exc:
        state=cv.read_json(OUT/'run_state.json') if (OUT/'run_state.json').exists() else {}
        state.update(status='blocked_memory' if isinstance(exc,MemoryError) else 'failed',error=f'{type(exc).__name__}: {exc}',resources=cv.resources())
        save_json(OUT/'run_state.json',state);logging.exception('Stage4B dừng an toàn; giữ folds đã hoàn tất')
        sys.exit(2 if isinstance(exc,MemoryError) else 1)
