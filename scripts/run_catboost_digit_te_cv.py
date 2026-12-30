"""Experiment12 continuation: CPU2 nested CV, fixed blend, guarded child fits."""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import gc
import hashlib
import importlib.metadata as metadata
import json
import logging
import os
for _name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[_name]='2'
import subprocess
import time
import io
import unittest
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
import psutil
from catboost import CatBoostClassifier, Pool
from src.common import ROOT, load_config, load_data, save_json, sha256
from src.catboost_digit_te import OUT, PROTOCOL, CATS, prepare, native_frame, select_inner, metrics, score_digest
from src.digit_key_target_encoder import FEATURE_NAMES, SOURCE_COLUMNS, index_hash
from scripts import run_catboost_digit_te as old
from scripts.catboost_process_tree_watchdog import assert_session_health,SupervisionFailure,process_tree,stop_tree

BASE = ROOT / 'results/evaluations/experiment12_catboost'
AMENDMENT=BASE/'operational_amendment_01.json'
SOURCES = ['scripts/run_catboost_digit_te_cv.py', 'scripts/catboost_digit_te_worker.py',
           'src/catboost_digit_te.py', 'src/digit_key_target_encoder.py', 'src/digit_key_training.py',
           'scripts/run_catboost_digit_te.py', 'src/common.py', 'src/catboost_digit_te_reporting.py',
           'tests/test_catboost_digit_te_cv.py']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def operational_amendment():
    value=read(AMENDMENT)
    payload={k:v for k,v in value.items() if k!='amendment_sha256'}
    digest=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
    if digest!=value['amendment_sha256'] or value['original_protocol_sha256']!=sha256(PROTOCOL):
        raise ValueError('Operational amendment integrity mismatch')
    if value['maximum_allowed_total_attempts']!=19 or value['maximum_valid_completed_fits']!=18 or value['training_budget_seconds']!=10800:
        raise ValueError('Operational amendment không được đổi budgets khác')
    return value


def verify_frozen_sources(protocol):
    changes=operational_amendment()['implementation_hashes'] if AMENDMENT.exists() else {}
    for name,expected in protocol['source_sha256'].items():
        actual=sha256(ROOT/name)
        if actual==expected:continue
        approved=changes.get(name,{})
        if approved.get('before')!=expected or approved.get('after')!=actual:
            raise ValueError(f'Unapproved frozen source change: {name}')
    for name,value in changes.items():
        if sha256(ROOT/name)!=value['after']:raise ValueError(f'Operational source drift: {name}')


def supervision_health():
    session=os.environ.get('EXPERIMENT12_SUPERVISION_SESSION')
    if not session:raise SupervisionFailure('Main CV bắt buộc chạy qua continue_catboost_digit_te.py --run')
    return assert_session_health(session)


def resolve_fit_prefix(prefix):
    prefix=Path(prefix)
    if prefix.with_suffix('.json').exists():return prefix
    if prefix.parent==OUT/'fits' and (OUT/'fit_ledger.json').exists():
        matches=[r for r in read(OUT/'fit_ledger.json') if r['fit_id']==prefix.name and r['status']=='complete']
        if matches:return Path(matches[-1].get('artifact_prefix',str(prefix)))
    return prefix


def validate_recovery_checkpoints():
    """Đọc lại7 fits/model/cache; predict subset chỉ kiểm reload, không fit."""
    protocol=read(PROTOCOL);ledger=read(OUT/'fit_ledger.json')
    completed=[row for row in ledger if row['status']=='complete']
    if len(completed)!=7 or len(ledger)!=8:raise ValueError('Initial recovery state khác8/7')
    truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud'])
    baseline=read(OUT/'history_before_recovery/artifact_manifest.json')
    protected={name:h for name,h in baseline.items() if any(f'/{part}/' in name for part in ['fits','encoding','checkpoints'])}
    old.verify_hashes(protected)
    rows=[]
    for entry in completed:
        prefix=OUT/'fits'/entry['fit_id'];fit=verify_fit(prefix,sha256(PROTOCOL))
        job=read(str(prefix)+'_job.json');before=read(str(prefix)+'_before_fit.json')
        if entry['job_sha256']!=sha256(str(prefix)+'_job.json') or fit['payload_sha256']!=entry['job_sha256']:
            raise ValueError('Payload provenance mismatch')
        splits,_,_=old.reference_s2(entry['seed']);phase='inner' if entry['mode']=='inner' else 'outer'
        ti,vi=(splits[f'{phase}_{kind}_{entry["fold"]}'] for kind in ['train','valid'])
        if job['cache_key']['training_index_sha256']!=index_hash(ti) or job['cache_key']['validation_index_sha256']!=index_hash(vi):
            raise ValueError('Partition mismatch')
        if sha256(job['data_path'])!=job['data_sha256']:raise ValueError('Cached encoding changed')
        data=joblib.load(job['data_path'])
        np.testing.assert_array_equal(data['tx'].index,ti);np.testing.assert_array_equal(data['vx'].index,vi)
        np.testing.assert_array_equal(data['y'],truth.is_fraud.to_numpy()[ti])
        if entry['mode']=='inner':np.testing.assert_array_equal(data['yv'],truth.is_fraud.to_numpy()[vi])
        elif 'yv' in data:raise ValueError('V labels trong refit payload')
        if data['tx'].columns.tolist()!=protocol['features'] or before['feature_names']!=protocol['features']:
            raise ValueError('42-feature order mismatch')
        if job['params']!=before['parameters'] or job['params']!=dict(protocol['parameters'],depth=entry['depth'],iterations=job['params']['iterations']):
            raise ValueError('Model configuration mismatch')
        prediction=np.load(str(prefix)+'_prediction.npy')
        if len(prediction)!=len(vi) or not np.isfinite(prediction).all() or not ((prediction>=0)&(prediction<=1)).all():
            raise ValueError('Prediction shape/range')
        model=CatBoostClassifier();model.load_model(str(prefix)+'.cbm')
        if model.feature_names_!=protocol['features'] or model.tree_count_!=fit['tree_count']:
            raise ValueError('Reload model schema/rounds')
        if model.get_cat_feature_indices()!=[protocol['features'].index(c) for c in CATS]:raise ValueError('Categorical schema')
        reloaded=model.predict_proba(data['vx'].iloc[:100],thread_count=2)[:,1]
        np.testing.assert_allclose(reloaded,prediction[:100],rtol=1e-12,atol=1e-12)
        if entry['mode']=='inner' and (not fit['converged'] or fit['tree_count']!=fit['best_iteration_index']+1):raise ValueError('Inner convergence')
        if entry['mode']=='refit':
            selected=read(OUT/f'checkpoints/seed{entry["seed"]}_fold{entry["fold"]}_selection.json')
            chosen=select_inner(selected['candidates'])
            if chosen['depth']!=entry['depth'] or chosen['rounds']!=fit['tree_count']:raise ValueError('Nested selection mismatch')
        rows.append(dict(fit_id=entry['fit_id'],valid=True,validation_rows=len(vi),row_ids_verified=True,
            reload_max_abs_difference=float(np.max(np.abs(reloaded-prediction[:100]))),model_sha256=fit['model_sha256']))
        del model,data;gc.collect()
    for name,expected in protocol['source_sha256'].items():
        if name not in ['scripts/run_catboost_digit_te_cv.py','src/catboost_digit_te_reporting.py'] and sha256(ROOT/name)!=expected:
            raise ValueError('Scientific implementation changed')
    result=dict(passed=True,completed_fits_verified=7,completed_outer_folds_preserved=2,additional_model_fits=0,
        fits=rows,historical_resource_gap_preserved=True,protected_checkpoint_files=len(protected))
    save_json(OUT/'checkpoint_recovery_validation.json',result)
    save_json(OUT/'protected_checkpoint_hashes.json',protected)
    return result


def preserve():
    snapshot = read(OUT / 'prior_project_snapshot.json')
    start_path=OUT/'history_before_recovery/project_snapshot.json'
    start=read(start_path) if start_path.exists() else snapshot
    absent=[name for name in snapshot if name not in start and not (ROOT/name).exists()]
    if any(name!='notebooks/12_catboost_digit_te.ipynb' for name in absent):
        raise ValueError(f'Protected training artifact absent before recovery: {absent}')
    present={name:h for name,h in snapshot.items() if name not in absent}
    old.verify_hashes(present)
    result = dict(unchanged=True, protected_files=len(present), changed=[],preexisting_absences=absent,
        recovery_start_snapshot_files=len(start))
    save_json(OUT / 'preservation.json', result)
    return result


def memory_check():
    info = psutil.Process().memory_info()
    if psutil.virtual_memory().available/2**20 < 2048 or info.rss/2**20 > 3072:
        raise MemoryError('Experiment12 guard: available<2048MiB hoặc RSS>3072MiB')


def api_smoke(params, features):
    target = OUT / 'api_compatibility.json'
    if target.exists():
        result = read(target)
        if result['catboost_version'] != metadata.version('catboost') or not result['passed']:
            raise ValueError('API compatibility checkpoint không hợp lệ')
        return result
    memory_check()
    rng = np.random.default_rng(120731)
    frame = pd.DataFrame({c: rng.uniform(0, 100, 500) for c in features[:24]})
    for c in CATS:
        frame[c] = rng.choice(['alpha', 'beta', 'gamma'], len(frame))
    for c in features[18:24]:
        frame[c] = rng.integers(0, 2, len(frame)).astype(bool)
    y = rng.binomial(1, .2, len(frame)).astype('uint8')
    ti, vi = np.arange(400), np.arange(400, 500)
    fitted, resolved = [], {}
    started = time.perf_counter()
    with old.cv.MemorySample() as memory:
        for i, labels in enumerate([y, np.r_[y[:400], 1-y[400:]]]):
            tx, vx, diagnostics, proof, assign = prepare(frame, ti, vi, labels[ti], features, memory_check)
            model = CatBoostClassifier(**dict(params, iterations=24, depth=2))
            model.fit(Pool(tx, label=labels[ti], cat_features=CATS, thread_count=2), verbose=False, use_best_model=False)
            pred = model.predict_proba(Pool(vx, cat_features=CATS, thread_count=2), thread_count=2)[:, 1]
            fitted.append((tx, vx, pred, score_digest(model, vx)))
            if i == 0:
                model.save_model(OUT / 'api_smoke.cbm')
                reload_model = CatBoostClassifier(); reload_model.load_model(OUT / 'api_smoke.cbm')
                np.testing.assert_allclose(pred, reload_model.predict_proba(vx, thread_count=2)[:, 1], rtol=0, atol=0)
                resolved['2'] = model.get_all_params()
        pd.testing.assert_frame_equal(fitted[0][0], fitted[1][0]); pd.testing.assert_frame_equal(fitted[0][1], fitted[1][1])
        np.testing.assert_array_equal(fitted[0][2], fitted[1][2]); assert fitted[0][3] == fitted[1][3]
        es = CatBoostClassifier(**dict(params, iterations=300, depth=4))
        es.fit(Pool(tx, label=y[ti], cat_features=CATS, thread_count=2),
               eval_set=Pool(vx, label=y[vi], cat_features=CATS, thread_count=2),
               early_stopping_rounds=5, use_best_model=True, verbose=False)
        evaluated = len(es.get_evals_result()['validation']['AUC'])
        if evaluated >= 300 or es.tree_count_ != es.get_best_iteration()+1:
            raise ValueError('Smoke early stopping/off-by-one chưa xác minh được')
        resolved['4'] = es.get_all_params()
        assert Pool(tx, label=y[ti], cat_features=CATS, thread_count=2).get_cat_feature_indices() == [features.index(c) for c in CATS]
        memory_check()
    result = dict(passed=True, catboost_version=metadata.version('catboost'), cpu_threads=2, smoke_fits=3,
        schema_features=42, categorical_columns=CATS, finite_probabilities=True, reload_max_abs_difference=0,
        outer_label_perturbation_fixed_rounds_passed=True, same_fixed_model_digest=fitted[0][3],
        early_stopping_evaluated_iterations=evaluated, early_stopping_best_index=es.get_best_iteration(),
        best_index_plus_one_verified=True, smoke_only_not_performance_evidence=True,
        seconds=time.perf_counter()-started, resolved_smoke_parameters=resolved, **memory.result)
    save_json(target, result)
    save_json(OUT / 'catboost_resolved_params.json', dict(
        source='get_all_params từ real CPU smoke fits; operating cap/patience projected below before main fits',
        smoke=resolved, requested_main=params, main_depths=[2, 4], main_patience=200,
        main_expected={str(d): dict(resolved[str(d)], iterations=6000, depth=d,
            od_type='Iter', od_wait=200, use_best_model=True) for d in [2, 4]}))
    return result


def preflight():
    load_config(); memory_check(); preserve()
    previous = old.OUT
    try:
        old.OUT = OUT
        pre = old.audit_inputs()
    finally:
        old.OUT = previous
    draft = read(BASE / 'planned_protocol.json')
    api = api_smoke(draft['parameters'], read(OUT / 'feature_schema.json')['features'])
    pre.update(api_compatibility=api, versions={p: metadata.version(p) for p in ['catboost', 'lightgbm', 'numpy', 'pandas', 'scikit-learn', 'psutil', 'joblib']},
        deep_research_source='Full Deep Research2.0 không có trong local project/attachments; dùng thiết kế explicit user và planned_protocol.json, chờ user bổ sung path',
        draft_sha256=sha256(BASE / 'planned_protocol.json'))
    save_json(OUT / 'preflight.json', pre)
    return pre


def freeze(pre):
    if PROTOCOL.exists() and AMENDMENT.exists():
        existing=read(PROTOCOL);verify_frozen_sources(existing)
        if existing['parameters']!=read(BASE/'planned_protocol.json')['parameters'] or existing['saved_split_hashes']!=pre['saved_split_hashes'] or existing['versions']!=pre['versions']:
            raise ValueError('Scientific protocol/data/versions thay đổi')
        return existing
    draft = read(BASE / 'planned_protocol.json')
    schema = read(OUT / 'feature_schema.json')
    value = dict(experiment_id='Experiment12_CatBoost_DigitTE_fixed50_50', revision=1,
        primary=draft['primary'], secondary=draft['secondary'], parameters=draft['parameters'],
        depths=[2, 4], patience=200, learner_seed=42,
        features=schema['features'], categorical_columns=CATS,
        categorical_adapter='Raw nonmissing string labels, no numeric codes, no supervised external encoder',
        encoder=draft['encoding'], encoder_protocol_sha256=sha256(old.P10),
        encoder_source_sha256=sha256(ROOT / 'src/digit_key_target_encoder.py'),
        original_source_dtypes=schema['original_dtypes'], input_sha256=read(OUT / 'input_manifest.json'),
        source_sha256={p: sha256(ROOT / p) for p in SOURCES}, versions=pre['versions'],
        split_seeds=[42, 2026], saved_split_hashes=pre['saved_split_hashes'],
        selection=dict(depth='Highest inner best AUC; depth4 only if AUC4-AUC2>1e-5, otherwise depth2',
            rounds='zero-based best iteration+1; no scaling', require_both_inner_converged=True,
            convergence='evaluated_iterations<6000 AND evaluated-best_index-1>=200; any cap/unknown stop => cap_hit_inconclusive before refit'),
        refit=draft['refit'], fit_budget=draft['fit_budget'],
        resource_limits=dict(cpu_threads=2, sequential=True, maximum_rss_mib=3072,
            minimum_available_mib=2048, poll_seconds=.2, sustained_memory_violation_seconds=5,
            per_fit_wall_seconds=600, cumulative_worker_wall_seconds=10800,
            memory_scope='Sum parent+worker RSS conservative3GiB; each phase start requires2GiB available',
            time_scope='Worker launch through serialization/prediction; conservative includes non-fit overhead',
            termination='Parent terminate then wait5s/kill on violation; partial results invalid'),
        bootstrap=draft['bootstrap'], practical_gate=draft['practical_gate'],
        bootstrap_diagnostic_seconds_per_seed=900,
        ranking_pairs=dict(per_fold=100000, rng_seed=120042, sampling='Independent positive-negative draws with replacement per fold; shared pairs across3 predictions'),
        failure_policy=draft['failure'], prior_artifacts='Preserve every755 pre-existing file; new continuation namespace only',
        resume='Verify protocol/code/data/versions/phase/split/job/prediction/model/curve hashes; skip completed fits/folds; no automatic retry resource-truncated fits',
        diagnostics='AP, mean/pooled AUC, Pearson/Spearman, highrisk1%, paired ranking errors, gap, feature importance; no post-hoc tuning',
        prohibited=draft['prohibitions'], api_compatibility_sha256=sha256(OUT / 'api_compatibility.json'),
        resolved_params_sha256=sha256(OUT / 'catboost_resolved_params.json'), draft_sha256=pre['draft_sha256'])
    if PROTOCOL.exists():
        existing = read(PROTOCOL)
        comparison = {k: v for k, v in existing.items() if k != 'locked_at_utc'}
        if comparison != value:
            raise ValueError('Frozen protocol/code/data/package mismatch; không trộn run')
        return existing
    value['locked_at_utc'] = datetime.now(timezone.utc).isoformat()
    save_json(PROTOCOL, value)
    save_json(OUT / 'protocol_manifest.json', dict(path=str(PROTOCOL), sha256=sha256(PROTOCOL),
        locked_before_main_fit=True, main_fits_at_freeze=0, primary_outer_scores_observed=False))
    return value


def test_before_training():
    target = OUT / 'pretraining_tests.json'
    testpath = ROOT / 'tests/test_catboost_digit_te_cv.py'
    if target.exists():
        result = read(target)
        if not result['passed'] or result['test_source_sha256'] != sha256(testpath):
            raise ValueError('Tests/code changed')
        return result
    stream = io.StringIO()
    suite = unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromName(name) for name in
        ['tests.test_catboost_digit_te_cv.CoreTests', 'tests.test_digit_key_te.EncoderTests',
         'tests.test_catboost_digit_te_preflight.PreflightTests']])
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    (OUT / 'pretraining_tests.txt').write_text(stream.getvalue(), encoding='utf-8')
    info = dict(passed=result.wasSuccessful(), tests_run=result.testsRun, failures=len(result.failures),
        errors=len(result.errors), skipped=len(result.skipped), test_source_sha256=sha256(testpath),
        model_fits=0, api_smoke_fits_separately_recorded=3)
    save_json(target, info)
    if not info['passed']: raise ValueError('Pretraining tests failed')
    return info


def phase_cache(frame, y, splits, seed, fold, phase, protocol):
    ti, vi = (splits[f'{phase}_{name}_{fold}'] for name in ['train', 'valid'])
    prefix = OUT / f'encoding/seed{seed}_fold{fold}_{phase}'
    prefix.parent.mkdir(exist_ok=True)
    path, meta_path = Path(str(prefix) + '.joblib'), Path(str(prefix) + '.json')
    key = dict(training_index_sha256=index_hash(ti), validation_index_sha256=index_hash(vi),
        encoder_protocol_sha256=protocol['encoder_protocol_sha256'], encoder_source_sha256=protocol['encoder_source_sha256'],
        training_labels_sha256=hashlib.sha256(y[ti].tobytes()).hexdigest(), protocol_sha256=sha256(PROTOCOL))
    if meta_path.exists():
        meta = read(meta_path)
        if meta['cache_key'] != key or sha256(path) != meta['data_sha256']:
            raise ValueError('Phase cache/population hash khác')
        return meta
    if path.exists(): raise FileExistsError('Unverified phase cache; không overwrite')
    memory_check()
    tx, vx, ds, proof, assigned = prepare(frame, ti, vi, y[ti], protocol['features'], memory_check)
    data = dict(tx=tx, vx=vx, y=y[ti])
    if phase == 'inner': data['yv'] = y[vi]
    joblib.dump(data, path, compress=3)
    np.save(str(prefix) + '_assignments.npy', assigned)
    proof.update(cache_key=key, assignments_sha256=sha256(str(prefix) + '_assignments.npy'))
    save_json(str(prefix) + '_integrity.json', proof)
    pd.DataFrame(ds).to_csv(str(prefix) + '_diagnostics.csv', index=False)
    meta = dict(cache_key=key, data_path=str(path), data_sha256=sha256(path),
        integrity_path=str(prefix) + '_integrity.json', integrity_sha256=sha256(str(prefix) + '_integrity.json'),
        assignments_path=str(prefix) + '_assignments.npy', feature_order=protocol['features'],
        training_rows=len(ti), validation_rows=len(vi))
    save_json(meta_path, meta)
    del tx, vx, data
    gc.collect(); memory_check()
    return meta


def verify_fit(prefix, protocol_sha):
    prefix=resolve_fit_prefix(prefix)
    result = read(prefix.with_suffix('.json'))
    if result['protocol_sha256'] != protocol_sha:
        raise ValueError('Fit protocol mismatch')
    for suffix, key in [('_prediction.npy', 'probability_sha256'), ('.cbm', 'model_sha256'), ('_curve.json', 'curve_sha256')]:
        if sha256(str(prefix) + suffix) != result[key]: raise ValueError('Fit checkpoint hash mismatch')
    return result


def execute_fit(meta, seed, fold, mode, depth, rounds, protocol):
    folder = OUT / 'fits'; folder.mkdir(exist_ok=True)
    logical_id=f'seed{seed}_fold{fold}_{mode}_depth{depth}'
    ledger_path=OUT/'fit_ledger.json'
    ledger=read(ledger_path) if ledger_path.exists() else []
    prefix=resolve_fit_prefix(folder/logical_id)
    previous_attempts=[r for r in ledger if r['fit_id']==logical_id]
    completed=[r for r in previous_attempts if r['status']=='complete']
    amendment=operational_amendment()
    if previous_attempts and not completed:
        if logical_id!=amendment['authorized_replacement_fit_id'] or len(previous_attempts)!=1 or previous_attempts[0]['status']!='runtime_blocked':
            raise RuntimeError('Không được retry thêm failed attempts')
        prefix=folder/f'{logical_id}_attempt{len(ledger)+1:02d}'
    job_path = Path(str(prefix) + '_job.json')
    job = dict(data_path=meta['data_path'], data_sha256=meta['data_sha256'], prefix=str(prefix), mode=mode,
        params=dict(protocol['parameters'], depth=depth, iterations=rounds), protocol_sha256=sha256(PROTOCOL),
        cache_key=meta['cache_key'])
    if job_path.exists():
        if read(job_path) != job: raise ValueError('Fit job differs')
    else: save_json(job_path, job)
    resource_path = Path(str(prefix) + '_resources.json')
    if prefix.with_suffix('.json').exists() and resource_path.exists():
        resources = read(resource_path)
        if resources['status'] != 'complete': raise RuntimeError('Unsuccessful resource checkpoint')
        result = verify_fit(prefix, sha256(PROTOCOL))
        if result['payload_sha256'] != sha256(job_path): raise ValueError('Fit payload mismatch')
        logging.info('Reuse verified fit %s', prefix.name)
        return dict(result, resource_usage=resources)
    if completed:raise RuntimeError('Completed checkpoint thiếu artifacts; không retrain')
    if len(ledger) >= amendment['maximum_allowed_total_attempts']: raise TimeoutError('19 attempts budget exhausted')
    if sum(r['status']=='complete' for r in ledger)>=18:raise TimeoutError('18 valid completed fits budget exhausted')
    consumed = sum(r.get('worker_wall_seconds', 0) for r in ledger)
    if consumed >= 10800: raise TimeoutError('3h cumulative budget exhausted')
    memory_check()
    supervision_health()
    entry = dict(fit_id=logical_id,artifact_prefix=str(prefix),attempt_number=len(ledger)+1,status='started', seed=seed, fold=fold, mode=mode,
        depth=depth, protocol_sha256=sha256(PROTOCOL), job_sha256=sha256(job_path), started_at_utc=datetime.now(timezone.utc).isoformat())
    ledger.append(entry); save_json(ledger_path, ledger)
    logging.info('Start attempt %d/19 %s', len(ledger), prefix.name)
    started = time.perf_counter(); violation_since = None; stopped = None
    samples = []
    with open(str(prefix) + '.log', 'w', encoding='utf-8') as log:
        child = subprocess.Popen([sys.executable, '-B', '-X', 'utf8', str(ROOT/'scripts/catboost_digit_te_worker.py'), str(job_path)],
            cwd=ROOT, stdout=log, stderr=log, creationflags=subprocess.CREATE_NO_WINDOW)
        process = psutil.Process(child.pid);known={process.pid:process}
        while child.poll() is None:
            elapsed = time.perf_counter()-started
            try:
                supervision_health()
                members=process_tree(process,known)
                parent_memory = psutil.Process().memory_info()
                memories=[]
                for member in members:
                    try:memories.append(member.memory_info())
                    except psutil.NoSuchProcess:pass
                rss = (sum(m.rss for m in memories)+parent_memory.rss)/2**20
                private = (sum(getattr(m,'private',m.vms) for m in memories)+getattr(parent_memory,'private',parent_memory.vms))/2**20
                available = psutil.virtual_memory().available/2**20
                samples.append((elapsed, rss, private, available))
                violation = rss > 3072 or available < 2048
                if violation and violation_since is None: violation_since = time.perf_counter()
                if not violation: violation_since = None
                if violation_since is not None and time.perf_counter()-violation_since >= 5:
                    stopped = 'resource_blocked'
            except psutil.NoSuchProcess:
                break
            except SupervisionFailure as exc:
                stopped='runtime_blocked';logging.error('Supervision failed: %s',exc)
            if elapsed >= 600 or consumed+elapsed >= 10800: stopped = 'budget_blocked'
            if stopped:
                stop_tree(process,known,grace=2)
                break
            time.sleep(.2)
        child.wait()
    wall = time.perf_counter()-started
    resource = dict(status=stopped or ('complete' if child.returncode==0 else 'runtime_blocked'),
        worker_wall_seconds=wall, peak_combined_rss_mib=max((s[1] for s in samples), default=0),
        peak_combined_private_mib=max((s[2] for s in samples), default=0),
        minimum_available_mib=min((s[3] for s in samples), default=0), poll_seconds=.2,
        sustained_violation_seconds=5, exit_code=child.returncode)
    save_json(resource_path, resource)
    entry.update(resource); save_json(ledger_path, ledger)
    if resource['status'] != 'complete':
        save_json(OUT/'run_state.json', dict(status=resource['status'], blocked_fit=prefix.name,
            reason='10min/fit or3h cumulative' if stopped=='budget_blocked' else 'Memory threshold prolonged5s' if stopped else 'Worker runtime failure; inspect log',
            main_fits_started=len(ledger), full_oof_valid=False, protocol_sha256=sha256(PROTOCOL)))
        raise RuntimeError(f"{resource['status']}: {prefix.name}; không tính partial score")
    result = verify_fit(prefix, sha256(PROTOCOL))
    logging.info('Completed %s fit_seconds=%.1f trees=%d', prefix.name, result['training_seconds'], result['tree_count'])
    if len(ledger) == 1:
        save_json(OUT/'resource_probe.json', dict(actual_inner_fit_reused=True, fit_id=prefix.name,
            protocol_sha256=sha256(PROTOCOL), compatibility_passed=True, resource_usage=resource,
            best_iteration_index=result['best_iteration_index'], converged=result['converged'], no_outer_labels=True))
    return dict(result, resource_usage=resource)


def run_cv(protocol):
    memory_check()
    train, test, sample = load_data(); del test, sample
    frame = train[protocol['features'][:24]]
    ids, y = train.id.to_numpy(), train.is_fraud.to_numpy(dtype='uint8')
    del train; gc.collect()
    folder = OUT/'checkpoints'; folder.mkdir(exist_ok=True)
    for seed in [42, 2026]:
        splits, _, _ = old.reference_s2(seed)
        if {k:index_hash(v) for k,v in splits.items()} != protocol['saved_split_hashes'][str(seed)]:
            raise ValueError('Saved split mismatch')
        for fold in [1, 2, 3]:
            checkpoint = folder/f'seed{seed}_fold{fold}.json'
            if checkpoint.exists():
                row = read(checkpoint)
                if row['protocol_sha256'] != sha256(PROTOCOL): raise ValueError('Fold protocol mismatch')
                for fit in row['fits']:
                    verify_fit(OUT/'fits'/fit, sha256(PROTOCOL))
                if sha256(row['prediction_path']) != row['prediction_sha256']: raise ValueError('Fold prediction changed')
                logging.info('Reuse completed outer fold %s/%s', seed, fold); continue
            save_json(OUT/'run_state.json', dict(status='running', seed=seed, fold=fold, phase='inner', protocol_sha256=sha256(PROTOCOL)))
            imeta = phase_cache(frame, y, splits, seed, fold, 'inner', protocol)
            candidates = [execute_fit(imeta, seed, fold, 'inner', depth, 6000, protocol) for depth in [2, 4]]
            chosen = select_inner(candidates)
            save_json(folder/f'seed{seed}_fold{fold}_selection.json', dict(chosen, protocol_sha256=sha256(PROTOCOL), candidates=candidates))
            ometa = phase_cache(frame, y, splits, seed, fold, 'outer', protocol)
            outer = execute_fit(ometa, seed, fold, 'refit', chosen['depth'], chosen['rounds'], protocol)
            prefix = OUT/'fits'/f'seed{seed}_fold{fold}_refit_depth{chosen["depth"]}'
            prediction_path = Path(str(prefix)+'_prediction.npy')
            prediction = np.load(prediction_path)
            # V targets chỉ đọc để chấm sau worker đã lưu predictions và kết thúc.
            vi = splits[f'outer_valid_{fold}']
            scores = metrics(y[vi], prediction)
            row = dict(seed=seed, fold=fold, **chosen, **scores, training_auc=outer['training_auc'],
                train_validation_auc_gap=outer['training_auc']-scores['roc_auc'],
                prediction_path=str(prediction_path), prediction_sha256=sha256(prediction_path),
                protocol_sha256=sha256(PROTOCOL), split_hashes={k:index_hash(v) for k,v in splits.items() if k.endswith(f'_{fold}')},
                encoding=[imeta,ometa], convergence_valid=True, tree_count=outer['tree_count'],
                fits=[f'seed{seed}_fold{fold}_inner_depth2', f'seed{seed}_fold{fold}_inner_depth4', prefix.name])
            save_json(checkpoint, row)
            logging.info('Outer %s/%s depth=%d rounds=%d AUC=%.8f AP=%.6f', seed, fold, chosen['depth'], chosen['rounds'], scores['roc_auc'], scores['average_precision'])
            gc.collect()
        rows = [read(folder/f'seed{seed}_fold{f}.json') for f in [1,2,3]]
        prediction = np.full(len(y), np.nan); assignment = np.zeros(len(y),dtype='uint8')
        for row in rows:
            idx=splits[f'outer_valid_{row["fold"]}']; prediction[idx]=np.load(row['prediction_path']); assignment[idx]=row['fold']
        oof = pd.DataFrame(dict(row_index=np.arange(len(y)),id=ids,fold=assignment,y_true=y,prediction=prediction))
        old.validate_alignment(oof,pd.DataFrame(dict(id=ids,is_fraud=y)),splits,rows)
        path=OUT/f'oof_catboost_seed{seed}.csv'
        if path.exists():
            np.testing.assert_allclose(pd.read_csv(path).prediction,prediction,rtol=0,atol=1e-15)
        else:oof.to_csv(path,index=False)
    save_json(OUT/'run_state.json',dict(status='cv_complete',full_oof_valid=True,main_fits_started=len(read(OUT/'fit_ledger.json')),protocol_sha256=sha256(PROTOCOL)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--preflight-only',action='store_true');group.add_argument('--run',action='store_true')
    group.add_argument('--validate-only',action='store_true');group.add_argument('--report-only',action='store_true')
    args=parser.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',
        handlers=[logging.FileHandler(OUT/'run_log.txt',encoding='utf-8'),logging.StreamHandler()])
    if args.report_only or args.validate_only:
        from src.catboost_digit_te_reporting import report, validate
        if args.validate_only:print(validate())
        else:report()
        return
    if args.run:
        started=time.perf_counter()
        while True:
            try:supervision_health();break
            except SupervisionFailure:
                if time.perf_counter()-started>10:raise
                time.sleep(.1)
    pre=preflight();test_before_training();protocol=freeze(pre)
    if args.preflight_only:
        ledger=read(OUT/'fit_ledger.json')
        save_json(OUT/'run_state.json',dict(status='preflight_complete_protocol_locked',protocol_sha256=sha256(PROTOCOL),main_fits_started=len(ledger),completed_main_fits=sum(r['status']=='complete' for r in ledger)))
        return
    run_cv(protocol)
    from src.catboost_digit_te_reporting import evaluate, report
    evaluate();report();preserve()


if __name__=='__main__':
    try:main()
    except Exception as exc:
        logging.exception('Experiment12 stopped safely')
        state=read(OUT/'run_state.json') if (OUT/'run_state.json').exists() else {}
        if state.get('status') not in ['budget_blocked','resource_blocked','runtime_blocked']:
            state.update(status='resource_blocked' if isinstance(exc,MemoryError) else 'budget_blocked' if isinstance(exc,TimeoutError) else
                'cap_hit_inconclusive' if 'cap_hit_inconclusive' in str(exc) else 'methodologically_invalid', error=f'{type(exc).__name__}: {exc}')
            save_json(OUT/'run_state.json',state)
        sys.exit(2)
