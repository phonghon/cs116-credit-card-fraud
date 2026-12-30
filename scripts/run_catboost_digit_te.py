"""Experiment12: preflight chỉ đọc; dừng trước freeze/CV khi thiếu CatBoost.

Main CV chưa triển khai: dependency phải được xác minh bằng API smoke tests
trước khi khóa protocol. Script này không fit model hoặc tự cài package.
"""
import argparse
import gc
import importlib
import importlib.metadata as metadata
import json
import logging
import platform
import sys
from pathlib import Path
from time import perf_counter

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import ROOT, load_config, load_data, check_raw_schema, sha256, save_json
from src.digit_key_target_encoder import FEATURE_NAMES, SOURCE_COLUMNS, KEY_TYPES, SMOOTHING, ENCODER_SEED, index_hash
from scripts import run_cv as cv
from scripts.run_stage4a2 import reference_s2
from src.cv_analysis import summarize
import numpy as np
import pandas as pd
import nbformat

OUT = ROOT / 'results/evaluations/experiment12_catboost'
CATS = ['merchant_category', 'card_type', 'auth_method', 'channel', 'device_type']
P10 = ROOT / 'configs/experiment10_digit_te_protocol.json'
E10 = ROOT / 'results/evaluations/experiment10_digit_te'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def verify_hashes(manifest):
    for name, expected in manifest.items():
        path = ROOT / name
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f'Input bị thay đổi/mất: {name}')
    return len(manifest)


def validate_alignment(oof, truth, splits, records):
    if not oof.id.is_unique or not truth.id.is_unique:
        raise ValueError('Duplicated IDs')
    if not np.array_equal(oof.id.to_numpy(), truth.id.to_numpy()):
        raise ValueError('ID/row order không đúng train')
    return cv.validate_oof(oof, truth.is_fraud.to_numpy(), splits, records)


def dependency_check():
    info = dict(python_executable=sys.executable, python=sys.version,
                platform=platform.platform(), machine=platform.machine(),
                versions={p: metadata.version(p) for p in ['numpy', 'pandas', 'lightgbm', 'scikit-learn', 'psutil']})
    try:
        module = importlib.import_module('catboost')
    except ImportError as exc:
        info.update(status='dependency_blocked', imported=False,
                    error=f'{type(exc).__name__}: {exc}', runtime_compatibility_verified=False)
    else:
        # Import một mình không đủ để tuyên bố CPU/Pool/save-load tương thích.
        info.update(status='dependency_imported_api_verification_pending', imported=True,
                    version=module.__version__, runtime_compatibility_verified=False)
    info['checks_not_run'] = ['CatBoostClassifier initialization', 'native categorical Pool',
        'CPU2 fitting/prediction', 'early stopping', 'save/load probability parity']
    return info


def audit_inputs():
    config = load_config()
    p10 = read(P10)
    used = read(E10 / 'experiment_config.json')
    if sha256(P10) != used['protocol_sha256']:
        raise ValueError('Exp10 protocol hash khác')
    verify_hashes(used['source_sha256'])
    counts = {}
    for name in ['experiment10_digit_te', 'experiment11']:
        counts[name] = verify_hashes(read(ROOT / f'results/evaluations/{name}/artifact_manifest.json'))
    if SOURCE_COLUMNS != p10['source_columns'] or KEY_TYPES != p10['key_types'] or FEATURE_NAMES != p10['new_features']:
        raise ValueError('Encoder schema khác Exp10')
    if SMOOTHING != 20 or ENCODER_SEED != 731:
        raise ValueError('Encoder m/seed khác')
    summary = read(E10 / 'experiment_summary.json')
    if not read(E10 / 'test_results.json')['passed']:
        raise ValueError('Exp10 tests chưa đạt')
    if sha256(ROOT / 'data/raw/train.csv') != used['raw_sha256']:
        raise ValueError('Training data khác Exp10')
    train, test, sample = load_data()
    original = check_raw_schema(train, test, sample, config)
    if original != p10['original_features'] or len(original) != 24 or len(train) != 699960 or len(test) != 299984:
        raise ValueError('Raw feature/row schema khác')
    if int(train.is_fraud.sum()) != 11689 or np.intersect1d(train.id, test.id).size:
        raise ValueError('Target count hoặc train/test IDs không hợp lệ')
    if train[original].select_dtypes('category').columns.tolist() != CATS:
        raise ValueError('Native category columns khác')
    schema = dict(original_features=original, encoded_features=FEATURE_NAMES, features=original + FEATURE_NAMES,
        original_dtypes={c: str(train[c].dtype) for c in original}, native_categorical_columns=CATS,
        numeric_te_dtype='float64', key_dtype='int64', categorical_values={c: sorted(train[c].astype(str).unique().tolist()) for c in CATS},
        planned_catboost_adapter='Giữ raw string labels của 5 categorical columns, không dùng LightGBM numeric category codes; chưa test CatBoost API',
        original_numeric_boolean_values='Không scale/impute/rebin/đổi semantics')
    save_json(OUT / 'feature_schema.json', schema)
    truth = train[['id', 'is_fraud']].copy()
    del train, test, sample
    gc.collect()
    verified, split_hashes, fold_evidence = {}, {}, []
    for seed in [42, 2026]:
        splits, s2records, s2oof = reference_s2(seed)
        cv.validate_splits(splits, truth.is_fraud.to_numpy())
        hashes = {k: index_hash(v) for k, v in splits.items()}
        if hashes != p10['split_hashes'][str(seed)]:
            raise ValueError('Saved splits khác Exp10')
        path = E10 / f'oof_digit_te_seed{seed}.csv'
        oof = pd.read_csv(path)
        rows = read(E10 / f'fold_results_digit_te_seed{seed}.json')
        validate_alignment(oof, truth, splits, rows)
        validate_alignment(s2oof, truth, splits, s2records)
        if not np.array_equal(oof[['row_index', 'id', 'fold', 'y_true']], s2oof[['row_index', 'id', 'fold', 'y_true']]):
            raise ValueError('A1/S2 split provenance khác')
        actual = summarize(rows, oof)
        for metric in ['mean_cv_auc', 'std_cv_auc', 'pooled_oof_auc', 'mean_ap', 'pooled_oof_ap']:
            if abs(actual[metric] - summary['seeds'][str(seed)]['A1'][metric]) > 1e-12:
                raise ValueError(f'Metric recomputation khác: {seed}/{metric}')
        for row in rows:
            fold = row['fold']
            for phase in ['inner', 'outer']:
                if row[f'{phase}_schema']['features'] != schema['features']:
                    raise ValueError('Saved A1 feature order khác')
                if list(row[f'{phase}_schema']['categories']) != CATS:
                    raise ValueError('Saved A1 category schema khác')
            for entry in row['digit_integrity_files']:
                proof = read(entry['path'])
                if sha256(entry['path']) != entry['sha256'] or proof['protocol_sha256'] != sha256(P10):
                    raise ValueError('Encoding proof hash khác')
                phase = proof['phase']
                ti, vi = (splits[f'{phase}_{key}_{fold}'] for key in ['train', 'valid'])
                if proof['training_index_sha256'] != index_hash(ti) or proof['validation_index_sha256'] != index_hash(vi):
                    raise ValueError('Encoder population sai')
                if not proof['encoded_once'] or not proof['self_label_excluded'] or proof['validation_labels_available_to_encoder']:
                    raise ValueError('Encoder leakage proof sai')
                if sha256(proof['encoding_fold_assignment_path']) != proof['encoding_fold_assignment_sha256']:
                    raise ValueError('Encoding assignment checksum sai')
                assigned = np.load(proof['encoding_fold_assignment_path'])
                if len(assigned) != len(ti) or not np.isin(assigned, [1, 2, 3, 4, 5]).all():
                    raise ValueError('Encoding assignment sai')
                for part in proof['encoder_folds']:
                    fit, hold = ti[assigned != part['encoding_fold']], ti[assigned == part['encoding_fold']]
                    if part['fit_global_index_sha256'] != index_hash(fit) or part['held_out_global_index_sha256'] != index_hash(hold):
                        raise ValueError('Encoder complement/holdout sai')
                    if abs(part['prior'] - truth.is_fraud.to_numpy()[fit].mean()) > 1e-15:
                        raise ValueError('Prior scope sai')
            prediction = E10 / f'folds/digit_te_seed{seed}_{fold}.npy'
            if sha256(prediction) != row['prediction_sha256']:
                raise ValueError('Saved prediction checksum khác')
            np.testing.assert_allclose(np.load(prediction), oof.prediction.to_numpy()[splits[f'outer_valid_{fold}']], rtol=0, atol=1e-15)
            fold_evidence.append(dict(seed=seed, fold=fold, roc_auc=row['roc_auc'], average_precision=row['average_precision'],
                inner_train_hash=hashes[f'inner_train_{fold}'], inner_valid_hash=hashes[f'inner_valid_{fold}']))
        verified[str(seed)] = dict(actual, rows=len(oof), id_alignment=True, target_alignment=True, outer_folds_verified=True,
            inner_partitions_verified=True, encoding_assignments_verified=True, oof_sha256=sha256(path))
        split_hashes[str(seed)] = hashes
        del oof, s2oof
        gc.collect()
    notebooks = {}
    for name in ['10_digit_key_target_encoding.ipynb', '11_final_digit_te_candidate.ipynb']:
        nb = nbformat.read(ROOT / 'notebooks' / name, as_version=4)
        nbformat.validate(nb)
        codes = [c for c in nb.cells if c.cell_type == 'code']
        if any(o.output_type == 'error' for c in codes for o in c.outputs):
            raise ValueError('Prior notebook có error output')
        notebooks[name] = dict(sha256=sha256(ROOT / 'notebooks' / name), code_cells=len(codes), error_outputs=0)
    inputs = {f'data/raw/{name}.csv': sha256(ROOT / f'data/raw/{name}.csv') for name in ['train', 'test', 'sample_submission']}
    inputs.update(used['source_sha256'])
    inputs.update({p: h for p, h in read(OUT / 'prior_project_snapshot.json').items()
                   if p.startswith(('configs/', 'results/models/', 'results/submissions/', 'results/research/public_pipeline_gap_audit/', 'results/evaluations/experiment10_digit_te/', 'results/evaluations/experiment11/'))})
    save_json(OUT / 'input_manifest.json', inputs)
    return dict(valid=True, a1_verified=verified, saved_split_hashes=split_hashes, folds=fold_evidence,
        schema_sha256=sha256(OUT / 'feature_schema.json'), encoder_source_sha256=sha256(ROOT / 'src/digit_key_target_encoder.py'),
        encoder_training_source_sha256=sha256(ROOT / 'src/digit_key_training.py'), prior_manifests_verified=counts, notebooks=notebooks,
        experiment10_protocol_sha256=sha256(P10), key_rules=p10['key_rules'], encoding=p10['encoding'],
        new_splits_created=False, a1_retrained=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight-only', action='store_true', required=True,
                        help='Audit inputs/dependency, không train; dependency blocker trả exit code 2')
    parser.parse_args()
    load_config()
    if not (OUT / 'prior_project_snapshot.json').exists():
        raise FileNotFoundError('Cần preservation snapshot trước khi tạo artifacts')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
        handlers=[logging.FileHandler(OUT / 'run_log.txt', encoding='utf-8'), logging.StreamHandler()])
    started = perf_counter()
    with cv.MemorySample() as memory:
        logging.info('Audit saved inputs; không fit A1/CatBoost')
        pre = audit_inputs()
        dependency = dependency_check()
        save_json(OUT / 'dependency_verification.json', dependency)
    pre.update(dependency=dependency, training_ready=False, resources=memory.result)
    save_json(OUT / 'preflight.json', pre)
    status = dependency['status']
    state = dict(status=status, phase='dependency_verification', protocol_frozen=False,
        main_cv_implemented=False, main_catboost_fits=0, smoke_fits=0, a1_fits=0,
        outer_scores_observed=False, blend_computed=False, bootstrap_executed=False,
        confirmation_executed=False, reason=dependency.get('error', 'API smoke tests và main runner chưa triển khai'))
    save_json(OUT / 'run_state.json', state)
    save_json(OUT / 'resource_usage.json', dict(preflight_wall_seconds=perf_counter()-started,
        training_seconds=0, main_fits=0, smoke_fits=0, **memory.result))
    save_json(OUT / 'resource_probe.json', dict(status='not_run_dependency_blocked' if not dependency['imported'] else 'not_run_api_verification_pending',
        reason=state['reason'], model_fits=0, available_mib=cv.resources()['available_mib']))
    logging.warning('Dừng trước protocol freeze/main CV: %s', status)
    return 2


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        save_json(OUT / 'run_state.json', dict(status='methodologically_invalid', error=f'{type(exc).__name__}: {exc}', main_catboost_fits=0))
        raise
