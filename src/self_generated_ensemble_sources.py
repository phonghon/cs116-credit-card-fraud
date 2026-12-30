"""Read-only E21 discovery and checkpoint-to-canonical-OOF provenance verification."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.common import ROOT,sha256
from src.public_methods_math import align_oof,index_hash,verify_splits
from src.self_generated_ensemble import MODELS

BASE=ROOT/'results/evaluations'
DIRS={'A1':BASE/'experiment10_digit_te','CAT':BASE/'experiment12_catboost/resumed_20261115','TAB':BASE/'experiment13_tabm/full_cv','B3':BASE/'experiment18_glm_initialized_lightgbm','X1':BASE/'experiment19_xgboost_digit_te','G5':BASE/'experiment20_plain_joint_glm','GB':BASE/'experiment20_plain_joint_glm'}
CONFIGS={'A1':ROOT/'configs/experiment10_digit_te_protocol.json','CAT':ROOT/'configs/experiment12_catboost_protocol.json','TAB':ROOT/'configs/experiment13_tabm_protocol.json',**{m:DIRS[m]/'frozen_protocol.json' for m in ['B3','X1','G5','GB']}}
_HASHES={}


def read(p):return json.loads(Path(p).read_text(encoding='utf8'))


def checked(path,expected,check=lambda:None):
    path=Path(path);check();s=path.stat();key=(s.st_size,s.st_mtime_ns,expected)
    if _HASHES.get(str(path))!=key:
        assert sha256(path)==expected,str(path)
        assert (path.stat().st_size,path.stat().st_mtime_ns)==key[:2]
        _HASHES[str(path)]=key


def split_path(seed):
    if seed not in [42,2026]:raise ValueError('Only registered development seeds')
    return BASE/('stage2/cv_splits.npz' if seed==42 else 'stage3a/cv_splits_seed2026.npz')


def splits(seed):
    s=dict(np.load(split_path(seed)));verify_splits(s,read(CONFIGS['A1'])['split_hashes'][str(seed)],699960);return s


def manifest_hash(path,folder):
    entries=read(folder/'artifact_manifest.json');normalized={str((ROOT/n).resolve()):h for n,h in entries.items()}
    return normalized[str(Path(path).resolve())]


def discover():
    inventory=pd.read_csv(BASE/'experiment16_public_methods_audit/oof_inventory.csv');rows=[]
    for seed in [42,2026]:
        for model in MODELS:
            config=CONFIGS[model];row=dict(model_id=model,seed=seed,origin=str(DIRS[model].relative_to(ROOT)),config_path=str(config.relative_to(ROOT)),recipe_sha256=sha256(config),self_generated=True,expected_rows=699960,expected_outer_folds=3,eligible=False)
            try:
                if model in ['A1','CAT','TAB']:
                    old_id={'CAT':'CB','TAB':'D2'}.get(model,model);old=inventory[(inventory.model_id==old_id)&(inventory.split_seed==seed)];assert len(old)==1
                    path=ROOT/old.iloc[0].path;expected=old.iloc[0].source_artifact_sha256;assert old.iloc[0].provenance_status=='self_generated_oof_verified'
                else:
                    label={'G5':'G'}.get(model,model);matches=list(DIRS[model].glob(f'oof_{label}_seed{seed}.csv'));assert len(matches)==1;path=matches[0];expected=manifest_hash(path,DIRS[model])
                assert manifest_hash(path,DIRS[model])==expected
                checked(path,expected);row.update(path=str(path.relative_to(ROOT)),OOF_sha256=expected,status='discovered_pending_alignment_and_checkpoint_audit')
            except Exception as exc:row.update(status='ineligible_missing_provenance',reason=repr(exc))
            rows.append(row)
    return rows


def load_aligned(path,truth,split,seed):
    header=pd.read_csv(path,nrows=0).columns
    keep=[c for c in ['id','row_index','fold','y_true','prediction','split_seed','seed','arm','recipe','variant','learner_seed','protocol_sha256'] if c in header]
    return align_oof(pd.read_csv(path,usecols=keep,float_precision='round_trip'),truth,split,seed)


def completed_folder(model,seed,fold):
    name={'G5':'GLM_G5','GB':'GB_G5'}.get(model,model);fit_id=f'{name}_seed{seed}_fold{fold}_outer';rows=read(DIRS[model]/'fit_ledger.json')
    candidates=[r for r in rows if r.get('fit_id')==fit_id and r['status']=='complete'];assert len(candidates)==1,(model,seed,fold)
    r=candidates[0];folder=ROOT/r['folder'];m=read(folder/'complete.json')
    # Ledger hash keys evolved; authoritative manifest also binds complete marker.
    checked(folder/'complete.json',manifest_hash(folder/'complete.json',DIRS[model]))
    return folder,m


def population_proof(proof,ti,vi):
    assert proof['self_label_excluded'] and not proof['validation_labels_available_to_encoder']
    for names,expected in [(['training_index_sha256','training_hash'],index_hash(ti)),(['validation_index_sha256','validation_hash'],index_hash(vi))]:
        found=[proof[n] for n in names if n in proof]
        assert found and all(h==expected for h in found)


def audit_model(row,truth,split,check=lambda:None):
    model,seed=row['model_id'],row['seed'];path=ROOT/row['path'];checked(path,row['OOF_sha256'],check);frame=load_aligned(path,truth,split,seed);p=frame.prediction.to_numpy();proofs=[]
    if 'protocol_sha256' in frame:assert set(frame.protocol_sha256)=={row['recipe_sha256']}
    if model in ['G5','GB']:assert set(frame.recipe)=={'G5'}
    if model=='B3':assert set(frame.arm)=={'B3'}
    if model in ['X1','G5','GB']:
        stem='G' if model=='G5' else model;pr=read(DIRS[model]/f'oof_{stem}_seed{seed}_provenance.json')
        assert pr['OOF_sha256']==row['OOF_sha256'];assert pr.get('protocol',pr.get('protocol_sha256'))==row['recipe_sha256']
        assert pr.get('source_data',pr.get('data_sha256'))==sha256(ROOT/'data/raw/train.csv')
        assert pr.get('split_hashes',pr.get('splits'))==read(CONFIGS['A1'])['split_hashes'][str(seed)]
    if model in ['A1','CAT','TAB']:
        from scripts.run_public_methods_audit import fold_provenance
        if model!='TAB':
            old=dict(model_id='CB' if model=='CAT' else 'A1',split_seed=seed,source_experiment=row['origin']);proofs=fold_provenance(old,p,split)['folds']
        else:
            components=[]
            for learner in [42,2909]:
                check();source=DIRS[model]/f'oof_d2_learner{learner}_seed{seed}.csv';checked(source,manifest_hash(source,DIRS[model]),check);fr=load_aligned(source,truth,split,seed)
                assert set(fr.variant)=={'D2'} and set(fr.learner_seed)=={learner} and set(fr.protocol_sha256)=={row['recipe_sha256']}
                cp=fr.prediction.to_numpy();components.append(cp);proofs.extend(fold_provenance(dict(model_id=f'D2_{learner}',split_seed=seed,source_experiment=row['origin'],learner_seed=learner),cp,split)['folds'])
            error=float(np.max(np.abs(.5*components[0]+.5*components[1]-p)));assert error<=1e-12
            row['aggregation']='Arithmetic mean probabilities of learner42 + learner2909; NOT a logit blend';row['aggregation_error']=error
        for f in [1,2,3]:
            ti,vi=split[f'outer_train_{f}'],split[f'outer_valid_{f}'];check()
            if model=='A1':
                meta=read(DIRS[model]/f'folds/digit_te_seed{seed}_{f}.json');assert meta['config_id']=='A1' and meta['total_feature_count']==42 and meta['parameters']==read(CONFIGS[model])['parameters']
                item=next(x for x in meta['digit_integrity_files'] if 'outer_integrity' in x['path']);checked(Path(item['path']),item['sha256'],check);population_proof(read(item['path']),ti,vi)
            elif model=='CAT':population_proof(read(DIRS[model]/f'encoding/seed{seed}_fold{f}_outer_integrity.json'),ti,vi)
            else:
                for learner in [42,2909]:
                    m=read(DIRS[model]/f'fits/D2_split{seed}_fold{f}_learner{learner}_outer/complete.json');population_proof(read(ROOT/m['cache_path']/'audit.json'),ti,vi);assert m['protocol_sha256']==row['recipe_sha256'] and m['logical_features']==42
    else:
        for f in [1,2,3]:
            check();ti,vi=split[f'outer_train_{f}'],split[f'outer_valid_{f}'];folder,m=completed_folder(model,seed,f);job=read(folder/'job.json');checked(folder/'job.json',m['job_sha256'],check)
            assert m['protocol_sha256']==row['recipe_sha256'] and m['converged'] and m['phase']=='outer' and m['seed']==seed and m['fold']==f
            frozen=read(CONFIGS[model])
            if model=='G5':
                from src.plain_joint_glm import model_parameters
                assert m['arm']=='GLM' and m['recipe']=='G5' and m['parameters']==model_parameters('G5')
            else:assert m['arm']==model and m['parameters']==frozen['parameters' if model=='X1' else 'booster_parameters']
            assert not m['validation_labels_available'] and not m['outer_eval_set_used']
            for names,h in [(['training_hash','train_sha256','training_index_sha256'],index_hash(ti)),(['validation_hash','valid_sha256','validation_index_sha256'],index_hash(vi))]:assert any(m.get(n)==h for n in names)
            for n,h in m['files'].items():checked(folder/n,h,check)
            cache=ROOT/m['cache'];checked(cache/'complete.json',m['cache_sha256'],check);cache_manifest=read(cache/'complete.json');checked(cache/'integrity.json',cache_manifest['files']['integrity.json'],check);population_proof(read(cache/'integrity.json'),ti,vi)
            raw=np.load(folder/'prediction.npy',mmap_mode='r');error=float(np.max(np.abs(raw-p[vi])));assert error<=1e-12
            if model in ['B3','GB']:
                gmfolder=ROOT/job['glm_folder'];gm=read(gmfolder/'complete.json');checked(gmfolder/'complete.json',m['glm_checkpoint_sha256'],check);assert gm['converged'] and not gm['validation_labels_available'] and not gm['outer_eval_set_used']
                if model=='GB':assert m['recipe']=='G5' and gm['recipe']=='G5'
            proofs.append(dict(fold=f,checkpoint=str(folder.relative_to(ROOT)),checkpoint_sha256=sha256(folder/'complete.json'),train_sha256=index_hash(ti),valid_sha256=index_hash(vi),prediction_sha256=sha256(folder/'prediction.npy'),max_difference_vs_oof=error))
    row.update(eligible=True,status='self_generated_oof_verified',rows=len(frame),dtype=str(p.dtype),source_data_sha256=sha256(ROOT/'data/raw/train.csv'),split_hashes=read(CONFIGS['A1'])['split_hashes'][str(seed)],proofs=proofs,outer_validation_labels_used_in_fit=False)
    return row,p


def full_model_availability():
    result={m:dict(available=False,physical_models=2 if m=='TAB' else 1,reason='Only outer-fold models found; no verified full699960 bundle') for m in MODELS}
    for label,folder in [('B3',BASE/'milestone18_5_b3_full_refit/model_bundle'),('GB',BASE/'milestone20_5_g5_boost_full_refit/model_bundle')]:
        try:
            m=read(folder/'model_bundle_manifest.json');assert m['complete'] and m['self_trained'] and m['train_rows']==699960
            for n,h in m['files'].items():checked(folder/n,h)
            result[label]=dict(available=True,physical_models=0,bundle=str(folder.relative_to(ROOT)),bundle_sha256=sha256(folder/'model_bundle_manifest.json'),prediction_generated=False)
            if label=='GB':result['G5']=dict(result[label],standalone_component='wide_encoder + glm.joblib, omit correction')
        except Exception as exc:result[label]['reason']=repr(exc)
    try:
        folder=ROOT/'results/models/s2_digit_te_final';m=read(folder/'encoder_metadata.json');metric=read(BASE/'experiment11/final_training_metrics.json');assert m['n_labelled_rows']==699960 and m['smoothing']==20
        checked(folder/'model.joblib',metric['model_sha256']);checked(folder/'encoder.joblib',m['encoder_sha256']);checked(folder/'schema.json',metric['schema_sha256'])
        result['A1']=dict(available=True,physical_models=0,bundle=str(folder.relative_to(ROOT)),model_sha256=metric['model_sha256'],prediction_generated=False)
    except Exception as exc:result['A1']['reason']=repr(exc)
    return result
