"""M21.5 pure frozen blending, provenance checks and atomic chunk checkpoints. No fitting."""
import os,json,tempfile,importlib.metadata as metadata
from pathlib import Path
import numpy as np,pandas as pd
from contextlib import contextmanager,ExitStack
from scipy.special import expit
from src.common import ROOT,sha256
from src.self_generated_ensemble import RECIPES,recipe_hash,blend
from src.public_methods_math import EPS,index_hash
from src.b3_full_inference import validate_submission,prediction_stats

E21=ROOT/'results/evaluations/experiment21_self_generated_ensemble'
RECIPE_SHA='b71cf019bf9e8078779b7d5a63ed8f777b718a5490c160f849f5610a2481e271'
E21_SHA='b977ea1007be567dcc0796951325915c4e5e07cdbac464fe1f1e5f8c816fe50c'
CHUNK_KEYS=['id','gb_glm_margin','gb_raw_correction','gb_probability','b3_probability','r21_probability']


@contextmanager
def no_fitting():
    """Block training/scaler/vocabulary/target-map fitting in every milestone worker."""
    from unittest.mock import patch
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler,OneHotEncoder
    from lightgbm import LGBMClassifier
    from src.plain_joint_glm import SparseDesign,WideEncoder
    from src.glm_initialized_lightgbm import Design
    from src.digit_key_target_encoder import RiskMapping
    def forbidden(*args,**kwargs):raise RuntimeError('M21.5 forbids estimator/preprocessing/encoder fitting')
    with ExitStack() as stack:
        for cls,name in [(LogisticRegression,'fit'),(StandardScaler,'fit'),(OneHotEncoder,'fit'),(LGBMClassifier,'fit'),(SparseDesign,'fit'),(WideEncoder,'fit_keys'),(Design,'fit'),(RiskMapping,'fit')]:stack.enter_context(patch.object(cls,name,forbidden))
        yield


def read(path):return json.loads(Path(path).read_text(encoding='utf8'))


def production_blend(gb,b3):
    if EPS!=1e-6 or RECIPES['R21-01']!={'GB':.75,'B3':.25} or recipe_hash(RECIPES['R21-01'])!=RECIPE_SHA:raise ValueError('Frozen E21 recipe identity changed')
    return blend({'GB':gb,'B3':b3},RECIPES['R21-01'])


def canonical_prediction(frame,ids):
    validate_submission(frame,ids)
    return frame.is_fraud.to_numpy(np.float64)


def atomic_npz(path,arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);fd,name=tempfile.mkstemp(dir=path.parent,suffix='.tmp')
    try:
        with os.fdopen(fd,'wb') as stream:np.savez(stream,**arrays);stream.flush();os.fsync(stream.fileno())
        os.replace(name,path)
    finally:
        if Path(name).exists():Path(name).unlink()


def chunk_identity(protocol_sha,start,stop,ids):
    return dict(protocol_sha256=protocol_sha,start=int(start),stop=int(stop),rows=stop-start,ids_sha256=index_hash(ids),recipe_sha256=RECIPE_SHA)


def validate_chunk(folder,key,ids):
    m=read(folder/'complete.json')
    if not m['complete'] or m['key']!=key or sha256(folder/'predictions.npz')!=m['chunk_sha256']:raise ValueError('Stale/corrupt chunk checkpoint')
    with np.load(folder/'predictions.npz',allow_pickle=False) as values:
        if set(values.files)!=set(CHUNK_KEYS):raise ValueError('Chunk column schema mismatch')
        np.testing.assert_array_equal(values['id'],ids)
        if any(values[k].shape!=(len(ids),) or not np.isfinite(values[k]).all() for k in CHUNK_KEYS):raise ValueError('Incomplete/nonfinite chunk')
        for name in ['gb_probability','b3_probability','r21_probability']:
            if not ((values[name]>=0)&(values[name]<=1)).all():raise ValueError('Invalid chunk probability')
        np.testing.assert_allclose(expit(values['gb_glm_margin']+values['gb_raw_correction']),values['gb_probability'],rtol=0,atol=1e-12)
        np.testing.assert_array_equal(production_blend(values['gb_probability'],values['b3_probability']),values['r21_probability'])
    return m


def verify_e21(check=lambda:None):
    p=read(E21/'frozen_protocol.json');s=read(E21/'candidate_selection.json')
    assert sha256(E21/'frozen_protocol.json')==s['protocol_sha256']==E21_SHA
    assert s['primary']['recipe_id']=='R21-01' and s['primary']['recipe_sha256']==RECIPE_SHA
    assert read(E21/'frozen_ensemble_recipes.json')['R21-01']==RECIPES['R21-01']==s['primary']['weights']
    assert p['clip_epsilon']==EPS==1e-6 and recipe_hash(s['primary']['weights'])==RECIPE_SHA
    assert read(E21/'final_validation.json')['passed'] and read(E21/'artifact_integrity.json')['passed']
    for n,h in read(E21/'artifact_manifest.json').items():check();assert sha256(ROOT/n)==h,n
    ledger=read(E21/'fit_ledger.json');sources={}
    for seed in [42,2026]:
        sources[str(seed)]={}
        for kind in ['audit','evaluate']:
            rows=[r for r in ledger if r['kind']==kind and r['seed']==seed and r['status']=='complete'];assert len(rows)==1
            folder=ROOT/rows[0]['folder'];m=read(folder/'complete.json');assert sha256(folder/'complete.json')==rows[0]['checkpoint_sha256'] and m['protocol_sha256']==E21_SHA
            sources[str(seed)][kind]=str(folder.relative_to(ROOT))
    return dict(passed=True,protocol_sha256=E21_SHA,recipe_sha256=RECIPE_SHA,weights=s['primary']['weights'],epsilon=EPS,OOF_sources=sources,new_selection_performed=False)


def audit_bundle(label,check=lambda:None):
    parent=ROOT/'results/evaluations'/('milestone20_5_g5_boost_full_refit' if label=='GB' else 'milestone18_5_b3_full_refit')
    top=read(parent/'model_bundle_manifest.json');folder=ROOT/top['path'];manifest=folder/'model_bundle_manifest.json';m=read(manifest)
    assert top['sha256']==sha256(manifest) and m['complete'] and m['self_trained'] and m['train_rows']==699960
    assert m['selected_rounds']==(279 if label=='GB' else 1110)
    for n,h in m['files'].items():check();assert sha256(folder/n)==h,(label,n)
    p=read(folder/'frozen_protocol.json');assert sha256(folder/'frozen_protocol.json')==m['protocol_sha256']
    for n,v in p['versions'].items():assert metadata.version(n)==v,(label,n)
    for n,h in p['sources'].items():check();assert sha256(ROOT/n)==h,(label,n)
    for n in ['train','test','sample_submission']:
        path=f'data/raw/{n}.csv';assert sha256(ROOT/path)==p['inputs'][path]
    from src.glm_initialized_lightgbm import FEATURES
    assert m['features']==FEATURES and len(FEATURES)==42
    for kind in ['glm','booster']:
        stage=ROOT/m[kind+'_checkpoint'];c=read(stage/'complete.json');assert sha256(stage/'complete.json')==m[kind+'_checkpoint_sha256'] and c['scope']=='full' and c['train_rows']==699960 and c['converged']
        for n,h in c['files'].items():check();assert sha256(stage/n)==h,(label,kind,n)
        if kind=='booster':assert c['model_info']['tree_count']==m['selected_rounds'] and not c['eval_set_used']
    assert read(parent/'inference_parity.json')['passed'] and read(parent/'artifact_integrity.json')['passed']
    if label=='GB':
        assert p['g5']['smoothing']==50 and p['g5']['C']==.01 and p['g5']['joint'] and p['g5']['log1p']
        assert sha256(folder/'feature_registry.csv')==sha256(ROOT/'results/evaluations/experiment20_plain_joint_glm/feature_registry.csv')
    csv_name='submission_g5_joint_glm_boost.csv' if label=='GB' else 'submission_b3_glm_boost.csv';csv=ROOT/'results/submissions'/csv_name
    persisted=dict(eligible=False,reason=None)
    try:
        provenance_path=csv.with_name(csv.stem+'_manifest.json');provenance=read(provenance_path)
        assert provenance['self_generated'] and provenance['rows']==299984 and provenance['model_bundle_sha256']==sha256(manifest)
        assert sha256(csv)==provenance['submission_sha256']
        if label=='B3':assert sha256(csv)=='616338b1ed7d329c0e8483c4cb6b1a214bb995e6a52020572d1742e313000651'
        assert provenance['input_test_sha256']==sha256(ROOT/'data/raw/test.csv') and provenance['training_data_sha256']==sha256(ROOT/'data/raw/train.csv')
        rows=[r for r in read(parent/'fit_ledger.json') if r['kind']=='infer' and r['status']=='complete'];assert len(rows)==1
        source=ROOT/rows[0]['folder'];c=read(source/'complete.json');assert sha256(source/'complete.json')==rows[0]['checkpoint_sha256'] and c['bundle_sha256']==sha256(manifest)
        for n,h in c['files'].items():check();assert sha256(source/n)==h
        ids=pd.read_csv(ROOT/'data/raw/test.csv',usecols=['id']).id.to_numpy();frame=pd.read_csv(csv,float_precision='round_trip');pred=canonical_prediction(frame,ids)
        np.testing.assert_array_equal(np.load(source/'ids.npy'),ids);np.testing.assert_array_equal(np.load(source/'prediction.npy'),pred)
        if label=='GB':np.testing.assert_array_equal(expit(np.load(source/'glm_margin.npy')+np.load(source/'correction_margin.npy')),pred)
        persisted=dict(eligible=True,csv=str(csv.relative_to(ROOT)),csv_sha256=sha256(csv),submission_manifest=str(provenance_path.relative_to(ROOT)),submission_manifest_sha256=sha256(provenance_path),folder=str(source.relative_to(ROOT)),checkpoint_sha256=sha256(source/'complete.json'),historical_full_vector_parity=read(parent/'inference_parity.json'),source_self_generated=True)
    except (AssertionError,KeyError,ValueError,FileNotFoundError) as exc:persisted=dict(eligible=False,reason=repr(exc),fallback='Inference from unchanged existing full-data bundle only; no fitting')
    return dict(label=label,passed=True,bundle=str(folder.relative_to(ROOT)),bundle_manifest_sha256=sha256(manifest),selected_rounds=m['selected_rounds'],train_rows=699960,versions=p['versions'],files=m['files'],source_protocol_sha256=m['protocol_sha256'],full_glm_checkpoint=m['glm_checkpoint'],full_booster_checkpoint=m['booster_checkpoint'],inference_entrypoint=m['inference_entrypoint'],persisted=persisted,estimator_fits=0)
