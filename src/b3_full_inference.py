"""M18.5 immutable bundle inference. No estimator fitting or test-derived statistics."""
import json
from pathlib import Path
import joblib,numpy as np,pandas as pd,lightgbm as lgb
from src.common import sha256
from src.glm_initialized_lightgbm import FEATURES,probability,te_logit,distribution
from src.per_value_hierarchical_te import ORIGINAL,CATEGORICAL,validate_frame


def select_rounds(results,cap=6000):
    if len(results)!=5 or {r['fold'] for r in results}!={1,2,3,4,5}:raise ValueError('Exactly five distinct calibration folds required')
    if not all(r['converged'] and r['glm_converged'] and not r['cap_limited'] for r in results):raise ValueError('Calibration inconclusive')
    values=[int(r['best_iteration']) for r in results]
    if not all(1<=n<=cap for n in values):raise ValueError('Round count outside frozen cap')
    # Five integral values have an integral median; no scaling/truncation ambiguity.
    return dict(rule='Integer median of all five, no scaling; odd5 guarantees integer median',best_iterations=values,selected_rounds=sorted(values)[2],cap=cap,calibration_is_independent_evaluation=False)


def fixed_r18(a1,b3):
    a,b=np.asarray(a1),np.asarray(b3)
    if a.shape!=b.shape:raise ValueError('Unaligned A1/B3 probabilities')
    return probability(.5*te_logit(a)+.5*te_logit(b))


def validate_submission(frame,ids):
    if frame.columns.tolist()!=['id','is_fraud']:raise ValueError('Submission must have exactly id,is_fraud')
    ids=np.asarray(ids)
    if len(frame)!=len(ids) or not frame.id.is_unique or frame.id.isna().any():raise ValueError('ID count/uniqueness/missing failure')
    np.testing.assert_array_equal(frame.id.to_numpy(),ids,err_msg='Test ID order mismatch')
    p=frame.is_fraud.to_numpy(dtype=np.float64)
    if not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all():raise ValueError('Invalid probabilities')
    if np.unique(p).size<2:raise ValueError('Degenerate prediction vector')
    return dict(passed=True,rows=len(frame),columns=frame.columns.tolist(),ids_unique=True,ids_order_equal=True,finite=True,probability_range=True,no_index_column=True)


def prediction_stats(p):
    p=np.asarray(p);values,counts=np.unique(p,return_counts=True)
    return dict(distribution(p),unique_scores=len(values),tied_rows=int(counts[counts>1].sum()),maximum_tie_count=int(counts.max()),fraction_at_bounds=float(((p==0)|(p==1)).mean()),
        quantiles={str(q):float(np.quantile(p,q)) for q in [0,.001,.01,.25,.5,.75,.99,.999,1]})


class B3Bundle:
    def __init__(self,folder):
        self.folder=Path(folder);self.manifest=json.loads((self.folder/'model_bundle_manifest.json').read_text(encoding='utf8'))
        if not self.manifest['complete']:raise ValueError('Unsealed model bundle')
        for name,h in self.manifest['files'].items():
            if sha256(self.folder/name)!=h:raise ValueError(f'Corrupt bundle component: {name}')
        if (self.folder/'frozen_protocol.json').exists():
            import importlib.metadata as metadata
            from src.common import ROOT
            protocol=json.loads((self.folder/'frozen_protocol.json').read_text(encoding='utf8'))
            for name,version in protocol['versions'].items():
                if metadata.version(name)!=version:raise ValueError('Bundle dependency version mismatch: '+name)
            for name,h in protocol['sources'].items():
                if name.startswith('src/') and sha256(ROOT/name)!=h:raise ValueError('Bundle project source mismatch: '+name)
        self.encoder=joblib.load(self.folder/'encoder.joblib');self.design,self.glm=joblib.load(self.folder/'glm.joblib');self.booster=lgb.Booster(model_file=str(self.folder/'booster.txt'))
        self.rounds=self.manifest['selected_rounds']
        if self.booster.num_trees()!=self.rounds or self.booster.feature_name()!=FEATURES:raise ValueError('Wrong booster/schema/rounds')
        if self.design.arm!='B2' or self.encoder.variant!='C0':raise ValueError('Wrong frozen representation')
    def predict(self,raw):
        validate_frame(raw);tree=self.encoder.transform(raw);gx=tree.copy(deep=False)
        for c in CATEGORICAL:gx[c]=raw[c].to_numpy()
        z=self.glm.decision_function(self.design.transform(gx));d=self.booster.predict(tree,raw_score=True,num_iteration=self.rounds,num_threads=2);final=z+d;p=probability(final)
        return dict(glm_margin=z,correction_margin=d,final_margin=final,prediction=p)


def predict_csv(bundle_path,input_csv,chunksize=50000):
    bundle=B3Bundle(bundle_path);parts={k:[] for k in ['id','glm_margin','correction_margin','final_margin','prediction']}
    for chunk in pd.read_csv(input_csv,chunksize=chunksize):
        if chunk.columns.tolist()!=['id']+ORIGINAL:raise ValueError('Test schema mismatch/no target permitted')
        result=bundle.predict(chunk[ORIGINAL]);parts['id'].append(chunk.id.to_numpy())
        for k,v in result.items():parts[k].append(v)
    return {k:np.concatenate(v) for k,v in parts.items()}
