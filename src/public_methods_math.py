"""Pure score diagnostics for E16. No estimator construction, fitting or external predictions."""
import hashlib
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score,average_precision_score

EPS=1e-6


def index_hash(a):return hashlib.sha256(np.asarray(a,dtype='<i8').tobytes()).hexdigest()


def verify_splits(splits,expected,n):
    assert set(splits)==set(expected),'Split keys mismatch'
    assert all(index_hash(splits[k])==expected[k] for k in splits),'Saved split hash mismatch'
    seen=np.zeros(n,dtype=np.uint8)
    for f in [1,2,3]:
        t,v=[splits[f'outer_{role}_{f}'] for role in ['train','valid']]
        assert len(np.unique(t))==len(t) and len(np.unique(v))==len(v)
        assert not np.intersect1d(t,v).size and len(t)+len(v)==n
        assert np.all((t>=0)&(t<n)) and np.all((v>=0)&(v<n));seen[v]+=1
        i,j=[splits[f'inner_{role}_{f}'] for role in ['train','valid']]
        assert not np.intersect1d(i,j).size
        np.testing.assert_array_equal(np.sort(np.concatenate([i,j])),np.sort(t))
    assert np.all(seen==1),'Invalid validation coverage'


def align_oof(frame,truth,splits,seed,model=None,learner=None):
    required={'id','fold','y_true','prediction'}
    assert required<=set(frame),'Missing OOF columns'
    assert frame.id.is_unique,'Duplicate OOF IDs'
    assert len(frame)==len(truth) and set(frame.id)==set(truth.id),'Missing/extra OOF IDs'
    aligned=frame.set_index('id').loc[truth.id].reset_index()
    np.testing.assert_array_equal(aligned.id,truth.id)
    np.testing.assert_array_equal(aligned.y_true,truth.is_fraud,err_msg='Target mismatch')
    if 'row_index' in aligned:np.testing.assert_array_equal(aligned.row_index,np.arange(len(truth)))
    if 'split_seed' in aligned:assert set(aligned.split_seed)=={seed}
    if 'seed' in aligned:assert set(aligned.seed)=={seed}
    if model is not None and 'model' in aligned:assert set(aligned.model)=={model}
    if learner is not None and 'learner_seed' in aligned:assert set(aligned.learner_seed)=={learner}
    p=aligned.prediction.to_numpy(dtype=np.float64)
    assert np.isfinite(p).all(),'Nonfinite/missing predictions'
    assert ((p>=0)&(p<=1)).all(),'Invalid probability'
    assert set(aligned.fold)=={1,2,3}
    for f in [1,2,3]:np.testing.assert_array_equal(np.flatnonzero(aligned.fold.to_numpy()==f),splits[f'outer_valid_{f}'],err_msg='Fold mismatch')
    return aligned


def metrics(y,p):return dict(roc_auc=float(roc_auc_score(y,p)),average_precision=float(average_precision_score(y,p)))


def logit(p,eps=EPS):
    q=np.clip(np.asarray(p,dtype=np.float64),eps,1-eps)
    return np.log(q)-np.log1p(-q)


def rank_unit(p):return (rankdata(np.asarray(p),method='average')-.5)/len(p)


def score_transform(p,space):
    if space=='probability':return np.asarray(p,dtype=np.float64)
    if space=='logit':return logit(p)
    if space=='rank':return rank_unit(p)
    if space=='rank_logit':return logit(rank_unit(p))
    raise ValueError(space)


def blend_transformed(vectors,weights,space):
    weights=np.asarray(weights,dtype=np.float64)
    assert len(weights)==len(vectors) and (weights>=0).all() and abs(weights.sum()-1)<1e-12
    assert len({len(p) for p in vectors})==1
    result=np.zeros(len(vectors[0]),dtype=np.float64)
    for p,w in zip(vectors,weights):result+=w*p
    return expit(result) if space in ['logit','rank_logit'] else result


def recipes():
    rows=[]
    def add(members,weights,space,pool):
        rows.append(dict(recipe_id=f'R{len(rows)+1:02d}',members=members,weights=weights,space=space,pool=pool,
            status='diagnostic_only' if space in ['rank','rank_logit'] else 'exploratory_reused_base_oof',
            transform_scope='Global unlabeled OOF cohort ranks; no per-fold CDF. Frozen train-scope deployment reference not available.' if space in ['rank','rank_logit'] else 'Pointwise probability/logit; eps1e-6 before logit. No fitted normalization.',
            final_submission_eligible=False))
    for member in ['CB','D2','S2']:
        for space in ['probability','logit']:
            for w in [.25,.5]:add(['A1',member],[1-w,w],space,'common42_2026')
        for space in ['rank','rank_logit']:add(['A1',member],[.5,.5],space,'common42_2026')
    for space in ['probability','logit']:add(['A1','CB','D2'],[.5,.25,.25],space,'common42_2026')
    for member in ['LR','XGB']:
        for w in [.25,.5]:add(['A1',member],[1-w,w],'probability','extended42')
        add(['A1',member],[.75,.25],'logit','extended42')
        add(['A1',member],[.5,.5],'rank','extended42')
    assert len(rows)==28 and sum(r['pool']=='common42_2026' for r in rows)==20
    assert len({(tuple(r['members']),tuple(r['weights']),r['space']) for r in rows})==len(rows)
    return rows


def sampled_pairs(y,indices,n,seed):
    indices=np.asarray(indices);y=np.asarray(y);rng=np.random.default_rng(seed)
    pos=indices[y[indices]==1];neg=indices[y[indices]==0]
    assert len(pos) and len(neg)
    return pos[rng.integers(len(pos),size=n)],neg[rng.integers(len(neg),size=n)]


def pair_diagnostic(a,b,pos,neg,chunk=50000):
    counts={k:0 for k in ['both_correct','a1_correct_challenger_wrong','a1_wrong_challenger_correct','both_wrong','any_ties']}
    auc_a=auc_b=0.
    for start in range(0,len(pos),chunk):
        p,n=pos[start:start+chunk],neg[start:start+chunk]
        sa=np.sign(a[p]-a[n]);sb=np.sign(b[p]-b[n])
        counts['both_correct']+=int(((sa>0)&(sb>0)).sum())
        counts['a1_correct_challenger_wrong']+=int(((sa>0)&(sb<0)).sum())
        counts['a1_wrong_challenger_correct']+=int(((sa<0)&(sb>0)).sum())
        counts['both_wrong']+=int(((sa<0)&(sb<0)).sum())
        counts['any_ties']+=int(((sa==0)|(sb==0)).sum())
        auc_a+=float((.5+.5*sa).sum());auc_b+=float((.5+.5*sb).sum())
    assert sum(counts.values())==len(pos)
    return dict(counts,pairs=len(pos),sampled_auc_a1=auc_a/len(pos),sampled_auc_challenger=auc_b/len(pos),sampled_delta_auc=(auc_b-auc_a)/len(pos),
        pair_index_sha256=hashlib.sha256(np.column_stack([pos,neg]).astype('<i8').tobytes()).hexdigest())


def composite_probability(base_logit,booster_correction):
    """Mathematical E18 specification check only; no booster is trained in E16."""
    return expit(np.asarray(base_logit)+np.asarray(booster_correction))
