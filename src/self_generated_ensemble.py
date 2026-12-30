"""E21 fixed pointwise recipes, deterministic selection and nested-scope contracts."""
import hashlib,json
import numpy as np
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold
from src.public_methods_math import logit,metrics,sampled_pairs,pair_diagnostic,index_hash

MODELS=['A1','B3','CAT','TAB','X1','G5','GB']
RECIPES={
 'R21-01':{'GB':.75,'B3':.25},
 'R21-02':{'GB':.5,'B3':.5},
 'R21-03':{'GB':.5,'CAT':.25,'TAB':.25},
 'R21-04':{'GB':.6,'CAT':.2,'TAB':.2},
 'R21-05':{'GB':.5,'B3':.25,'CAT':.125,'TAB':.125},
 'R21-06':{'GB':.5,'G5':.25,'CAT':.25},
 'R21-07':{'GB':.65,'CAT':.2,'X1':.15},
 'R21-08':{'GB':.6,'CAT':.2,'TAB':.1,'X1':.1}}
MISSING_FULL={'A1':0,'B3':0,'G5':0,'GB':0,'CAT':1,'TAB':2,'X1':1}
INFERENCE_COST={'A1':1,'B3':3,'G5':1,'GB':3,'CAT':1,'TAB':2,'X1':1}


def recipe_hash(weights):return hashlib.sha256(json.dumps(dict(weights),sort_keys=True,separators=(',',':')).encode()).hexdigest()


def blend(bank,weights):
    if not weights or any(not np.isfinite(w) or w<0 for w in weights.values()) or abs(sum(weights.values())-1)>1e-12:raise ValueError('Nonnegative weights summing to one required')
    vectors=[np.asarray(bank[k],dtype=np.float64) for k in weights]
    if len({v.shape for v in vectors})!=1 or vectors[0].ndim!=1:raise ValueError('Unaligned vectors')
    z=np.zeros(len(vectors[0]),np.float64)
    for (name,w),p in zip(weights.items(),vectors):
        if not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all():raise ValueError('Invalid probability: '+name)
        z+=w*logit(p)
    return expit(z)


def evaluate(y,p,fold):
    rows=[dict(fold=f,**metrics(y[fold==f],p[fold==f])) for f in [1,2,3]]
    pooled=metrics(y,p)
    return dict(mean_auc=float(np.mean([r['roc_auc'] for r in rows])),mean_ap=float(np.mean([r['average_precision'] for r in rows])),pooled_auc=pooled['roc_auc'],pooled_ap=pooled['average_precision']),rows


def ranking(base,other,y,indices,n=200000,seed=21731):
    pos,neg=sampled_pairs(y,indices,n,seed);d=pair_diagnostic(base,other,pos,neg,50000)
    corrected=d.pop('a1_wrong_challenger_correct');damaged=d.pop('a1_correct_challenger_wrong')
    return dict(d,GB_errors_corrected=corrected,GB_correct_damaged=damaged,net_corrected_minus_damaged=corrected-damaged,GB_correct=d['both_correct']+damaged,alternative_correct=d['both_correct']+corrected,pair_rng=seed,chunk=50000)


def select_finalists(summary,paired,full_availability=None):
    availability=full_availability or {m:dict(available=MISSING_FULL[m]==0,physical_models=MISSING_FULL[m]) for m in MODELS}
    candidates=[]
    for name,w in RECIPES.items():
        rows=[r for r in summary if r['arm']==name and r.get('eligible',True)]
        if {r['seed'] for r in rows}!={42,2026}:continue
        ds=[r for r in paired if r['arm']==name and r['reference']=='GB']
        if len(ds)!=6:continue
        strict=all(r['delta_vs_GB']>=.0005 for r in rows) and all(sum(d['delta_auc']>0 for d in ds if d['seed']==s)>=2 for s in [42,2026]) and min(d['delta_auc'] for d in ds)>=-.001
        candidates.append(dict(recipe_id=name,recipe_sha256=recipe_hash(w),weights=w,criterion=min(r['delta_vs_GB'] for r in rows),member_count=len(w),missing_full_models=sum(availability[k].get('physical_models',MISSING_FULL[k]) for k in w if not availability[k]['available']),inference_complexity=sum(INFERENCE_COST[k] for k in w),worst_fold_delta=min(d['delta_auc'] for d in ds),strict_gate=bool(strict),positive_each_seed=all(r['delta_vs_GB']>0 for r in rows)))
    remaining=candidates.copy();chosen=[]
    while remaining and len(chosen)<2:
        best=max(r['criterion'] for r in remaining);tied=[r for r in remaining if best-r['criterion']<.0001]
        winner=min(tied,key=lambda r:(r['member_count'],r['missing_full_models'],r['inference_complexity'],-r['worst_fold_delta'],r['recipe_id']))
        chosen.append(winner);remaining=[r for r in remaining if r['recipe_id']!=winner['recipe_id']]
    primary=chosen[0] if chosen else None
    status='incomplete_oof_provenance' if primary is None else 'strong_ensemble_candidate_found' if any(r['strict_gate'] for r in candidates) else 'exploratory_ensemble_candidate' if any(r['positive_each_seed'] for r in candidates) else 'fixed_ensemble_no_material_gain'
    return dict(status=status,primary=primary,secondary=chosen[1] if len(chosen)>1 else None,finalists=chosen,candidates=candidates,selection_uses_bootstrap=False,primary_positive_each_seed=False if primary is None else primary['positive_each_seed'],tie_rule='Within strictly <1e-4 of best min-seed delta: fewer members, fewer missing physical full models, lower frozen inference-cost units, better worst-fold delta, recipe ID. Repeat after removing primary.',strict_recipes=[r['recipe_id'] for r in candidates if r['strict_gate']])


def validate_nested_origin(train,predict,T,V,preprocessing=None,label_statistics=None,selection_labels=None):
    train,predict,T,V=map(np.asarray,[train,predict,T,V])
    if np.intersect1d(T,V).size or np.intersect1d(train,predict).size:raise ValueError('Training/evaluation row leakage')
    if not np.isin(train,T).all():raise ValueError('Base training outside outer T')
    if not np.isin(predict,T).all():raise ValueError('Meta-training predictions must cover T only')
    for name,used in [('preprocessing',train if preprocessing is None else preprocessing),('target statistics',train if label_statistics is None else label_statistics),('selection labels',train if selection_labels is None else selection_labels)]:
        if not np.isin(used,train).all() or np.intersect1d(used,V).size or np.intersect1d(used,predict).size:raise ValueError('Forbidden labels/population in '+name)
    return True


def nested_plan(y,T,V,seed):
    T,V=np.asarray(T),np.asarray(V);records=[];coverage=np.zeros(len(T),np.uint8)
    for f,(a,b) in enumerate(StratifiedKFold(3,shuffle=True,random_state=seed).split(np.zeros(len(T)),np.asarray(y)[T]),1):
        fit,held=T[a],T[b];validate_nested_origin(fit,held,T,V);coverage[b]+=1
        records.append(dict(inner_fold=f,train=fit,held=held))
    if not np.all(coverage==1):raise ValueError('Incomplete inner OOF')
    return records


def validate_meta_evaluation(meta_training_rows,evaluation_rows):
    if np.intersect1d(meta_training_rows,evaluation_rows).size:raise ValueError('In-sample meta evaluation is not held-out performance')
    return True
