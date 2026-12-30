"""E23 saved-OOF export, exact fixed rank recipes, paired diagnostics and bootstrap."""
import json,os
from pathlib import Path
import numpy as np,pandas as pd,joblib
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score,average_precision_score
from src.common import ROOT,sha256
from src.target_first_io import OUT,read,save,atomic_csv
from src.shared_digit_cnn import assign_oof,finalize_oof
from src.r21_frozen_inference import verify_e21
from src.xgboost_digit_te import correlation,pair_disagreements
from src.catboost_digit_te import weighted_rank_auc
from src.target_first_resources import memory_snapshot

def rank_percentiles(values,folds):
    values=np.asarray(values);folds=np.asarray(folds)
    if values.shape!=folds.shape or not np.isfinite(values).all():raise ValueError('Nonfinite/unaligned ranking scores')
    result=np.empty(len(values))
    for fold in np.unique(folds):
        mask=folds==fold;result[mask]=(rankdata(values[mask],method='average')-.5)/mask.sum()
    return result

def rank_blends(reference,gpt,folds):
    a=rank_percentiles(reference,folds);b=rank_percentiles(gpt,folds)
    return {'R23-A':.90*a+.10*b,'R23-B':.75*a+.25*b}

def strata_weights(y,folds,rng):
    y=np.asarray(y);folds=np.asarray(folds);weights=np.zeros(len(y),np.int64)
    for fold in np.unique(folds):
        for target in [0,1]:
            ids=np.flatnonzero((folds==fold)&(y==target));weights[ids]=np.bincount(rng.integers(len(ids),size=len(ids)),minlength=len(ids))
    return weights

def atomic_joblib(path,obj):
    tmp=path.with_suffix('.joblib.tmp');joblib.dump(obj,tmp,compress=0);os.replace(tmp,path)

def export_and_analyze(selected):
    p=OUT/'frozen_protocol.json';ledger=read(OUT/'fit_ledger.json');ids=np.load(OUT/'tokens/ids.npy');y=np.load(OUT/'tokens/y.npy');n=len(ids)
    for seed in [42,2026]:
        ll0=np.full(n,np.nan);ll1=np.full(n,np.nan);folds=np.zeros(n,np.uint8);checkpoint=np.empty(n,object);scopes=np.empty(n,object)
        for fold in [1,2,3]:
            stage=f'{selected}_seed{seed}_fold{fold}_outer';row=next(r for r in ledger if r['stage']==stage and r['status']=='complete');folder=ROOT/row['folder'];m=read(folder/'metrics.json');a=np.load(folder/'likelihoods.npz');vi=a['indices']
            assign_oof(ll0,folds,vi,a['LL_legit'],fold)
            if not np.isnan(ll1[vi]).all():raise ValueError('Duplicate OOF rows')
            ll1[vi]=a['LL_fraud'];checkpoint[vi]=m['checkpoint'];scopes[vi]=m['tokenizer_scope_sha256']
        finalize_oof(ll0,folds);assert np.isfinite(ll1).all();score=ll1-ll0
        frame=pd.DataFrame(dict(id=ids,y_true=y,fold=folds,seed=seed,LLR=score,LL_fraud=ll1,LL_legit=ll0,checkpoint=checkpoint,model_config_sha256=sha256(OUT/'model_config.json'),tokenizer_sha256=sha256(OUT/'tokenizer_protocol.json'),tokenizer_scope_sha256=scopes,data_sha256=sha256(ROOT/'data/raw/train.csv'),protocol_sha256=sha256(p)))
        atomic_csv(frame,OUT/f'oof_GPT_seed{seed}.csv');del frame,ll0,ll1,checkpoint,scopes
    analyze()

def analyze():
    p=OUT/'frozen_protocol.json';evidence=verify_e21();baseline=read(OUT/'input_manifest.json');summary=[];foldrows=[];diversity=[];disagreement=[];banks={}
    for seed in [42,2026]:
        source=evidence['OOF_sources'][str(seed)];audit=ROOT/source['audit'];evaluation=ROOT/source['evaluate'];frame=pd.read_csv(OUT/f'oof_GPT_seed{seed}.csv')
        ids=np.load(audit/'ids.npy');y=np.load(audit/'target.npy');folds=np.load(audit/'fold.npy');assert len(frame)==699960 and frame.id.is_unique
        np.testing.assert_array_equal(frame.id,ids);np.testing.assert_array_equal(frame.y_true,y);np.testing.assert_array_equal(frame.fold,folds);assert (frame.seed==seed).all()
        for column,h in [('model_config_sha256',sha256(OUT/'model_config.json')),('tokenizer_sha256',sha256(OUT/'tokenizer_protocol.json')),('data_sha256',sha256(ROOT/'data/raw/train.csv')),('protocol_sha256',sha256(p))]:assert (frame[column]==h).all(),column
        np.testing.assert_allclose(frame.LLR,frame.LL_fraud-frame.LL_legit,rtol=0,atol=1e-10);gpt=frame.LLR.to_numpy();assert np.isfinite(gpt).all();reference=np.load(evaluation/'R21-01.npy')
        cnn_path=ROOT/f'results/evaluations/experiment22_shared_digit_cnn/oof_CNN_seed{seed}.csv';key=str(cnn_path.relative_to(ROOT));assert sha256(cnn_path)==baseline[key]
        cnn_frame=pd.read_csv(cnn_path,usecols=['id','y_true','fold','prediction']);np.testing.assert_array_equal(cnn_frame.id,ids);np.testing.assert_array_equal(cnn_frame.y_true,y);np.testing.assert_array_equal(cnn_frame.fold,folds);cnn=cnn_frame.prediction.to_numpy()
        scores={'GPT':gpt,'R21-01':reference,**rank_blends(reference,gpt,folds),'CNN':cnn,'B3':np.load(audit/'B3.npy'),'GB':np.load(audit/'GB.npy')};banks[seed]=(scores,y,folds)
        for name,values in scores.items():
            aucs=[];aps=[];deltas=[]
            for fold in [1,2,3]:
                mask=folds==fold;auc=float(roc_auc_score(y[mask],values[mask]));ap=float(average_precision_score(y[mask],values[mask]));delta=auc-roc_auc_score(y[mask],reference[mask]);aucs.append(auc);aps.append(ap);deltas.append(delta);foldrows.append(dict(seed=seed,fold=fold,arm=name,AUC=auc,AP=ap,delta_AUC=delta))
            summary.append(dict(seed=seed,arm=name,mean_AUC=float(np.mean(aucs)),mean_AP=float(np.mean(aps)),pooled_AUC=float(roc_auc_score(y,values)),mean_delta_AUC=float(np.mean(deltas)),positive_folds=sum(d>0 for d in deltas),worst_delta=float(min(deltas))))
        for name,values in [('R21-01',reference),('CNN',cnn),('B3',scores['B3']),('GB',scores['GB'])]:
            for fold in [0,1,2,3]:
                for target in ['all',0,1]:
                    mask=np.ones(len(y),bool) if fold==0 else folds==fold
                    if target!='all':mask &= y==target
                    diversity.append(dict(seed=seed,reference=name,fold=fold,target=target,**correlation(values[mask],gpt[mask])))
        for fold in [1,2,3]:
            seed_rng=23731+seed*10+fold;indices=np.flatnonzero(folds==fold);shared=None
            for name,values in [('GPT',gpt),('CNN',cnn)]:
                raw=pair_disagreements(reference,values,y,indices,n=200000,rng_seed=seed_rng)
                if shared is None:shared=raw['pair_indices_sha256']
                assert shared==raw['pair_indices_sha256']
                raw['R21_correct_candidate_wrong']=raw.pop('b3_correct_x1_wrong');raw['R21_wrong_candidate_correct']=raw.pop('b3_wrong_x1_correct');disagreement.append(dict(seed=seed,fold=fold,candidate=name,**raw))
    for name,data in [('cv_summary',summary),('ensemble_results',[r for r in summary if r['arm'].startswith('R23-')]),('paired_deltas',foldrows),('model_diversity',diversity),('ranking_disagreement',disagreement)]:atomic_csv(pd.DataFrame(data),OUT/(name+'.csv'))
    intervals=[]
    for seed,(scores,y,folds) in banks.items():
        names=['R21-01','R23-A','R23-B'];scopes=[]
        for fold in [1,2,3]:
            mask=folds==fold;yy=y[mask];codes={}
            for name in names:unique,code=np.unique(scores[name][mask],return_inverse=True);codes[name]=(code,len(unique))
            scopes.append((np.flatnonzero(yy==1),np.flatnonzero(yy==0),codes))
        path=OUT/f'bootstrap_seed{seed}.joblib';rng=np.random.default_rng(230731);values={name:[] for name in names[1:]}
        if path.exists():
            old=joblib.load(path);assert old['protocol_sha256']==sha256(OUT/'frozen_protocol.json');values=old['values'];rng.bit_generator.state=old['rng']
        for rep in range(len(values['R23-A']),1000):
            aucs={name:[] for name in names}
            for pos,neg,codes in scopes:
                pw=np.bincount(rng.integers(len(pos),size=len(pos)),minlength=len(pos));nw=np.bincount(rng.integers(len(neg),size=len(neg)),minlength=len(neg))
                for name,(code,size) in codes.items():aucs[name].append(weighted_rank_auc(code,pos,neg,pw,nw,size))
            for name in names[1:]:values[name].append(float(np.mean(np.asarray(aucs[name])-aucs['R21-01'])))
            if (rep+1)%50==0:atomic_joblib(path,dict(protocol_sha256=sha256(OUT/'frozen_protocol.json'),values=values,rng=rng.bit_generator.state));print('E23 bootstrap',seed,rep+1,flush=True)
        for name,delta in values.items():intervals.append(dict(seed=seed,arm=name,replicates=1000,point_estimate=next(r['mean_delta_AUC'] for r in summary if r['seed']==seed and r['arm']==name),ci_lower=float(np.quantile(delta,.025)),ci_upper=float(np.quantile(delta,.975)),positive_fraction=float((np.asarray(delta)>0).mean()),crosses_zero=bool(np.quantile(delta,.025)<=0<=np.quantile(delta,.975)),selection_bias_corrected=False))
    atomic_csv(pd.DataFrame(intervals),OUT/'bootstrap_intervals.csv');gates={};strict=exploratory=False
    for name in ['R23-A','R23-B']:
        a=np.asarray([[r['delta_AUC'] for r in foldrows if r['seed']==seed and r['arm']==name] for seed in [42,2026]])
        practical=bool((a.mean(1)>=.0005).all() and ((a>0).sum(1)>=2).all() and a.min()>=-.001);single=bool(a.sum()-a.max()>0);explore=bool((a.mean(1)>0).all() and (a>0).sum()>=4 and single);gates[name]=dict(strict=practical,exploratory=explore,not_single_fold_driven=single);strict|=practical;exploratory|=explore
    metrics=[read(ROOT/r['folder']/'metrics.json') for r in read(OUT/'fit_ledger.json') if r['kind']=='train' and r['status']=='complete'];cap=any(m['convergence_inconclusive'] for m in metrics if m['phase']=='inner')
    save(OUT/'scientific_gates.json',gates);save(OUT/'run_state.json',dict(status='ensemble_candidate_found' if strict else 'exploratory_generative_diversity_candidate' if exploratory else 'full_cv_no_material_gain',full_cv_complete=True,convergence_inconclusive=cap,seed3407_used=False))
