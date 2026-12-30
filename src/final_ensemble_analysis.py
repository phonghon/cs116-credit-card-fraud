"""E25 existing OOF replay, paired diversity and exact stratified row bootstrap."""
import ast,json,time,hashlib,os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata,kendalltau
from src.final_ensemble_core import *

def canonical_truth():return pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud'])
def split_bank(seed):
    seed_guard(seed);return dict(np.load(ROOT/'results/evaluations'/('stage2/cv_splits.npz' if seed==42 else 'stage3a/cv_splits_seed2026.npz')))
def cached_bank(seed):
    seed_guard(seed);folder=OUT/'banks'/str(seed);m=read(folder/'manifest.json');assert m['protocol_sha256']==sha256(PROTOCOL) and m['seed']==seed
    for p,h in m['files'].items():assert sha256(folder/p)==h,p
    return ScoreBank(seed,np.load(folder/'ids.npy',mmap_mode='r'),np.load(folder/'y.npy',mmap_mode='r'),np.load(folder/'folds.npy',mmap_mode='r'),{model:np.load(folder/(model+'.npy'),mmap_mode='r') for model in MODELS},{model:seed for model in MODELS}).validate()
def audit_registry():
    from src.public_methods_math import verify_splits
    protocol=read(PROTOCOL);inventory=pd.read_csv(E24/'oof_inventory_verified.csv');truth=canonical_truth();assert len(truth)==699960 and truth.id.is_unique
    assert len(inventory)==16 and set(zip(inventory.model_id,inventory.seed))=={(m,s) for m in MODELS for s in SEEDS}
    old_registry=pd.read_csv(E21/'model_registry.csv');rows=[];paths=[]
    for seed in SEEDS:
        split=split_bank(seed);verify_splits(split,protocol['split_hashes'][str(seed)],699960);folds=np.zeros(len(truth),np.uint8)
        for f in (1,2,3):folds[split[f'outer_valid_{f}']]=f
        folder=OUT/'banks'/str(seed);folder.mkdir(parents=True,exist_ok=True)
        for row in inventory[inventory.seed==seed].itertuples():
            path=ROOT/row.path;assert sha256(path)==row.sha256==protocol['OOF_registry'][row.model_id+'_'+str(seed)]['sha256'],path
            columns=pd.read_csv(path,nrows=0).columns;keep=[c for c in ('id','y_true','fold','prediction','seed','split_seed') if c in columns]
            frame=align_oof(pd.read_csv(path,usecols=keep,float_precision='round_trip'),truth,folds,seed)
            if row.model_id!='CNN':
                prior=old_registry[(old_registry.model_id==row.model_id)&(old_registry.seed==seed)];assert len(prior)==1;prior=prior.iloc[0]
                assert prior.eligible and prior.self_generated and prior.status=='self_generated_oof_verified' and not prior.outer_validation_labels_used_in_fit
                assert prior.OOF_sha256==row.sha256 and prior.source_data_sha256==protocol['dataset']['train_sha256']
                assert sha256(ROOT/prior.config_path)==prior.recipe_sha256
                origin='Current E24 bank SHA+alignment verified; hash-protected E21 self-trained checkpoint/label-scope provenance retained'
            else:
                assert read(E22/'final_validation.json')['passed'] and read(E22/'artifact_integrity.json')['passed']
                manifest=read(E22/'artifact_manifest.json');assert sha256(path)==manifest[str(path.relative_to(ROOT))]
                origin='Self-trained E22 full outer OOF, manifest and alignment verified; convergence caveat retained'
            probabilities=frame.prediction.to_numpy(dtype=np.float64);p=folder/(row.model_id+'.npy');npy_save(p,probabilities);paths.append(p)
            rows.append(dict(model_id=row.model_id,seed=seed,path=row.path,source_sha256=row.sha256,rows=len(frame),unique_IDs=int(frame.id.nunique()),complete_folds=3,aligned_to_raw_IDs=True,target_parity=True,fold_parity=True,finite=True,score_direction='Higher=fraud; source positive-class probability, never flipped from observed AUC',eligible=True,provenance=origin,source_config_sha256=prior.recipe_sha256 if row.model_id!='CNN' else sha256(E22/'frozen_protocol.json')))
        for name,value in [('ids',truth.id.to_numpy(np.int64)),('y',truth.is_fraud.to_numpy(np.uint8)),('folds',folds)]:npy_save(folder/(name+'.npy'),value);paths.append(folder/(name+'.npy'))
        files={p.name:sha256(p) for p in paths if p.parent==folder};save(folder/'manifest.json',dict(seed=seed,protocol_sha256=sha256(PROTOCOL),files=files,source_rows=699960));paths.append(folder/'manifest.json')
    csv_save(OUT/'model_registry_verified.csv',rows);paths.append(OUT/'model_registry_verified.csv')
    save(OUT/'OOF_alignment.json',dict(passed=True,banks=16,unique_training_examples=699960,repeated_partitions=2,independent_datasets=1,cross_seed_blending=False,seed3407_accessed=False,outer_validation_labels_used_in_fit=False,raw_train_sha256=protocol['dataset']['train_sha256']));paths.append(OUT/'OOF_alignment.json');return paths

def frozen_source_cnn_function():
    path=ROOT/'src/shared_digit_cnn.py';tree=ast.parse(path.read_text(encoding='utf8'));node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='frozen_blends');module=ast.Module(body=[node],type_ignores=[]);namespace={'np':np};exec(compile(module,str(path),'exec'),namespace);return namespace['frozen_blends']
def historical_evaluate_folder(seed):
    ledger=read(E21/'fit_ledger.json');row=[r for r in ledger if r['kind']=='evaluate' and r['seed']==seed and r['status']=='complete'];assert len(row)==1
    folder=ROOT/row[0]['folder'];assert sha256(folder/'complete.json')==row[0]['checkpoint_sha256'];complete=read(folder/'complete.json')
    for name in ('fold_results.csv','results.csv',*[f'R21-{i:02d}.npy' for i in range(1,9)]):assert sha256(folder/name)==complete['files'][name]
    return folder

def metrics_seed(seed):
    bank=cached_bank(seed);p=read(PROTOCOL);values={**bank.values,**replay(bank,p['E21_recipes'])};directory=OUT/'metrics'/str(seed);directory.mkdir(parents=True,exist_ok=True)
    original=frozen_source_cnn_function()(values['R21-01'],bank.values['CNN'],bank.folds)
    e21hist=pd.read_csv(E21/'ensemble_results.csv',float_precision='round_trip');e21fold=pd.read_csv(E21/'fold_results.csv',float_precision='round_trip');e22hist=pd.read_csv(E22/'ensemble_results.csv',float_precision='round_trip');e22fold=pd.read_csv(E22/'paired_deltas.csv',float_precision='round_trip');old_folder=historical_evaluate_folder(seed)
    summaries=[];foldrows=[];parity=[];paths=[]
    def compare(name,scope,metric,new,expected):
        delta=abs(float(new)-float(expected));tolerance=1e-12 if metric=='max_absolute_probability_error' else 1e-10;parity.append(dict(seed=seed,model=name,scope=scope,metric=metric,recomputed=float(new),historical=float(expected),absolute_error=delta,tolerance=tolerance,passed=delta<=tolerance));assert delta<=tolerance,(name,seed,scope,metric,new,expected,delta)
    reference,reference_folds=evaluate(bank.y,r21_score(bank.values['GB'],bank.values['B3']),bank.folds,seed);compare('R21-01','user_required_reference','mean_fold_AUC',reference['mean_fold_AUC'],REFERENCE[seed])
    ref_auc={r['fold']:r['roc_auc'] for r in reference_folds};ref_ap={r['fold']:r['AP'] for r in reference_folds}
    for name,score in values.items():
        summary,fs=evaluate(bank.y,score,bank.folds,seed);summary.update(model=name,kind='standalone' if name in MODELS else 'frozen_ensemble',delta_mean_AUC=summary['mean_fold_AUC']-reference['mean_fold_AUC'],delta_mean_AP=summary['mean_fold_AP']-reference['mean_fold_AP'],promotion_eligible=name!='R22-C',score_space='Positive-class probability' if name in MODELS else 'Fold-local midrank diagnostic' if name=='R22-C' else 'Frozen clipped-logit blend mapped through sigmoid')
        ds=[r['roc_auc']-ref_auc[r['fold']] for r in fs];summary.update(positive_folds=sum(d>0 for d in ds),worst_fold_delta=float(min(ds)))
        summaries.append(summary)
        for row in fs:row.update(model=name,kind=summary['kind'],delta_AUC=row['roc_auc']-ref_auc[row['fold']],delta_AP=row['AP']-ref_ap[row['fold']]);foldrows.append(row)
        if name in p['E21_recipes']:
            previous=np.load(old_folder/(name+'.npy'),mmap_mode='r');error=float(np.max(np.abs(previous-score)));compare(name,'complete_saved_OOF_vector','max_absolute_probability_error',error,0.)
        if name.startswith('R22-'):compare(name,'frozen_E22_implementation','max_absolute_probability_error',float(np.max(np.abs(original[name]-score))),0.)
        if name in MODELS and name!='CNN' or name in p['E21_recipes']:
            hist=e21hist[(e21hist.arm==name)&(e21hist.seed==seed)];assert len(hist)==1;h=hist.iloc[0]
            for newkey,oldkey in [('mean_fold_AUC','mean_auc'),('mean_fold_AP','mean_ap'),('pooled_OOF_AUC','pooled_auc'),('pooled_OOF_AP','pooled_ap')]:compare(name,'E21_summary',newkey,summary[newkey],h[oldkey])
            for row in fs:
                h=e21fold[(e21fold.arm==name)&(e21fold.seed==seed)&(e21fold.fold==row['fold'])].iloc[0];compare(name,f"E21_fold{row['fold']}",'AUC',row['roc_auc'],h.roc_auc);compare(name,f"E21_fold{row['fold']}",'AP',row['AP'],h.average_precision)
        if name=='CNN' or name=='R21-01' or name.startswith('R22-'):
            hist=e22hist[(e22hist.arm==name)&(e22hist.seed==seed)];assert len(hist)==1;h=hist.iloc[0]
            for newkey,oldkey in [('mean_fold_AUC','mean_auc'),('mean_fold_AP','mean_AP'),('pooled_OOF_AUC','pooled_auc')]:compare(name,'E22_summary',newkey,summary[newkey],h[oldkey])
            if name!='R21-01':
                for row in fs:
                    h=e22fold[(e22fold.arm==name)&(e22fold.seed==seed)&(e22fold.fold==row['fold'])].iloc[0];compare(name,f"E22_fold{row['fold']}",'AUC',row['roc_auc'],h.auc);compare(name,f"E22_fold{row['fold']}",'AP',row['AP'],h.AP)
        if name not in MODELS:npy_save(directory/(name+'.npy'),score);paths.append(directory/(name+'.npy'))
    for name,rows in [('summary',summaries),('fold_metrics',foldrows),('historical_parity',parity)]:csv_save(directory/(name+'.csv'),rows);paths.append(directory/(name+'.csv'))
    save(directory/'incumbent_parity.json',dict(passed=True,seed=seed,recomputed=reference,expected_mean_fold_AUC=REFERENCE[seed],tolerance=1e-10,formula='0.75*logit(clip(GB))+0.25*logit(clip(B3)), eps1e-6',sigmoid_metric_error=abs(reference['mean_fold_AUC']-next(s['mean_fold_AUC'] for s in summaries if s['model']=='R21-01'))));paths.append(directory/'incumbent_parity.json');return paths

def gather_metrics():
    def combine(name):return pd.concat([pd.read_csv(OUT/'metrics'/str(seed)/(name+'.csv'),float_precision='round_trip') for seed in SEEDS],ignore_index=True)
    summary=combine('summary');folds=combine('fold_metrics');parity=combine('historical_parity');paths=[]
    for name,frame in [('standalone_model_results',summary[summary.kind=='standalone']),('frozen_ensemble_results',summary[summary.kind=='frozen_ensemble']),('fold_metrics',folds),('ensemble_fold_deltas',folds[folds.kind=='frozen_ensemble']),('historical_metric_parity',parity)]:csv_save(OUT/(name+'.csv'),frame);paths.append(OUT/(name+'.csv'))
    heterogeneity=[]
    for model in summary.model.unique():
        rows=folds[folds.model==model];d=rows.delta_AUC.to_numpy();heterogeneity.append(dict(model=model,fold_partitions=6,independent_datasets=1,minimum_delta=float(d.min()),maximum_delta=float(d.max()),fold_delta_sample_SD=float(d.std(ddof=1)),positive_folds=int((d>0).sum()),descriptive_mean_six_fold_delta=float(d.mean()),sum_gains_excluding_best_fold=float(d.sum()-d.max()),six_deltas=json.dumps(d.tolist()),heterogeneity_inference='Descriptive only; folds/repeated seeds not independent statistical samples'))
    csv_save(OUT/'fold_heterogeneity.csv',heterogeneity);paths.append(OUT/'fold_heterogeneity.csv');return paths

def diversity_seed(seed):
    bank=cached_bank(seed);reference=np.load(OUT/'metrics'/str(seed)/'R21-01.npy',mmap_mode='r');values={**bank.values,'R21-01':reference};names=list(values);rows=[];pairs=[];directory=OUT/'diversity'/str(seed);directory.mkdir(parents=True,exist_ok=True);paths=[]
    for fold in (1,2,3):
        for target in ('all',0,1):
            mask=(bank.folds==fold) if target=='all' else (bank.folds==fold)&(bank.y==target)
            matrix=np.column_stack([v[mask] for v in values.values()]);ranks=np.column_stack([rankdata(matrix[:,j],method='average') for j in range(len(names))]);pearson=np.corrcoef(matrix,rowvar=False);spearman=np.corrcoef(ranks,rowvar=False)
            for i,name in enumerate(names):
                for j in range(i+1,len(names)):
                    tau=float(kendalltau(matrix[:,i],matrix[:,j],method='asymptotic',variant='b').statistic)
                    rows.append(dict(seed=seed,fold=fold,target=str(target),model_a=name,model_b=names[j],rows=int(mask.sum()),Spearman=float(spearman[i,j]),Kendall_tau_b=tau,Pearson_secondary=float(pearson[i,j]),computed=True,score_space='Original positive-class probabilities; ties retained'))
            del matrix,ranks
        ix=np.flatnonzero(bank.folds==fold);pos=ix[bank.y[ix]==1];neg=ix[bank.y[ix]==0];rng=np.random.default_rng(250913+seed*10+fold);pi=rng.choice(pos,200000,replace=True);ni=rng.choice(neg,200000,replace=True);pair_sha=hashlib.sha256(np.asarray(bank.ids[pi],dtype='<i8').tobytes()+np.asarray(bank.ids[ni],dtype='<i8').tobytes()).hexdigest()
        path=directory/f'pairs_fold{fold}.npz'
        with path.with_suffix('.npz.tmp').open('wb') as stream:np.savez(stream,positive_row_ids=bank.ids[pi],negative_row_ids=bank.ids[ni],positive_row_indices=pi,negative_row_indices=ni)
        os.replace(path.with_suffix('.npz.tmp'),path);paths.append(path)
        for name,score in bank.values.items():pairs.append(dict(seed=seed,fold=fold,model=name,reference='R21-01',pair_IDs_sha256=pair_sha,pair_rng=250913+seed*10+fold,**pair_statistics(reference,score,pi,ni)))
        print('E25 diversity',seed,'fold',fold,'complete',flush=True)
    for name,records in [('rank_correlations',rows),('ranking_disagreement',pairs)]:csv_save(directory/(name+'.csv'),records);paths.append(directory/(name+'.csv'))
    return paths
def gather_diversity():
    paths=[];frames={}
    for name in ('rank_correlations','ranking_disagreement'):
        frame=pd.concat([pd.read_csv(OUT/'diversity'/str(s)/(name+'.csv'),float_precision='round_trip') for s in SEEDS]);frames[name]=frame;csv_save(OUT/(name+'.csv'),frame);paths.append(OUT/(name+'.csv'))
    summaries=[];pairs=frames['ranking_disagreement']
    for (seed,model),frame in pairs.groupby(['seed','model'],sort=False):
        summaries.append(dict(seed=int(seed),model=model,mean_correction_rate=float(frame.complementary_correction_rate.mean()),mean_reversal_rate=float(frame.harmful_reversal_rate.mean()),mean_net_strict_correction=float(frame.net_strict_correction.mean()),mean_sampled_AUC_credit_difference=float(frame.sampled_AUC_credit_difference.mean()),MC_SE_mean_three_folds=float(np.sqrt(np.sum(frame.Monte_Carlo_SE**2))/3),positive_sampled_net_folds=int((frame.sampled_AUC_credit_difference>0).sum()),pairs_per_fold=200000,interpretation='Conditional Monte Carlo diagnostic only; cannot set blend weights or promote'))
    csv_save(OUT/'complementarity_summary.csv',summaries);paths.append(OUT/'complementarity_summary.csv');return paths

def bootstrap_checkpoint(folder,identity,values,rng):
    completed=len(next(iter(values.values())));path=folder/f'rep{completed:04d}.npz';tmp=path.with_suffix('.npz.tmp');meta=dict(identity=identity,RNG_state=rng.bit_generator.state,completed_replicates=completed,names=list(values))
    with tmp.open('wb') as stream:np.savez(stream,deltas=np.column_stack(list(values.values())),metadata=np.frombuffer(json.dumps(meta).encode('utf8'),dtype=np.uint8));stream.flush();os.fsync(stream.fileno())
    os.replace(tmp,path);save(path.with_suffix('.json'),dict(sha256=sha256(path),completed_replicates=completed,identity=identity));return path
def restore_bootstrap(folder,identity,names,rng):
    commits=sorted(folder.glob('rep*.json'))
    if not commits:return {n:[] for n in names}
    marker=commits[-1];m=read(marker);path=marker.with_suffix('.npz');assert m['identity']==identity and sha256(path)==m['sha256'],'Corrupt or incompatible bootstrap checkpoint'
    with np.load(path,allow_pickle=False) as data:
        meta=json.loads(data['metadata'].tobytes().decode('utf8'));assert meta['identity']==identity and meta['names']==names;values=data['deltas'];assert values.shape==(m['completed_replicates'],len(names));rng.bit_generator.state=meta['RNG_state'];return {n:values[:,j].tolist() for j,n in enumerate(names)}
def bootstrap_seed(seed):
    bank=cached_bank(seed);protocol=read(PROTOCOL);names=protocol['bootstrap']['candidates'];scores={'R21-01':np.load(OUT/'metrics'/str(seed)/'R21-01.npy',mmap_mode='r'),**{n:np.load(OUT/'metrics'/str(seed)/(n+'.npy'),mmap_mode='r') for n in names}};scopes=bootstrap_scopes(scores,bank.y,bank.folds)
    identity=dict(protocol_sha256=sha256(PROTOCOL),seed=seed,replicates=1000,candidates=names,bank_manifest_sha256=sha256(OUT/'banks'/str(seed)/'manifest.json'),score_sha256={n:sha256(OUT/'metrics'/str(seed)/(n+'.npy')) for n in scores})
    folder=OUT/'checkpoints'/f'bootstrap_seed{seed}';folder.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(np.random.SeedSequence([250731,seed]));values=restore_bootstrap(folder,identity,names,rng)
    start=len(values[names[0]]);assert all(len(v)==start for v in values.values())
    for rep in range(start,1000):
        result=bootstrap_rep(scopes,rng)
        for name in names:values[name].append(result[name])
        if (rep+1)%50==0:
            bootstrap_checkpoint(folder,identity,values,rng);save(OUT/'bootstrap_progress.json',dict(seed=seed,completed_replicates=rep+1,total=1000,candidates=len(names),model_fits=0));print('E25 bootstrap',seed,rep+1,'/1000, nine challengers paired',flush=True)
    point=pd.read_csv(OUT/'frozen_ensemble_results.csv',float_precision='round_trip');rows=[]
    for name,d in values.items():
        lo,hi=np.quantile(d,[.025,.975]);rows.append(dict(seed=seed,candidate=name,reference='R21-01',replicates=1000,point_estimate=float(point[(point.model==name)&(point.seed==seed)].delta_mean_AUC.iloc[0]),bootstrap_mean=float(np.mean(d)),CI_95_lower=float(lo),CI_95_upper=float(hi),interval_crosses_zero=bool(lo<=0<=hi),positive_replicate_fraction=float((np.asarray(d)>0).mean()),strata='Outer fold x target; paired shared row multiplicities for all challengers',statistic='Arithmetic mean of three fold AUC differences',conditional_on_saved_predictions=True,selection_bias_corrected=False,repeated_seeds_independent=False))
    path=OUT/f'paired_bootstrap_seed{seed}.csv';csv_save(path,rows);reps=OUT/f'bootstrap_deltas_seed{seed}.npy';npy_save(reps,np.column_stack([values[n] for n in names]));return [path,reps,folder/'rep1000.json',folder/'rep1000.npz']
def gather_bootstrap():
    frame=pd.concat([pd.read_csv(OUT/f'paired_bootstrap_seed{s}.csv',float_precision='round_trip') for s in SEEDS]);assert len(frame)==18 and (frame.replicates==1000).all();csv_save(OUT/'paired_bootstrap.csv',frame)
    text='''# Selection bias and uncertainty

These are conditional paired row-bootstrap percentile intervals for nine frozen challengers against R21-01,1000replicates per development seed, stratified by outer fold×target. All candidates use identical sampled row multiplicities in each replicate; no label downsampling or Poisson approximation. Weighted tie-aware ranks reproduce expanded-sample AUC. Intervals are seed-specific, not selection-bias-corrected and not simultaneous nine-candidate intervals. We do not choose weights, a finalist, or statistical significance from the best CI.

Both repeated-CV partitions reuse the same699960examples; they are not independent datasets. Training populations overlap across folds. Fold SD/ranges/leave-best-fold summaries are descriptive, not an independent-fold confidence interval. Previous experiments already adapted representations/model choices to these development labels, so E25 replay is a synthesis/reliability audit, not fresh unbiased validation. Public0.95098 is user-reported and not independently verified or used by the selector.

Sampled positive-negative pair statistics have conditional Monte Carlo error from pair sampling on fixed saved predictions; their normal Monte Carlo intervals are not generalization CIs. They are not exact ROC-AUC and do not select blend weights. Exact full-row AUC/AP remain the performance measurements. No post-hoc fraud threshold, new weight, meta model or hypothesis is selected from these diagnostics. E22 CNN's three cap-hit inner fits remain convergence-inconclusive. R22-C is a rank-only diagnostic and cannot be promoted or bootstrapped as an eligible challenger here.
'''
    (OUT/'selection_bias_limitations.md').write_text(text,encoding='utf8');return [OUT/'paired_bootstrap.csv',OUT/'selection_bias_limitations.md']
