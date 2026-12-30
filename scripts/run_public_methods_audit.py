"""E16: source JSON audit and bounded diagnostics on self-generated OOF. Never trains models."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[k]='2'
import sys,json,re,time,threading,traceback,argparse,subprocess,gc,importlib.metadata as metadata
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import psutil
from threadpoolctl import threadpool_limits
from src.common import ROOT,sha256,save_json,load_config
from scripts.catboost_process_tree_watchdog import safe_publish_json,JsonlWriter,last_jsonl
from scripts.run_tabm_pilot import supervise_pilot
from src.public_methods_sources import PUBLIC_FILES,discover_sources,parse_notebook,method_registry
from src.public_methods_math import (index_hash,verify_splits,align_oof,metrics,logit,rank_unit,score_transform,
    blend_transformed,recipes,sampled_pairs,pair_diagnostic)

OUT=ROOT/'results/evaluations/experiment16_public_methods_audit'
PLAN=OUT/'analysis_plan.json'
MIN_RAM=2*1024**3;START_RAM=3*1024**3;MAX_RSS=3*1024**3


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def publish(p,value):safe_publish_json(p,value)
def csv(frame,path):
    import uuid
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:frame.to_csv(temp,index=False);os.replace(temp,path)
    finally:
        if temp.exists():temp.unlink()


class Lock:
    def __enter__(self):
        OUT.mkdir(parents=True,exist_ok=True);self.f=(OUT/'runner.lock').open('a+b')
        self.f.seek(0,2)
        if self.f.tell()==0:self.f.write(b'0');self.f.flush()
        self.f.seek(0)
        import msvcrt
        try:msvcrt.locking(self.f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:self.f.close();raise RuntimeError('Một runner/report E16 đang hoạt động.')
        return self
    def __exit__(self,*args):
        import msvcrt
        self.f.seek(0);msvcrt.locking(self.f.fileno(),msvcrt.LK_UNLCK,1);self.f.close()


def sample():
    m=psutil.Process().memory_info()
    return dict(time_unix=time.time(),rss_bytes=m.rss,private_bytes=getattr(m,'private',0),available_ram_bytes=psutil.virtual_memory().available)


def guard_reason(state,start=False):
    if state['available_ram_bytes']<(START_RAM if start else MIN_RAM):return 'Available RAM <3GiB start target' if start else 'Available RAM <2GiB hard guard'
    if state['rss_bytes']>MAX_RSS:return 'RSS >3GiB'
    return None


def splits(seed):
    path=ROOT/('results/evaluations/stage2/cv_splits.npz' if seed==42 else 'results/evaluations/stage3a/cv_splits_seed2026.npz')
    assert seed in [42,2026]
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}


def catalog():
    """Use existing exact artifact paths/hashes; never infer an external OOF as a local member."""
    result={}
    manifests=[ROOT/'results/evaluations/experiment10_digit_te/artifact_manifest.json',
        ROOT/'results/evaluations/experiment12_catboost/resumed_20261115/artifact_manifest.json',
        ROOT/'results/evaluations/experiment13_tabm/full_cv/artifact_manifest.json',
        ROOT/'results/evaluations/experiment15_classical_ml/artifact_manifest.json',
        ROOT/'results/evaluations/experiment15_classical_ml/input_manifest.json']
    for manifest in manifests:
        if manifest.exists():
            for key,h in read(manifest).items():
                if isinstance(h,str) and len(h)==64:
                    path=ROOT/key
                    if path.is_file():result[path.resolve()]=dict(sha256=h,registry=str(manifest.relative_to(ROOT)))
    return result


def inventory():
    index=catalog();rows=[]
    sources=dict(A1='results/evaluations/experiment10_digit_te',S2='results/evaluations/stage4a',
        CB='results/evaluations/experiment12_catboost/resumed_20261115',D2='results/evaluations/experiment13_tabm/full_cv',
        D2_42='results/evaluations/experiment13_tabm/full_cv',D2_2909='results/evaluations/experiment13_tabm/full_cv',
        LR='results/evaluations/experiment15_classical_ml',XGB='results/evaluations/experiment15_classical_ml')
    for seed in [42,2026]:
        for model,folder in sources.items():
            if seed==2026 and model in ['LR','XGB']:continue
            pattern=dict(A1=rf'oof_digit_te_seed{seed}\.csv',S2=rf'oof_shallow_4_seed{seed}\.csv',CB=rf'oof_catboost_seed{seed}\.csv',
                D2=rf'oof_d2_seed{seed}\.csv',D2_42=rf'oof_d2_learner42_seed{seed}\.csv',D2_2909=rf'oof_d2_learner2909_seed{seed}\.csv',
                LR=rf'oof_logreg_seed{seed}\.csv',XGB=rf'oof_xgboost_seed{seed}\.csv')[model]
            found=[p for p in index if p.parent==(ROOT/folder).resolve() and re.fullmatch(pattern,p.name)]
            assert len(found)<=1,(model,seed,found)
            path=found[0] if found else None
            test_pattern='submission_s2_digit_te.csv' if model=='A1' else 'submission_s2_shallow.csv' if model=='S2' else None
            tests=[p for p in index if test_pattern and p.name==test_pattern and p.parent==ROOT/'results/submissions']
            rows.append(dict(model_id=model,split_seed=seed,source_experiment=folder,path=str(path.relative_to(ROOT)) if path else None,
                source_artifact_sha256=index[path]['sha256'] if path else None,registry=index[path]['registry'] if path else None,
                status='discovered' if path else 'missing_oof_artifact',prediction_type='self_generated_oof',probability=True,
                learner_seed=42 if model=='D2_42' else 2909 if model=='D2_2909' else '42+2909' if model=='D2' else 42,
                encoder_configuration='A1 exact18TE,m20,CF5,seed731' if model not in ['S2','LR','XGB'] else 'No supervised encoding',
                logical_features=24 if model in ['S2','LR','XGB'] else 42,
                training_scope='Saved outerT; I/J round/epoch selection; no outerV labels in fit. D2 is arithmetic learner mean.',
                row_id_column='id',target_column='y_true',fold_column='fold',
                available_test_predictions=json.dumps([str(p.relative_to(ROOT)) for p in tests]),
                test_prediction_type='self_generated_test_predictions' if tests else 'not_available',
                provenance_status='self_generated_pending_integrity_audit' if path else 'missing'))
    return rows


def source_audit():
    found=discover_sources(ROOT);parsed={};negative=[];manifest={};external_assets=[]
    for key,row in found.items():
        if row['path']:
            nb=parse_notebook(row['path']);parsed[key]=nb
            publish(OUT/f'notebook_{key}_extracted.json',nb)
            text='\n'.join(f'\n===== {key} CELL {c["cell_index"]} ({c["cell_type"]}) =====\n{c["source"]}' for c in nb['cells'])
            (OUT/f'source_{key}.txt').write_text(text,encoding='utf-8')
            outputs=[dict(cell_index=c['cell_index'],**o) for c in nb['cells'] for o in c['outputs']]
            publish(OUT/f'saved_outputs_{key}.json',outputs)
            for c in nb['cells']:
                for expression in c['input_paths']:
                    external_assets.append(dict(source_notebook=key,cell_index=c['cell_index'],source_text_path_expression=expression,
                        provenance_class='external_reference_only',loaded_into_local_ensemble=False,final_submission_eligible=False))
                if c['cell_type']=='markdown' and re.search(r'not help|did not|no gain|negative|correction|what the board',c['source'],re.I):
                    negative.append(dict(source=key,cell_index=c['cell_index'],text=c['source']))
            original=Path.home()/'Downloads'/PUBLIC_FILES[key][0]
            manifest[key]=dict(row,sha256=nb['sha256'],cell_count=nb['cell_count'],source_executed=False,prediction_assets_imported=False,provenance_class='external_reference_only',
                original_download=str(original) if original.exists() else None,original_download_sha256=sha256(original) if original.exists() else None)
        else:manifest[key]=row
    publish(OUT/'public_sources_manifest.json',manifest);publish(OUT/'negative_evidence.json',negative)
    if external_assets:csv(pd.DataFrame(external_assets).drop_duplicates(),OUT/'external_reference_assets.csv')
    methods=method_registry(parsed);csv(pd.DataFrame(methods),OUT/'technique_registry.csv')
    (OUT/'missing_references.md').write_text('# Missing references\n\n'+('\n'.join('- '+k+': '+json.dumps(v['searched']) for k,v in found.items() if not v['path']) or 'Hai public notebooks đều tìm thấy. Upstream LM/CNN full training code chưa được cung cấp; loader cells không đủ xác nhận architectures/hyperparameters.'),encoding='utf-8')
    research=[]
    for name in ['S6E11_Deep_Research_2_2026-11-15.md','S6E11_Deep_Research_3_2026-11-16.md']:
        hits=[p/name for p in [ROOT/'references',Path.home()/'Downloads'] if (p/name).exists()]
        if hits:
            p=hits[0];t=p.read_text(encoding='utf-8')
            research.append(dict(path=str(p),sha256=sha256(p),headings=[l for l in t.splitlines() if l.startswith('#')],
                relevant_paragraphs=[x for x in t.split('\n\n') if re.search(r'per.value|hierarch|GLM|init_score|ensemble|stack|pooled|rank.logit',x,re.I)]))
        else:research.append(dict(path=name,status='missing'))
    notebooks=[]
    for p in sorted((ROOT/'notebooks').glob('*.ipynb')):
        if p.name.startswith('16'):continue
        nb=parse_notebook(p)
        notebooks.append(dict(path=str(p.relative_to(ROOT)),sha256=nb['sha256'],cells=nb['cell_count'],
            headings=[dict(cell=c['cell_index'],text=c['source']) for c in nb['cells'] if c['cell_type']=='markdown']))
    publish(OUT/'existing_research_manifest.json',dict(research=research,project_notebooks=notebooks))
    coverage=[]
    terms=dict(PV_A=r'per.value|exact.value',PV_B=r'per.value|exact.value',DIGIT=r'hierarch|leading|digit',JOINT_GLM=r'one.hot|spline|GLM',
        GLM_A=r'GLM|offset|init_score',GLM_B=r'GLM|offset|init_score',GEN_POOL=r'token|hierarch',ORIG=r'original.data|original dataset',
        STACK_A=r'stack|rank.logit',STACK_B=r'stack|hill.climb',LM=r'target.first|GPT',CNN=r'CNN|digit.sequence',TOKEN_A=r'token|BPE',RESIDUAL_MLP=r'residual.MLP|offset',SHALLOW=r'shallow|S2',KNN=r'KNN|nearest.neigh',PLAIN_GLM=r'GLM|logistic|logit|spline')
    for row in methods:
        hits=[dict(path=r['path'],paragraph=p[:550]) for r in research for p in r.get('relevant_paragraphs',[]) if re.search(terms[row['technique_id']],p,re.I)]
        coverage.append(dict(technique=row['technique_id'],classification=row['existing_status'],existing_research=json.dumps(hits[:6],ensure_ascii=False) if hits else 'No matching passage in the audited research excerpts; no claim of prior coverage.',
            existing_experiment=row['difference_from_E00_E15'],public_evidence=f"{row['source_notebook']} cells{row['code_cell_indices']}: {row['source_status']}",what_remains_untested=row['self_reproduction']))
    csv(pd.DataFrame(coverage),OUT/'research_coverage_matrix.csv')
    basic=Path(sys.executable).parents[1]/'Lib/site-packages/lightgbm/basic.py'
    publish(OUT/'init_score_api_evidence.json',dict(lightgbm_version=metadata.version('lightgbm'),installed_basic_py=str(basic),installed_source_sha256=sha256(basic),
        source_notebook='B',cell=74,function='bmargin',verified_expression='z + m.predict(X, raw_score=True)',
        inference='External per-row GLM offset is not part of tree-only Booster prediction. Add it exactly once before sigmoid; store GLM/preprocessors separately.',
        basis='Static inspection of public code, installed Python source and official C++ PredictRaw/ScoreUpdater; no LightGBM fitted in E16.',
        official_urls=['https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.Booster.html',
            'https://raw.githubusercontent.com/lightgbm-org/LightGBM/master/src/boosting/gbdt_prediction.cpp',
            'https://raw.githubusercontent.com/lightgbm-org/LightGBM/master/src/boosting/score_updater.hpp']))
    return manifest


def preflight():
    import unittest
    load_config();OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'input_manifest.json').exists():
        before={str(p.relative_to(ROOT)):sha256(p) for p in ROOT.rglob('*') if p.is_file() and OUT not in p.parents and not any(x in p.parts for x in ['.git','__pycache__','.ipynb_checkpoints'])}
        publish(OUT/'input_manifest.json',before)
    found=source_audit();rows=inventory();csv(pd.DataFrame(rows),OUT/'oof_inventory.csv')
    with (OUT/'test_results.txt').open('w',encoding='utf-8') as log:
        tests=unittest.TextTestRunner(stream=log,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('tests.test_public_methods_audit'))
    publish(OUT/'test_results.json',dict(passed=tests.wasSuccessful(),tests_run=tests.testsRun,errors=[str(x) for x in tests.errors],failures=[str(x) for x in tests.failures],skipped=tests.skipped,estimator_fits=0));assert tests.wasSuccessful()
    if PLAN.exists():verify_plan();return
    inputs={str(ROOT/r['path']):r['source_artifact_sha256'] for r in rows if r['path']}
    for p in ['data/raw/train.csv','configs/experiment10_digit_te_protocol.json','configs/experiment12_catboost_protocol.json',
        'configs/experiment13_tabm_protocol.json','results/evaluations/experiment15_classical_ml/benchmark_protocol.json',
        'results/evaluations/stage2/cv_splits.npz','results/evaluations/stage3a/cv_splits_seed2026.npz']:
        inputs[str(ROOT/p)]=sha256(ROOT/p)
    for r in found.values():
        if r.get('path'):inputs[r['path']]=r['sha256']
    paths=['scripts/run_public_methods_audit.py','src/public_methods_math.py','src/public_methods_sources.py','src/public_methods_reporting.py','tests/test_public_methods_audit.py']
    plan=dict(experiment=16,recipes=recipes(),candidate_counts={'42':28,'2026':20},hard_cap_each_seed=36,clip_epsilon=1e-6,
        sampled_pairs_per_fold=200000,pair_seed=166731,pair_chunk=50000,conditional_min_positive=30,conditional_min_negative=1000,
        groups=['merchant_category','channel','is_foreign_transaction'],no_estimator_fits=True,no_meta_learner=True,no_external_predictions=True,
        seeds=[42,2026],resources=dict(threads=2,sequential=True,start_ram_bytes=START_RAM,min_ram_bytes=MIN_RAM,max_rss_bytes=MAX_RSS,budget_seconds=1800),
        interpretation='Exploratory selection on reused base OOF; no fully nested confirmation, no expected Public AUC forecast.',
        sources={str(ROOT/p):sha256(ROOT/p) for p in paths},inputs=inputs)
    plan['versions']={p:metadata.version(p) for p in ['numpy','pandas','scipy','scikit-learn','lightgbm','psutil']}
    plan['python_executable']=sys.executable
    publish(PLAN,plan);publish(OUT/'plan_manifest.json',dict(sha256=sha256(PLAN)))
    csv(pd.DataFrame([{**r,'members':json.dumps(r['members']),'weights':json.dumps(r['weights'])} for r in plan['recipes']]),OUT/'ensemble_candidate_registry.csv')
    publish(OUT/'run_state.json',dict(status='source_audit_complete' if all(r.get('path') for r in found.values()) else 'blocked_missing_artifacts',analysis_status='not_started',code_complete=True,estimator_fits=0))


def verify_plan():
    plan=read(PLAN);assert sha256(PLAN)==read(OUT/'plan_manifest.json')['sha256']
    assert plan['recipes']==recipes() and plan['hard_cap_each_seed']==36 and plan['no_estimator_fits']
    for path,h in {**plan['sources'],**plan['inputs']}.items():
        if sha256(path)!=h:verify_source_reporting_amendment(path,h)
    for package,version in plan['versions'].items():assert metadata.version(package)==version,package
    return plan


def verify_source_reporting_amendment(path,before):
    """Only source curation/report fixes; frozen score math, recipes, inputs and completed analyses stay intact."""
    import ast
    allowed=['scripts/run_public_methods_audit.py','src/public_methods_sources.py','src/public_methods_reporting.py']
    relative=str(Path(path).relative_to(ROOT)).replace('\\','/');assert relative in allowed
    record=read(OUT/'source_reporting_amendment_01.json');assert record['analysis_plan_sha256']==sha256(PLAN)
    change=record['changes'][relative];assert change['before_sha256']==before and change['after_sha256']==sha256(path)
    archived=ROOT/change['archived_source'];assert sha256(archived)==before
    def funcs(p):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(Path(p).read_text(encoding='utf-8')).body if isinstance(n,ast.FunctionDef)}
    old,new=funcs(archived),funcs(path)
    keep=['parse_notebook','discover_sources'] if relative.endswith('public_methods_sources.py') else [n for n in old if n not in ['verify_plan','source_audit']] if relative.endswith('run_public_methods_audit.py') else []
    for name in keep:assert old[name]==new[name],f'Analysis/source parsing behavior changed: {name}'
    if relative.endswith('run_public_methods_audit.py'):
        def globals_ast(p):return [ast.dump(n,include_attributes=False) for n in ast.parse(Path(p).read_text(encoding='utf-8')).body if not isinstance(n,ast.FunctionDef)]
        assert globals_ast(archived)==globals_ast(path),'Imports/global resource constants changed'


def saved_summary(model,seed):
    if model in ['A1','S2']:
        r=read(ROOT/'results/evaluations/experiment10_digit_te/experiment_summary.json')['seeds'][str(seed)]['A1' if model=='A1' else 'A0']
        return dict(mean_auc=r['mean_cv_auc'],mean_ap=r['mean_ap'],pooled_auc=r['pooled_oof_auc'],pooled_ap=r['pooled_oof_ap'])
    if model=='CB':r=read(ROOT/'results/evaluations/experiment12_catboost/resumed_20261115/experiment_summary.json')['seeds'][str(seed)]['models']['catboost']
    elif model.startswith('D2'):r=read(ROOT/'results/evaluations/experiment13_tabm/full_cv/experiment_summary.json')['seeds'][str(seed)]['models'][model]
    else:
        frame=pd.read_csv(ROOT/'results/evaluations/experiment15_classical_ml/benchmark_summary.csv')
        r=frame[frame.model==('logreg' if model=='LR' else 'xgboost')].iloc[0]
        return dict(mean_auc=float(r.mean_cv_auc),mean_ap=float(r.mean_ap),pooled_auc=float(r.pooled_oof_auc),pooled_ap=float(r.pooled_oof_ap))
    return dict(mean_auc=r['mean_fold_auc'],mean_ap=r['mean_ap'],pooled_auc=r['pooled']['roc_auc'],pooled_ap=r['pooled']['average_precision'])


def fold_provenance(row,p,split):
    model,seed=row['model_id'],int(row['split_seed']);evidence=[]
    if model=='D2':return dict(status='derived_pending_component_check',aggregation='.5D2_42+.5D2_2909')
    for fold in [1,2,3]:
        ti,vi=[split[f'outer_{role}_{fold}'] for role in ['train','valid']]
        if model in ['A1','S2']:
            folder=ROOT/row['source_experiment']/'folds';prefix=f'digit_te_seed{seed}_{fold}' if model=='A1' else f'shallow_4_seed{seed}_{fold}'
            meta_path=folder/(prefix+'.json');prediction=folder/(prefix+'.npy');meta=read(meta_path)
            assert sha256(prediction)==meta['prediction_sha256']
            assert meta['training_samples']==len(ti) and meta['validation_samples']==len(vi)
            assert meta['fold']==fold and meta['seed']==seed
        elif model=='CB':
            base=ROOT/row['source_experiment'];selected=read(base/'experiment_summary.json')['seeds'][str(seed)]['selected_depths'][fold-1]
            prefix=base/'fits'/f'seed{seed}_fold{fold}_refit_depth{selected}'
            meta_path=Path(str(prefix)+'.json');prediction=Path(str(prefix)+'_prediction.npy');meta=read(meta_path)
            assert sha256(prediction)==meta['probability_sha256'] and not meta['eval_set_used']
            assert meta['protocol_sha256']==sha256(ROOT/'configs/experiment12_catboost_protocol.json')
            cache=read(base/'encoding'/f'seed{seed}_fold{fold}_outer.json')['cache_key']
            assert cache['training_index_sha256']==index_hash(ti) and cache['validation_index_sha256']==index_hash(vi)
            assert cache['encoder_protocol_sha256']==sha256(ROOT/'configs/experiment10_digit_te_protocol.json')
        elif model in ['D2_42','D2_2909']:
            learner=int(row['learner_seed']);base=ROOT/row['source_experiment'];folder=base/'fits'/f'D2_split{seed}_fold{fold}_learner{learner}_outer'
            meta_path=folder/'complete.json';prediction=folder/'prediction.npy';meta=read(meta_path)
            assert sha256(prediction)==meta['files']['prediction.npy']
            assert not meta['evaluation_labels_available'] and not meta['outer_early_stopping']
            assert meta['learner_seed']==learner and meta['split_seed']==seed
            cache=ROOT/meta['cache_path'];complete=read(cache/'complete.json')
            assert sha256(cache/'complete.json')==meta['cache_manifest_sha256']
            for name,actual in [('train_index.npy',ti),('valid_index.npy',vi)]:
                assert sha256(cache/name)==complete['files'][name]
                np.testing.assert_array_equal(np.load(cache/name,allow_pickle=False),actual)
            audit=read(cache/'audit.json');assert audit['self_label_excluded'] and not audit['validation_labels_available_to_encoder']
        else:
            name='logreg' if model=='LR' else 'xgboost';folder=ROOT/row['source_experiment']/'fits'/f'{name}_fold{fold}_outer'
            meta_path=folder/'complete.json';prediction=folder/'prediction.npy';meta=read(meta_path)
            assert sha256(prediction)==meta['files']['prediction.npy']
            assert meta['training_index_sha256']==index_hash(ti) and meta['validation_index_sha256']==index_hash(vi)
            assert not meta['validation_labels_in_fit'] and not meta['outer_eval_set_used']
        raw=np.load(prediction,allow_pickle=False).astype(np.float64)
        delta=float(np.max(np.abs(raw-p[vi])));assert delta<1e-12,(model,seed,fold,delta)
        evidence.append(dict(fold=fold,training_index_sha256=index_hash(ti),validation_index_sha256=index_hash(vi),
            metadata_path=str(meta_path.relative_to(ROOT)),metadata_sha256=sha256(meta_path),prediction_path=str(prediction.relative_to(ROOT)),
            prediction_sha256=sha256(prediction),max_difference_vs_oof=delta))
    return dict(status='registered_metadata_and_raw_predictions_verified',folds=evidence)


def score_diagnostics(model,seed,p,y,folds):
    result=[]
    for fold in [0,1,2,3]:
        idx=np.arange(len(y)) if fold==0 else np.flatnonzero(folds==fold)
        q=p[idx];t=y[idx];lp=logit(q)
        ranked=rank_unit(q);original=metrics(t,q)
        for label in [0,1]:
            z=q[t==label];quant=np.quantile(z,[0,.01,.1,.5,.9,.99,1])
            result.append(dict(model_id=model,split_seed=seed,fold=fold,class_label=label,n=len(z),
                score_mean=float(z.mean()),score_std=float(z.std()),q0=quant[0],q01=quant[1],q10=quant[2],q50=quant[3],q90=quant[4],q99=quant[5],q100=quant[6],
                unique_scores=int(np.unique(z).size),duplicate_score_fraction=1-float(np.unique(z).size)/len(z),
                clipped_lower=int((z<1e-6).sum()),clipped_upper=int((z>1-1e-6).sum()),
                logit_mean=float(logit(z).mean()),logit_std=float(logit(z).std()),
                original_auc=original['roc_auc'],after_clipped_logit_auc=metrics(t,lp)['roc_auc'],rank_auc=metrics(t,ranked)['roc_auc']))
    return result


def analyse_seed(seed,check):
    plan=verify_plan();folder=OUT/f'seed{seed}';folder.mkdir(exist_ok=True)
    inventory_rows=pd.read_csv(OUT/'oof_inventory.csv',keep_default_na=False).to_dict('records')
    truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud',*plan['groups']]);y=truth.is_fraud.to_numpy(dtype=np.uint8)
    split=splits(seed);verify_splits(split,read(ROOT/'configs/experiment10_digit_te_protocol.json')['split_hashes'][str(seed)],len(truth))
    fold=np.zeros(len(y),dtype=np.uint8)
    for f in [1,2,3]:fold[split[f'outer_valid_{f}']]=f
    predictions={};recomputed=[];audit=[];scales=[];base_folds=[]
    for row in inventory_rows:
        if int(row['split_seed'])!=seed:continue
        check();model=row['model_id']
        try:
            assert row['prediction_type']=='self_generated_oof' and row['path'],'Missing self-generated OOF'
            assert sha256(ROOT/row['path'])==row['source_artifact_sha256'],'OOF artifact hash mismatch'
            frame=pd.read_csv(ROOT/row['path'],float_precision='round_trip')
            if 'learner_seed' in frame and model.startswith('D2_'):learner=int(row['learner_seed'])
            else:learner=None
            aligned=align_oof(frame,truth,split,seed,'logreg' if model=='LR' else 'xgboost' if model=='XGB' else None,learner)
            p=aligned.prediction.to_numpy(dtype=np.float64,copy=True)
            provenance=fold_provenance(row,p,split)
            per=[]
            for f in [1,2,3]:
                vi=split[f'outer_valid_{f}'];r=dict(model_id=model,split_seed=seed,fold=f,n=len(vi),positives=int(y[vi].sum()),**metrics(y[vi],p[vi]))
                per.append(r);base_folds.append(r)
            pooled=metrics(y,p);expected=saved_summary(model,seed)
            actual=dict(mean_auc=float(np.mean([r['roc_auc'] for r in per])),mean_ap=float(np.mean([r['average_precision'] for r in per])),pooled_auc=pooled['roc_auc'],pooled_ap=pooled['average_precision'])
            diff=max(abs(actual[k]-expected[k]) for k in expected);assert diff<1e-10,(model,seed,actual,expected)
            recomputed.append(dict(model_id=model,split_seed=seed,**actual,maximum_saved_metric_difference=diff,mean_minus_pooled_auc=actual['mean_auc']-actual['pooled_auc']))
            predictions[model]=p;scales.extend(score_diagnostics(model,seed,p,y,fold))
            audit.append(dict(model_id=model,split_seed=seed,passed=True,rows=len(frame),source_sha256=row['source_artifact_sha256'],data_sha256=sha256(ROOT/'data/raw/train.csv'),provenance=provenance))
            del frame,aligned;gc.collect()
        except Exception as exc:audit.append(dict(model_id=model,split_seed=seed,passed=False,error=repr(exc),traceback=traceback.format_exc()))
    if all(k in predictions for k in ['D2','D2_42','D2_2909']):
        delta=float(np.max(np.abs(predictions['D2']-(predictions['D2_42']+predictions['D2_2909'])/2)))
        assert delta<1e-12,'TabM aggregation mismatch'
        next(r for r in audit if r['model_id']=='D2')['aggregation_parity']=delta
        next(r for r in audit if r['model_id']=='D2')['provenance']['status']='arithmetic_mean_of_two_independently_verified_learner_oof'
    elif 'D2' in predictions:
        del predictions['D2']
        next(r for r in audit if r['model_id']=='D2').update(passed=False,error='Raw learner component missing/invalid; derived D2 excluded from ensembles.')
    csv(pd.DataFrame(recomputed),folder/'recomputed_metrics.csv');csv(pd.DataFrame(base_folds),folder/'base_fold_metrics.csv')
    csv(pd.DataFrame(scales),folder/'score_scale_diagnostics.csv');publish(folder/'oof_audit.json',dict(split_seed=seed,models=audit,all_passed=all(r['passed'] for r in audit)))
    if 'A1' not in predictions:raise RuntimeError('A1 OOF unavailable/invalid; cannot compare ensembles')
    # Scale-only TabM diagnostic: normalization uses no labels, retains each fold ranking.
    normalization=[]
    for model,p in predictions.items():
        normalized=np.zeros(len(y))
        for f in [1,2,3]:
            vi=split[f'outer_valid_{f}'];normalized[vi]=rank_unit(p[vi])
            assert abs(metrics(y[vi],p[vi])['roc_auc']-metrics(y[vi],normalized[vi])['roc_auc'])<1e-12
        normalization.append(dict(model_id=model,split_seed=seed,pooled_auc_before=metrics(y,p)['roc_auc'],pooled_auc_after=metrics(y,normalized)['roc_auc'],
            interpretation='diagnostic_only: same within-fold ranking; pooled change reflects cross-fold scale, not improved learner.',test_transform='No deployment-equivalent per-fold CDF available.'))
    csv(pd.DataFrame(normalization),folder/'fold_normalization_diagnostic.csv')
    ranks={k:rank_unit(p) for k,p in predictions.items()};diversity=[];pairs=[];groups=[]
    for i,a in enumerate(predictions):
        for b in list(predictions)[i+1:]:
            check();diversity.append(dict(split_seed=seed,model_a=a,model_b=b,pearson=float(np.corrcoef(predictions[a],predictions[b])[0,1]),spearman=float(np.corrcoef(ranks[a],ranks[b])[0,1])))
    for f in [1,2,3]:
        vi=split[f'outer_valid_{f}'];pos,neg=sampled_pairs(y,vi,plan['sampled_pairs_per_fold'],plan['pair_seed']+seed*3+f)
        for model,p in predictions.items():
            if model!='A1':pairs.append(dict(split_seed=seed,fold=f,challenger=model,**pair_diagnostic(predictions['A1'],p,pos,neg,plan['pair_chunk'])))
    for column in plan['groups']:
        for value in truth[column].unique():
            idx=np.flatnonzero(truth[column].to_numpy()==value);positive=int(y[idx].sum())
            if positive<plan['conditional_min_positive'] or len(idx)-positive<plan['conditional_min_negative']:continue
            for model,p in predictions.items():groups.append(dict(split_seed=seed,column=column,value=str(value),model_id=model,n=len(idx),positives=positive,roc_auc=metrics(y[idx],p[idx])['roc_auc'],scope='pooled conditional diagnostic; not a selection stratum'))
    csv(pd.DataFrame(diversity),folder/'model_diversity.csv');csv(pd.DataFrame(pairs),folder/'pair_disagreements.csv');csv(pd.DataFrame(groups),folder/'conditional_auc.csv')
    # Bounded recipes were frozen before any local blend scores were calculated.
    transformed={'probability':predictions,'rank':ranks};fold_metrics=[];comparison=[]
    base={f:metrics(y[fold==f],predictions['A1'][fold==f]) for f in [1,2,3]}
    for recipe in plan['recipes']:
        if seed==2026 and recipe['pool']=='extended42':continue
        if not all(m in predictions for m in recipe['members']):continue
        check();space=recipe['space']
        if space not in transformed:transformed[space]={k:score_transform(p,space) for k,p in predictions.items()}
        p=blend_transformed([transformed[space][m] for m in recipe['members']],recipe['weights'],space);per=[]
        for f in [1,2,3]:
            idx=fold==f;scores=metrics(y[idx],p[idx]);delta=scores['roc_auc']-base[f]['roc_auc']
            r=dict(recipe_id=recipe['recipe_id'],split_seed=seed,fold=f,**scores,delta_auc=delta,delta_ap=scores['average_precision']-base[f]['average_precision']);per.append(r);fold_metrics.append(r)
        pooled=metrics(y,p)
        comparison.append(dict(recipe_id=recipe['recipe_id'],split_seed=seed,pool=recipe['pool'],space=space,status=recipe['status'],members=json.dumps(recipe['members']),weights=json.dumps(recipe['weights']),
            mean_auc=float(np.mean([r['roc_auc'] for r in per])),mean_ap=float(np.mean([r['average_precision'] for r in per])),
            mean_delta_auc=float(np.mean([r['delta_auc'] for r in per])),worst_fold_delta=float(min(r['delta_auc'] for r in per)),positive_folds=sum(r['delta_auc']>0 for r in per),
            pooled_auc=pooled['roc_auc'],pooled_ap=pooled['average_precision'],final_submission_eligible=False,confirmed_improvement=False))
    assert len(comparison)<=36
    csv(pd.DataFrame(fold_metrics),folder/'ensemble_fold_metrics.csv');csv(pd.DataFrame(comparison),folder/'ensemble_comparison.csv')
    files={q.name:sha256(q) for q in folder.iterdir() if q.is_file() and q.name!='complete.json'}
    publish(folder/'complete.json',dict(split_seed=seed,plan_sha256=sha256(PLAN),models=len(predictions),candidates=len(comparison),all_oof_passed=all(r['passed'] for r in audit),files=files,estimator_fits=0))
    print('Completed analysis seed',seed,'models',len(predictions),'recipes',len(comparison),flush=True)


def verified_seed(seed):
    folder=OUT/f'seed{seed}';record=read(folder/'complete.json')
    assert record['plan_sha256']==sha256(PLAN) and record['split_seed']==seed and record['estimator_fits']==0
    assert record['candidates']<=36
    for name,h in record['files'].items():assert sha256(folder/name)==h,name
    return record


def analysis_watchdog(job,folder,stop):
    writer=None
    try:
        writer=JsonlWriter(folder/'worker_resources.jsonl')
        while not stop.is_set():
            state=sample();parent=psutil.Process(job['parent_pid'])
            assert parent.create_time()==job['parent_create_time'],'Supervisor PID reused'
            heartbeat=last_jsonl(folder/'supervisor_resources.jsonl');reason=guard_reason(state)
            if time.time()-heartbeat['time_unix']>5:reason='Supervisor heartbeat stale'
            state['violation']=reason;writer.write(state)
            if reason:
                publish(folder/'worker_failure.json',dict(status='resource_blocked',reason=reason,sample=state));writer.close();os._exit(70)
            stop.wait(.5)
    except BaseException as exc:
        try:publish(folder/'worker_failure.json',dict(status='runtime_blocked',reason=repr(exc)))
        finally:
            if writer is not None:writer.close()
            os._exit(71)
    finally:
        if writer is not None:writer.close()


def worker(job_path):
    verify_plan();job=read(job_path);folder=Path(job['folder']);assert folder.parent==OUT/'analysis_sessions'
    if os.name=='nt':psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    stop=threading.Event();thread=threading.Thread(target=analysis_watchdog,args=(job,folder,stop),daemon=True);thread.start()
    def check():
        if not thread.is_alive():raise RuntimeError('Analysis watchdog died')
        reason=guard_reason(sample())
        if reason:raise MemoryError(reason)
    try:
        with threadpool_limits(limits=2):analyse_seed(job['seed'],check)
    except BaseException as exc:
        publish(folder/'worker_error.json',dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()));raise
    finally:stop.set();thread.join(timeout=5)


def run():
    import uuid
    if not PLAN.exists():preflight()
    plan=verify_plan();sessions=read(OUT/'analysis_ledger.json') if (OUT/'analysis_ledger.json').exists() else []
    for seed in [42,2026]:
        if (OUT/f'seed{seed}/complete.json').exists():verified_seed(seed);print('Verified completed analysis; skip seed',seed,flush=True);continue
        probe=sample();reason=guard_reason(probe,start=True);publish(OUT/f'resource_probe_seed{seed}.json',dict(probe,reason=reason))
        remaining=plan['resources']['budget_seconds']-sum(r.get('wall_seconds',0) for r in sessions)
        if reason or remaining<=0:
            publish(OUT/'run_state.json',dict(status='code_ready_analysis_pending',analysis_status='resource_blocked' if reason else 'budget_blocked',reason=reason or 'Analysis active budget exhausted',completed_seeds=[s for s in [42,2026] if (OUT/f'seed{s}/complete.json').exists()],code_complete=True,estimator_fits=0));return
        folder=OUT/'analysis_sessions'/uuid.uuid4().hex;folder.mkdir(parents=True)
        job=dict(folder=str(folder),seed=seed,parent_pid=os.getpid(),parent_create_time=psutil.Process().create_time())
        publish(folder/'job.json',job)
        result=supervise_pilot(folder,[sys.executable,'-B','-X','utf8',str(Path(__file__)),'--analysis-worker',str(folder/'job.json')],total_seconds=remaining)
        sessions.append(dict(seed=seed,folder=str(folder.relative_to(ROOT)),**result));publish(OUT/'analysis_ledger.json',sessions)
        if result['reason'] or result['exit_code']:
            failure=read(folder/'worker_failure.json') if (folder/'worker_failure.json').exists() else read(folder/'worker_error.json') if (folder/'worker_error.json').exists() else result
            publish(OUT/'run_state.json',dict(status='code_ready_analysis_pending',analysis_status='resource_blocked' if any(t in str(failure) for t in ['RAM','RSS','resource_blocked']) else 'runtime_blocked',reason=failure,code_complete=True,estimator_fits=0));return
        verified_seed(seed)
    passed=all(verified_seed(seed)['all_oof_passed'] for seed in [42,2026])
    source_ok=all(r.get('path') for r in read(OUT/'public_sources_manifest.json').values())
    publish(OUT/'run_state.json',dict(status='analysis_complete_exploratory' if passed and source_ok else 'blocked_missing_artifacts',
        source_audit_complete=source_ok,oof_audit_complete=passed,completed_seeds=[42,2026],code_complete=True,estimator_fits=0,confirmed_improvement=False,incumbent='A1_unchanged'))


def aggregate():
    audits=[];completed=[]
    names=['recomputed_metrics','base_fold_metrics','score_scale_diagnostics','fold_normalization_diagnostic','model_diversity','pair_disagreements','conditional_auc','ensemble_fold_metrics','ensemble_comparison']
    for seed in [42,2026]:
        if (OUT/f'seed{seed}/complete.json').exists():
            verified_seed(seed);completed.append(seed);audits.extend(read(OUT/f'seed{seed}/oof_audit.json')['models'])
    for name in names:
        frames=[pd.read_csv(OUT/f'seed{s}/{name}.csv') for s in completed if (OUT/f'seed{s}/{name}.csv').exists()]
        if frames:csv(pd.concat(frames,ignore_index=True),OUT/(name+'.csv'))
    if audits:
        publish(OUT/'oof_audit.json',dict(models=audits,all_passed=all(r['passed'] for r in audits),estimator_fits=0))
        inventory_frame=pd.read_csv(OUT/'oof_inventory.csv',keep_default_na=False)
        for audit in audits:
            at=(inventory_frame.model_id==audit['model_id'])&(inventory_frame.split_seed==audit['split_seed'])
            inventory_frame.loc[at,'provenance_status']='self_generated_oof_verified' if audit['passed'] else 'audit_failed_excluded'
            inventory_frame.loc[at,'status']='audit_passed' if audit['passed'] else 'audit_failed'
        csv(inventory_frame,OUT/'oof_inventory.csv')
    selection=dict(status='exploratory_only',confirmed_improvement=False,incumbent='A1_unchanged',submission_created=False,
        recipe_selection_scope='Previously reused global OOF; no independent nested confirmation. Rank recipes diagnostic_only.',next_step='proceed_experiment17')
    if (OUT/'ensemble_comparison.csv').exists():
        results=pd.read_csv(OUT/'ensemble_comparison.csv');leaders=[]
        for seed in completed:
            rows=results[results.split_seed==seed].sort_values(['mean_delta_auc','recipe_id'],ascending=[False,True]);leaders.append(rows.iloc[0].to_dict())
        common=results[results.pool=='common42_2026'];robust=[]
        for recipe,rows in common.groupby('recipe_id'):
            if set(rows.split_seed)=={42,2026}:robust.append(dict(recipe_id=recipe,minimum_seed_gain=float(rows.mean_delta_auc.min()),average_seed_gain=float(rows.mean_delta_auc.mean()),space=rows.iloc[0]['space']))
        selection.update(best_each_seed=leaders,common_seed_comparison=sorted(robust,key=lambda r:(-r['minimum_seed_gain'],r['recipe_id'])))
    publish(OUT/'selection_manifest.json',selection)
    sessions=read(OUT/'analysis_ledger.json') if (OUT/'analysis_ledger.json').exists() else []
    samples=[]
    for session in sessions:
        path=ROOT/session['folder']/'supervisor_resources.jsonl'
        if path.exists():
            for line in path.read_bytes().splitlines():
                try:samples.append(json.loads(line))
                except json.JSONDecodeError:continue
    publish(OUT/'resource_usage.json',dict(analysis_sessions=sessions,active_seconds=sum(r['wall_seconds'] for r in sessions),
        peak_combined_rss_bytes=max([r['rss_bytes'] for r in samples],default=None),minimum_available_ram_bytes=min([r['available_ram_bytes'] for r in samples],default=None),
        samples=len(samples),cpu_threads=2,sequential=True,estimator_fits=0,analysis_budget_seconds=1800,sampling_seconds=.25))


def report():
    from src.public_methods_reporting import render
    if not (OUT/'public_sources_manifest.json').exists():source_audit()
    if PLAN.exists():verify_plan();aggregate()
    render(ROOT,OUT)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ['preflight','run','report']:parser.add_argument('--'+flag,action='store_true')
    parser.add_argument('--analysis-worker',type=Path,help=argparse.SUPPRESS);args=parser.parse_args(argv)
    if args.analysis_worker:worker(args.analysis_worker);return
    if not any([args.preflight,args.run,args.report]):parser.error('Specify --preflight, --run or --report')
    with Lock():
        if args.preflight:preflight()
        if args.run:
            try:run()
            finally:report()
        elif args.report:report()


if __name__=='__main__':main()
