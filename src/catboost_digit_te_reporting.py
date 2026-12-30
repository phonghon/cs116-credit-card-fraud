"""Experiment12: saved OOF evaluation, fixed blend/bootstrap, reports; không fit."""
import gc
import io
import json
from pathlib import Path
import time
import unittest
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import nbformat
from src.common import ROOT, save_json, sha256
from src.catboost_digit_te import OUT, PROTOCOL, blend, metrics, practical_gate, bootstrap_seed


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def validate():
    from scripts.run_catboost_digit_te_cv import verify_fit,verify_frozen_sources,resolve_fit_prefix,operational_amendment
    from scripts import run_catboost_digit_te as old
    protocol=read(PROTOCOL)
    verify_frozen_sources(protocol)
    for package,version in protocol['versions'].items():
        if old.metadata.version(package)!=version:raise ValueError('Package version changed')
    if sha256(PROTOCOL)!=read(OUT/'protocol_manifest.json')['sha256']:raise ValueError('Protocol hash changed')
    ledger=read(OUT/'fit_ledger.json')
    amendment=operational_amendment();completed=[r for r in ledger if r['status']=='complete']
    if len(ledger)>amendment['maximum_allowed_total_attempts'] or len(completed)!=18 or len({r['fit_id'] for r in completed})!=18:
        raise ValueError('Missing18 valid completed fits / attempt cap')
    truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud'])
    phases=0
    for seed in [42,2026]:
        splits,_,_=old.reference_s2(seed)
        rows=[read(OUT/f'checkpoints/seed{seed}_fold{fold}.json') for fold in [1,2,3]]
        oof=pd.read_csv(OUT/f'oof_catboost_seed{seed}.csv')
        old.validate_alignment(oof,truth,splits,rows)
        for row in rows:
            fold=row['fold']
            if row['protocol_sha256']!=sha256(PROTOCOL) or not row['convergence_valid']:raise ValueError('Fold validity/hash')
            for fit_id in row['fits']:
                prefix=resolve_fit_prefix(OUT/'fits'/fit_id)
                fitted=verify_fit(prefix,sha256(PROTOCOL))
                before=read(str(prefix)+'_before_fit.json');job=read(str(prefix)+'_job.json')
                if fitted['payload_sha256']!=sha256(str(prefix)+'_job.json'):raise ValueError('Payload hash')
                if before['feature_names']!=protocol['features']:raise ValueError('Feature order')
                if before['parameters']!=job['params']:raise ValueError('Model parameters changed')
                if fitted['mode']=='refit':
                    if before['evaluation_labels_available'] or fitted['eval_set_used']:raise ValueError('Outer eval_set leakage')
                    if fitted['tree_count']!=row['rounds']:raise ValueError('Refit rounds')
                elif not fitted['converged'] or fitted['tree_count']!=fitted['best_iteration_index']+1:
                    raise ValueError('Inner convergence/off-by-one')
            for meta in row['encoding']:
                if sha256(meta['data_path'])!=meta['data_sha256'] or sha256(meta['integrity_path'])!=meta['integrity_sha256']:raise ValueError('Encoding cache changed')
                proof=read(meta['integrity_path']);phase='inner' if 'inner' in meta['data_path'] else 'outer'
                ti,vi=(splits[f'{phase}_{which}_{fold}'] for which in ['train','valid'])
                if proof['training_index_sha256']!=meta['cache_key']['training_index_sha256'] or proof['validation_index_sha256']!=meta['cache_key']['validation_index_sha256']:raise ValueError('Encoding population changed')
                if proof['training_index_sha256']!=old.index_hash(ti) or proof['validation_index_sha256']!=old.index_hash(vi):raise ValueError('Wrong saved partitions')
                if not proof['self_label_excluded'] or not proof['encoded_once'] or proof['validation_labels_available_to_encoder']:raise ValueError('Leakage proof')
                if sha256(meta['assignments_path'])!=proof['assignments_sha256']:raise ValueError('Encoding assignments changed')
                assignments=np.load(meta['assignments_path'])
                for part in proof['encoder_folds']:
                    fit=ti[assignments!=part['encoding_fold']];hold=ti[assignments==part['encoding_fold']]
                    if part['fit_global_index_sha256']!=old.index_hash(fit) or part['held_out_global_index_sha256']!=old.index_hash(hold):raise ValueError('Crossfit complement mismatch')
                    if abs(part['prior']-truth.is_fraud.to_numpy()[fit].mean())>1e-15:raise ValueError('Wrong complement prior')
                phases+=1
    return dict(valid=True,folds=6,main_fits=18,encoding_phases=phases,source_hashes_verified=True,protocol_sha256=sha256(PROTOCOL))


def describe(p):
    return dict(mean=float(np.mean(p)),std=float(np.std(p)),minimum=float(np.min(p)),
        p01=float(np.quantile(p,.01)),p50=float(np.quantile(p,.5)),p99=float(np.quantile(p,.99)),maximum=float(np.max(p)))


def diversity(part,seed,fold):
    a,c=part.a1.to_numpy(),part.catboost.to_numpy();y=part.y_true.to_numpy()
    rank_a=pd.Series(a).rank(method='average',pct=True).to_numpy()
    rank_c=pd.Series(c).rank(method='average',pct=True).to_numpy()
    k=max(1,int(np.ceil(len(part)*.01)))
    topa=np.zeros(len(part),dtype=bool);topc=topa.copy()
    topa[np.argsort(a)[-k:]]=True;topc[np.argsort(c)[-k:]]=True
    result=dict(seed=seed,fold=fold,pearson=float(pearsonr(a,c).statistic),spearman=float(spearmanr(a,c).statistic),
        mean_absolute_percentile_rank_difference=float(np.mean(np.abs(rank_a-rank_c))),
        positive_mean_rank_change_cat_minus_a1=float(np.mean(rank_c[y==1]-rank_a[y==1])),
        top_1pct_count=k,top_1pct_overlap=int((topa&topc).sum()),
        a1_only_highrisk_fraud=int((topa&~topc&(y==1)).sum()),a1_only_highrisk_nonfraud=int((topa&~topc&(y==0)).sum()),
        cat_only_highrisk_fraud=int((topc&~topa&(y==1)).sum()),cat_only_highrisk_nonfraud=int((topc&~topa&(y==0)).sum()))
    for label in [0,1]:
        keep=y==label
        result[f'pearson_class{label}']=float(pearsonr(a[keep],c[keep]).statistic)
        result[f'spearman_class{label}']=float(spearmanr(a[keep],c[keep]).statistic)
    return result


def pair_diagnostics(part,seed,fold):
    # Preregistered sample, no Cartesian pair matrix.
    rng=np.random.default_rng(120042)
    y=part.y_true.to_numpy();positive=np.flatnonzero(y==1);negative=np.flatnonzero(y==0)
    pos=rng.choice(positive,100000,replace=True);neg=rng.choice(negative,100000,replace=True)
    correctness=[]
    for name in ['a1','catboost','blend']:
        p=part[name].to_numpy();correctness.append((p[pos]>p[neg]).astype(float)+.5*(p[pos]==p[neg]))
    a,c,b=correctness
    return dict(seed=seed,fold=fold,pairs=100000,rng_seed=120042,a1_pair_auc=float(a.mean()),catboost_pair_auc=float(c.mean()),
        blend_pair_auc=float(b.mean()),cat_repairs_a1_error=int(((a<1)&(c>a)).sum()),
        cat_worsens_a1_pair=int((c<a).sum()),both_strictly_wrong=int(((a==0)&(c==0)).sum()),
        blend_improves_a1=int((b>a).sum()),blend_worsens_a1=int((b<a).sum()))


def evaluate():
    from scripts.run_catboost_digit_te_cv import memory_check
    verification=validate();save_json(OUT/'validation.json',verification)
    all_rows=[];correlations=[];pairs=[];distributions={};summaries={};bootstrap={};importance=[]
    for seed in [42,2026]:
        a1=pd.read_csv(ROOT/f'results/evaluations/experiment10_digit_te/oof_digit_te_seed{seed}.csv')
        cb=pd.read_csv(OUT/f'oof_catboost_seed{seed}.csv')
        keys=['row_index','id','fold','y_true']
        if not np.array_equal(a1[keys],cb[keys]):raise ValueError('A1/CatBoost alignment')
        merged=a1.rename(columns={'prediction':'a1'}).merge(cb.rename(columns={'prediction':'catboost'}),on=keys,how='inner',validate='one_to_one',sort=False)
        if len(merged)!=699960 or not np.array_equal(merged.id,a1.id):raise ValueError('Join lost/reordered rows')
        merged['blend']=blend(merged.a1,merged.catboost)
        blend_path=OUT/f'oof_blend_seed{seed}.csv'
        output=merged[keys].copy();output['prediction']=merged.blend
        if blend_path.exists():
            saved=pd.read_csv(blend_path)
            if not np.array_equal(saved[keys],output[keys]):raise ValueError('Saved blend alignment')
            np.testing.assert_allclose(saved.prediction,output.prediction,rtol=0,atol=1e-15)
        else:output.to_csv(blend_path,index=False)
        seed_rows=[]
        for fold in [1,2,3]:
            part=merged.loc[merged.fold==fold];row=dict(seed=seed,fold=fold)
            for model in ['a1','catboost','blend']:
                row.update({f'{model}_{key}':value for key,value in metrics(part.y_true,part[model]).items()})
            row.update(delta_auc=row['blend_roc_auc']-row['a1_roc_auc'],delta_ap=row['blend_average_precision']-row['a1_average_precision'],
                cat_delta_auc=row['catboost_roc_auc']-row['a1_roc_auc'],cat_delta_ap=row['catboost_average_precision']-row['a1_average_precision'])
            checkpoint=read(OUT/f'checkpoints/seed{seed}_fold{fold}.json')
            row.update(depth=checkpoint['depth'],rounds=checkpoint['rounds'],training_auc=checkpoint['training_auc'],
                train_validation_auc_gap=checkpoint['train_validation_auc_gap'],converged=True)
            seed_rows.append(row);all_rows.append(row)
            correlations.append(diversity(part,seed,fold));pairs.append(pair_diagnostics(part,seed,fold))
            outer=read(OUT/f'fits/seed{seed}_fold{fold}_refit_depth{checkpoint["depth"]}.json')
            for name,value in zip(read(PROTOCOL)['features'],outer['feature_importance']):
                importance.append(dict(seed=seed,fold=fold,feature=name,importance=value,group='TE' if name.startswith('digit_te__') else 'original'))
        correlations.append(diversity(merged,seed,'pooled'))
        distributions[str(seed)]={model:describe(merged[model].to_numpy()) for model in ['a1','catboost','blend']}
        values=pd.DataFrame(seed_rows);models={}
        for model in ['a1','catboost','blend']:
            models[model]=dict(mean_fold_auc=float(values[f'{model}_roc_auc'].mean()),std_fold_auc=float(values[f'{model}_roc_auc'].std(ddof=1)),
                mean_ap=float(values[f'{model}_average_precision'].mean()),pooled=metrics(merged.y_true,merged[model]))
        summaries[str(seed)]=dict(models=models,mean_delta_auc=float(values.delta_auc.mean()),
            pooled_delta_auc=models['blend']['pooled']['roc_auc']-models['a1']['pooled']['roc_auc'],
            positive_folds=int((values.delta_auc>0).sum()),worst_delta_auc=float(values.delta_auc.min()),
            cat_mean_delta_auc=float(values.cat_delta_auc.mean()),cat_positive_folds=int((values.cat_delta_auc>0).sum()),
            selected_depths=values.depth.tolist(),selected_rounds=values.rounds.tolist(),
            mean_train_validation_auc_gap=float(values.train_validation_auc_gap.mean()))
        # Save observed point estimates before expensive diagnostics; no fitting/tuning.
        save_json(OUT/'point_estimates.json',summaries)
        bootstrap_input=dict(a1_sha256=sha256(ROOT/f'results/evaluations/experiment10_digit_te/oof_digit_te_seed{seed}.csv'),
            catboost_sha256=sha256(OUT/f'oof_catboost_seed{seed}.csv'),blend_sha256=sha256(blend_path),protocol_sha256=sha256(PROTOCOL))
        meta_path=OUT/f'bootstrap_seed{seed}_input.json'
        if meta_path.exists() and read(meta_path)!=bootstrap_input:raise ValueError('Bootstrap inputs changed')
        save_json(meta_path,bootstrap_input)
        start=time.perf_counter()
        def check():
            memory_check()
            if time.perf_counter()-start>900:raise TimeoutError('Bootstrap900s/seed diagnostic budget')
        bootstrap[str(seed)]=bootstrap_seed(merged,OUT/f'bootstrap_seed{seed}_checkpoint.json',replicates=2000,check=check)
        save_json(OUT/'paired_bootstrap.json',bootstrap)
        del a1,cb,merged,output;gc.collect()
    pd.DataFrame(all_rows).to_csv(OUT/'primary_blend_results.csv',index=False)
    pd.DataFrame(all_rows).to_csv(OUT/'fold_results.csv',index=False)
    pd.DataFrame(all_rows)[['seed','fold','a1_roc_auc','catboost_roc_auc','cat_delta_auc','a1_average_precision','catboost_average_precision','cat_delta_ap']].to_csv(OUT/'standalone_comparison.csv',index=False)
    pd.DataFrame(correlations).to_csv(OUT/'prediction_correlation.csv',index=False)
    pd.DataFrame(pairs).to_csv(OUT/'ranking_diagnostics.csv',index=False)
    pd.DataFrame(importance).to_csv(OUT/'feature_importance.csv',index=False)
    save_json(OUT/'prediction_distributions.json',distributions)
    gate=practical_gate(summaries)
    status=gate['status']
    if not gate['passed']:
        secondary=all(s['cat_mean_delta_auc']>=.0005 and s['cat_positive_folds']>=2 for s in summaries.values())
        status='standalone_secondary_positive_primary_not_selected' if secondary else 'not_selected'
    summary=dict(seeds=summaries,selection=gate,status=status,primary='Fixed probability0.50 A1+0.50 CatBoost',
        secondary='CatBoost standalone only',protocol_sha256=sha256(PROTOCOL),
        limitations='Repeated development folds; bootstrap conditional on predictions, not retraining variability/selection bias/shift; two seeds not independent datasets')
    save_json(OUT/'experiment_summary.json',summary)
    # Fit/convergence accounting from actual worker checkpoints, not inferred scores.
    inner=[];convergence=[]
    ledger=read(OUT/'fit_ledger.json')
    for row in ledger:
        if row['status']!='complete':continue
        fit=read(Path(row.get('artifact_prefix',str(OUT/'fits'/row['fit_id']))).with_suffix('.json'))
        common=dict(seed=row['seed'],fold=row['fold'],mode=row['mode'],depth=row['depth'],tree_count=fit['tree_count'],
            evaluated_iterations=fit['evaluated_iterations'],stop_reason=fit['stop_reason'],training_seconds=fit['training_seconds'],
            worker_wall_seconds=row['worker_wall_seconds'])
        convergence.append(common)
        if row['mode']=='inner':inner.append(dict(common,best_iteration_index=fit['best_iteration_index'],best_auc=fit['best_auc'],converged=fit['converged']))
    pd.DataFrame(inner).to_csv(OUT/'inner_selection.csv',index=False)
    pd.DataFrame(convergence).to_csv(OUT/'convergence_diagnostics.csv',index=False)
    completed=[r for r in ledger if r['status']=='complete']
    save_json(OUT/'resource_usage.json',dict(main_fits=len(completed),main_attempts=len(ledger),inner_fits=12,outer_refits=6,smoke_fits=3,
        total_training_seconds=float(sum(row['training_seconds'] for row in convergence)),
        cumulative_worker_wall_seconds=float(sum(row['worker_wall_seconds'] for row in ledger)),
        peak_combined_rss_mib=max(row['peak_combined_rss_mib'] for row in completed),
        peak_combined_private_mib=max(row['peak_combined_private_mib'] for row in completed),
        minimum_available_mib=min(row['minimum_available_mib'] for row in completed),
        per_fit_limit_seconds=600,cumulative_limit_seconds=10800,poll_seconds=.2,combined_parent_worker=True))
    stream=io.StringIO()
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('tests.test_catboost_digit_te_cv.CompletedTests'))
    (OUT/'completed_tests.txt').write_text(stream.getvalue(),encoding='utf-8')
    previous=read(OUT/'pretraining_tests.json')
    save_json(OUT/'test_results.json',dict(passed=result.wasSuccessful() and previous['passed'],
        tests_run=previous['tests_run']+result.testsRun,failures=previous['failures']+len(result.failures),
        errors=previous['errors']+len(result.errors),skipped=previous['skipped']+len(result.skipped),additional_model_fits=0))
    if not result.wasSuccessful():raise ValueError('Completed tests failed')
    save_json(OUT/'run_state.json',dict(status='complete',decision=status,main_catboost_fits=18,main_attempts=len(ledger),smoke_fits=3,
        a1_fits=0,full_oof_valid=True,bootstrap_replicates_each_seed=2000,confirmation_executed=False,submission_created=False,protocol_sha256=sha256(PROTOCOL)))
    return summary


def report():
    state=read(OUT/'run_state.json')
    pre=read(OUT/'preflight.json');protocol=read(PROTOCOL)
    complete=(OUT/'experiment_summary.json').exists() and state['status']=='complete'
    ledger=read(OUT/'fit_ledger.json') if (OUT/'fit_ledger.json').exists() else []
    summary=read(OUT/'experiment_summary.json') if complete else None
    text='# Experiment12 — CatBoost Shallow + Digit-Key TE + Fixed A1 Blend\n\nNgày15/11/2026, Asia/Saigon. Status: **'+state['status']+'**.\n\n'
    text+='## A. Preflight Verification\n\nCatBoost1.2.10; đúng PythonD:\\UIT\\.venvs\\ml-gpu\\Scripts\\python.exe. Hai A1 OOF đủ699.960rows/seed, IDs/targets/folds/inner partitions khớp; metrics tái tính khớp1e-12. Encoder Exp10/hash/keyrules/m20/K5/seed731 không đổi. Raw schema24+18,5 native categoricals giữ raw strings; original numeric/boolean semantics giữ nguyên. Exp10/11 manifests95/72 verified.\n\n'
    text+='Full Deep Research2.0 chưa có trong local project/attachments khi bắt đầu; thiết kế dựa planned_protocol.json và yêu cầu explicit người dùng, không suy thêm model variants. Xem preflight.json.\n\n'
    text+='## B. Locked Experimental Protocol\n\nProtocol SHA256: `'+sha256(PROTOCOL)+'`. Lock trước main fit. CPU2/Plain/SymmetricTree,depth2/4,LR0.05,l2=3,cap6000,patience200,bootstrapNo,random_strength1,seed42,border128,one_hot2,max_ctr1,used_ram_limit3gb. Không class weighting. Full resolved smoke/default params và projection main được lưu trước training; từng worker ghi explicit params trước fit và actual resolved sau fit. Native default counter_calc_method=SkipTest.\n\n'
    text+='Depth dựa inner bestAUC; tolerance1e-5 ưu tiên depth2. Refit rounds=best_index+1,không scaling; cả hai inner candidates phải early-stop hợp lệ trướccap. Rebuild TE riêngI/J vàT/V; refit không outer eval_set. Primary fixed probability50/50; standalone secondary. Cache keys chứa partition/labels/encoder/protocol hashes.\n\n'
    text+='## C. Resource Probe\n\n3 CPU smoke fits: native Pool42features, save/load maxdiff0, fixed-model validation-label perturbation invariance và earlystop/off-by-one pass. Toy smoke không performance evidence. First actual inner fit cũng dùng làm full-size resource probe, reuse nếu complete. Guards:3GiB combined parent+workerRSS,available2GiB;violation5s dừng;poll0.2s;600s/worker,10800s cumulative. `used_ram_limit` chỉ soft hint.\n\n'
    if complete:
        folds=pd.read_csv(OUT/'primary_blend_results.csv')
        text+='## D. Nested CV Results\n\n| Seed | Fold | Depth | Rounds | CatBoost AUC | AP | Train–validation gap |\n|---|---:|---:|---:|---:|---:|---:|\n'
        for r in folds.itertuples():text+=f'|{r.seed}|{r.fold}|{r.depth}|{r.rounds}|{r.catboost_roc_auc:.8f}|{r.catboost_average_precision:.6f}|{r.train_validation_auc_gap:.6f}|\n'
        text+='\nCả12inner fits converged;6refits đúng selected rounds,không early stopping trênV. Xem curves/convergence_diagnostics.csv.\n\n'
        text+='## E. Primary Ensemble Results\n\n|Seed|Fold|A1 AUC|CatBoost AUC|Blend AUC|Delta vs A1|Blend AP|\n|---|---:|---:|---:|---:|---:|---:|\n'
        for r in folds.itertuples():text+=f'|{r.seed}|{r.fold}|{r.a1_roc_auc:.8f}|{r.catboost_roc_auc:.8f}|{r.blend_roc_auc:.8f}|{r.delta_auc:+.8f}|{r.blend_average_precision:.6f}|\n'
        text+='\n|Seed|A1 mean AUC|Cat mean AUC|Blend mean AUC|Mean Delta|Pooled Delta|Positive folds|Worst Delta|Mean blend AP|Pooled blend AP|\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n'
        for seed,s in summary['seeds'].items():
            m=s['models'];text+=f"|{seed}|{m['a1']['mean_fold_auc']:.8f}|{m['catboost']['mean_fold_auc']:.8f}|{m['blend']['mean_fold_auc']:.8f}|{s['mean_delta_auc']:+.8f}|{s['pooled_delta_auc']:+.8f}|{s['positive_folds']}/3|{s['worst_delta_auc']:+.8f}|{m['blend']['mean_ap']:.6f}|{m['blend']['pooled']['average_precision']:.6f}|\n"
        text+='\nStd(ddof1), pooled AUC/AP từng model nằm trong experiment_summary.json; mean-fold và pooled AUC là hai estimators khác nhau.\n\n'
        text+='## F. Secondary CatBoost Results\n\n'
        for seed,s in summary['seeds'].items():text+=f"Seed{seed}: mean Delta vsA1={s['cat_mean_delta_auc']:+.8f},positive folds={s['cat_positive_folds']}/3. Standalone chỉ secondary.\n\n"
        corr=pd.read_csv(OUT/'prediction_correlation.csv')
        text+='## G. Prediction Diversity\n\n'
        for r in corr[corr.fold.astype(str)=='pooled'].itertuples():text+=f'Seed{r.seed}: Pearson={r.pearson:.6f},Spearman={r.spearman:.6f},mean absolute percentile-rank difference={r.mean_absolute_percentile_rank_difference:.6f}.\n\n'
        text+='Post-hoc class-conditional/top1% disagreements và fixed100.000positive–negative pairs/fold trong prediction_correlation.csv/ranking_diagnostics.csv. Correlation thấp không chứng minh gain; feature importance không causal contribution.\n\n'
        text+='## H. Statistical Uncertainty\n\n'
        for seed,b in read(OUT/'paired_bootstrap.json').items():text+=f"Seed{seed}:2000 paired fold×class-stratified replicates,RNG110731;95% percentile CI mean-fold Delta={b['primary_ci95']}.\n\n"
        text+='CI conditional on fitted predictions; không capture retraining variability,model-selection bias hoặc shift. Hai seeds dùng cùng labelled rows,không independent datasets. CI không thay practical gate.\n\n'
        text+='## I. Model Selection\n\nOutcome: **'+summary['status']+'**. Practical gate '+('PASS' if summary['selection']['passed'] else 'FAIL')+'. Gate cần mỗi seed mean Delta≥+.0005,≥2/3positive folds,worst≥−.001,method/convergence/OOF hợp lệ. Không hạ threshold hoặc promote standalone post-hoc.\n\n'
    else:
        for h,body in [('D. Nested CV Results','Main experiment chưa hoàn tất; không có complete6fold evidence.'),('E. Primary Ensemble Results','Không tính blend khi thiếu6valid folds.'),('F. Secondary CatBoost Results','Không kết luận standalone từ partial results.'),('G. Prediction Diversity','Chưa chạy paired diversity trên complete OOF.'),('H. Statistical Uncertainty','Chưa có bootstrap CI; không bịa kết quả.'),('I. Model Selection','Giữ A1 incumbent; technical/resource/budget blocker không performance failure.')]:
            text+=f'## {h}\n\n{body}\n\n'
        text+='Blocker: `'+json.dumps(state,ensure_ascii=False)+'`.\n\n'
    text+='## J. Resource and Test Results\n\n'
    text+=f'Main fits started={len(ledger)};smoke fits3;A1 fits0. '
    if complete:
        usage=read(OUT/'resource_usage.json');tests=read(OUT/'test_results.json')
        text+=f"Main training{usage['total_training_seconds']:.2f}s;worker wall{usage['cumulative_worker_wall_seconds']:.2f}s;peak combinedRSS{usage['peak_combined_rss_mib']:.2f}MiB,private{usage['peak_combined_private_mib']:.2f}MiB;minimum available{usage['minimum_available_mib']:.2f}MiB. Tests{tests['tests_run']}passed,failures{tests['failures']},errors{tests['errors']}.\n\n"
    else:text+='Xemfit_ledger.json và *_resources.json cho peak/runtime/exit reason thực tế.22pretraining tests pass; completed-model tests chưa chạy.\n\n'
    text+='Warnings/errors giữ trong worker logs; không suppress. Resource-killed fits không được gắn early stopping hoặc valid score.\n\n'
    text+='## K. Artifacts and Integrity\n\nContinuation namespace resumed_20261115; giữ nguyên toàn755pre-existing files, kể cả blocked attempt. CácOOF chỉ tạo sau đủ3fold/seed. New runner,worker,core/tests/report module và notebook12resumed; notebook chỉ đọc saved artifacts,không auto train. Xem files_created.md,artifact_manifest.json,preservation.json vànotebook_execution.json để kiểm actual hashes/execution.\n\n'
    text+='## L. Strategic Recommendation\n\n'
    if complete:
        good=summary['selection']['passed']
        text+=('Primary fixed blend đạt gate cả2seeds: có useful ranking signal theo development evidence; đề xuất provisional finalist procedure, chưa independent-test verified winner.' if good else
            'Primary blend không đạt toàn gate: giữA1. CatBoost diversity/secondary finding chỉ exploratory; không đổi weights hoặc chọn standalone làmwinner trong Experiment12.')
        text+=' Không tự chạy robustness learnerseed2909 hoặcseed3407. TabM-mini+PLE chỉ là separate preregistered proposal nếu còn budget; không triển khai. Cân nhắc freezeA1 nếu thời gian/compute hạn chế hoặc candidate mới không đạt gate.\n'
    else:text+='Chưa biết CatBoost có useful ranking signal hoặc blend gain ổn định. GiữA1; không chuyểnTabM dựa technical blocker. Không promote candidate hoặc chạy milestone tiếp theo.\n'
    (OUT/'analysis.md').write_text(text,encoding='utf-8')
    (OUT/'decision_note.md').write_text('# Quyết định Experiment12\n\n'+(summary['status'] if complete else state['status'])+'\n\nPrimary luôn fixed50/50; standalone chỉsecondary. Không submission/seed3407/TabM.\n',encoding='utf-8')
    make_notebook(complete)


def make_notebook(complete):
    """Patch/reorder existing cells; preserve all27 original cell identities/history."""
    target=ROOT/'notebooks/12_catboost_digit_te_recovery.ipynb'
    if not target.exists():raise FileNotFoundError('Recovery notebook ph?i ???c rename t? file hi?n t?i')
    nb=nbformat.read(target,as_version=4);byid={c.id:c for c in nb.cells}
    identity=read(OUT/'history_before_recovery/notebook_identity.json')
    originals=[byid[c['id']] for c in identity['cells']]
    named_cells={c.metadata.get('recovery_key'):c for c in nb.cells if c.metadata.get('recovery_key')}
    def added(key,kind,source):
        cell=named_cells.get(key)
        if cell is None:
            cell=nbformat.v4.new_code_cell(source) if kind=='code' else nbformat.v4.new_markdown_cell(source)
            cell.metadata['recovery_key']=key
        else:cell.source=source
        return cell
    def section(index,title,body=''):
        return added(f'section{index}','markdown',f'## {index}. {title}\n\n'+body)
    def data(key,source):return added(key,'code',source)
    originals[0].source='# Experiment 12 ? CatBoost Shallow + Digit-Key TE + Fixed A1 Blend\n\nNotebook continuation hi?n t?i ?? ???c rename; gi? l?ch s? partial v? c?p nh?t k?t qu? recovery. Run All ch? ??c saved artifacts, kh?ng train ho?c t?o submission.'
    originals[2].source=originals[2].source.replace('## 1. Research Motivation','## 1. Research Motivation')
    originals[3].source=originals[3].source.replace('## 2. Experimental Hypotheses','## 2. Experimental Hypotheses')
    originals[4].source=originals[4].source.replace('## 3. Methodology','## 3. Original Experiment Protocol')
    originals[5].source=originals[5].source.replace('## 4. Dataset and Feature Schema','### Dataset and Feature Schema')
    originals[7].source=originals[7].source.replace('## 5. Locked CatBoost Configuration','### Locked CatBoost Configuration')
    originals[9].source=originals[9].source.replace('## 6. Resource Probe','### Resource Probe ban ??u')
    originals[11].source=originals[11].source.replace('## 7. Inner Selection','### Inner Selection')
    originals[12].source=originals[12].source.replace('## 8. Outer CV Results','## 11. Nested CV Results')
    originals[13].source=originals[13].source.replace('## 9. Primary Ensemble','## 13. Primary Fixed Ensemble')
    originals[14].source=originals[14].source.replace('## 10. Paired Comparison','## 14. Paired Comparison')
    originals[15].source=originals[15].source.replace('## 11. Statistical Uncertainty','## 16. Bootstrap Confidence Intervals')
    originals[16].source=originals[16].source.replace('## 12. Model Diversity','## 15. Prediction Diversity')
    originals[17].source=originals[17].source.replace('## 13. Overfitting and Convergence','### Overfitting and Convergence')
    originals[18].source=originals[18].source.replace('## 14. Practical Selection','## 18. Selection Gate')
    originals[19].source=originals[19].source.replace('## 15. Resource Usage','## 17. Resource Usage')
    originals[21].source=originals[21].source.replace('## 16. Limitations','## 20. Limitations')
    originals[22].source=originals[22].source.replace('## 17. Next Research Decision','## 21. Final Research Recommendation')
    if not originals[23].source.startswith('## 5.'):
        originals[23].source='## 5. Windows Watchdog Root Cause\n\n**L?ch s? tr??c recovery, gi? nguy?n ?? audit:**\n\n'+originals[23].source
    if not originals[25].source.startswith('## 4.'):
        originals[25].source='## 4. Runtime Blocker Investigation\n\n**Tr?ng th?i l?ch s?; tr?ng th?i hi?n t?i ??c t? run_state.json ? ??u notebook.**\n\n'+originals[25].source
    cells=originals[:9]+[originals[25],originals[26],originals[23],originals[24],
        data('root_cause',"display(read('watchdog_root_cause.json'))"),
        section(6,'Watchdog Repair','Telemetry JSONL single-writer theo session; heartbeat IPC v? lease append-only. Retry c? gi?i h?n cho atomic publish c?a snapshot; persistent failure d?n ??n scoped tree shutdown.'),
        originals[9],originals[10],data('repair',"display(read('watchdog_repair.json'))"),
        section(7,'Operational Amendment','Scientific protocol gi? nguy?n SHA256; ch? cho m?t replacement attempt v? kh?ng t?ng runtime budget.'),
        data('amendment',"display(json.loads((out.parent/'operational_amendment_01.json').read_text(encoding='utf-8')))"),
        section(8,'Resource Monitoring Regression Tests'),data('regression',"display(read('watchdog_regression_tests.json'))"),
        section(9,'Checkpoint Recovery','B?y completed fits ???c ki?m hash, model/schema/splits v? predictions tr??c reuse.'),
        data('checkpoints',"display(read('checkpoint_recovery_validation.json'))"),
        section(10,'Resume Execution'),data('resume',"display(read('fit_ledger.json'))\ndisplay(read('run_state.json'))"),
        originals[12],originals[11],originals[17]]
    if complete:cells.append(data('outer',"display(pd.read_csv(out/'fold_results.csv'))\ndisplay(pd.read_csv(out/'inner_selection.csv'))"))
    cells.extend([section(12,'CatBoost Standalone'),data('standalone',"display(pd.read_csv(out/'standalone_comparison.csv'))" if complete else "print('Ch?a c? complete six-fold evidence')"),originals[13]])
    if complete:cells.append(data('primary',"display(pd.read_csv(out/'primary_blend_results.csv'))"))
    cells.append(originals[14])
    if complete:cells.append(data('comparison',"display(read('experiment_summary.json'))"))
    cells.append(originals[16])
    if complete:cells.append(data('diversity',"display(pd.read_csv(out/'prediction_correlation.csv'))\ndisplay(pd.read_csv(out/'ranking_diagnostics.csv'))"))
    cells.append(originals[15])
    if complete:cells.append(data('bootstrap',"display(read('paired_bootstrap.json'))"))
    cells.extend([originals[19],originals[20]])
    if complete:cells.append(data('resources',"display(read('resource_usage.json'))\ndisplay(read('test_results.json'))"))
    cells.append(originals[18])
    if complete:cells.append(data('gate',"display(read('experiment_summary.json')['selection'])"))
    cells.extend([section(19,'Model Decision'),data('decision',"display(read('experiment_summary.json')['status'])" if complete else "display(read('run_state.json'))"),originals[21],originals[22]])
    assert set(c.id for c in originals).issubset({c.id for c in cells})
    nb.cells=cells;nb.metadata['recovery_original_cell_ids']=[c.id for c in originals]
    nbformat.validate(nb);nbformat.write(nb,target)
