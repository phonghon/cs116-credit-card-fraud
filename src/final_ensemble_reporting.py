"""E25 report-only notebook, scientific figures, Vietnamese A–N and integrity."""
import json,sys,subprocess,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from src.final_ensemble_core import *

SECTIONS=[('Objective and boundaries','experiment_boundaries.md'),('E24 source inventory','model_registry_verified.csv'),('Locked protocol and candidates','protocol_summary.json'),('R21 incumbent reproduction','incumbent_reproduction.json'),('Standalone AUC and AP','standalone_model_results.csv'),('OOF integrity and alignment','OOF_alignment.json'),('Rank correlations','rank_correlations.csv'),('Paired positive-negative disagreements','ranking_disagreement.csv'),('Complementarity summary','complementarity_summary.csv'),('Frozen E21 ensembles','frozen_ensemble_results.csv'),('Frozen E22 ensembles','frozen_ensemble_results.csv'),('Six-fold paired deltas','ensemble_fold_deltas.csv'),('Paired bootstrap uncertainty','paired_bootstrap.csv'),('Selection bias and limitations','selection_bias_limitations.md'),('Promotion gate decisions','candidate_decisions.csv'),('Full-data readiness','readiness_summary.json'),('Single locked finalist','finalist_decision.json'),('E26 handoff only','experiment26_handoff.md'),('Reproducibility and integrity','reproducibility.json'),('Vietnamese final A–N report','final_report_vi.md')]
PLOTS=['model_AUC_by_seed.png','fold_delta_AUC.png','rank_correlation_heatmap.png','pair_correction_reversal.png','candidate_stability.png','paired_bootstrap_intervals.png']

def notebook():
    import nbformat
    setup="from pathlib import Path\nimport json,pandas as pd\nfrom IPython.display import display,Markdown,Image\nROOT=Path.cwd() if (Path.cwd()/'results').exists() else Path.cwd().parent\nOUT=ROOT/'results/evaluations/experiment25_final_ensemble'\ndef show(name,prefix=None):\n p=OUT/name\n if not p.exists():print('not_computed; missing saved artifact:',name);return\n if p.suffix=='.csv':\n  frame=pd.read_csv(p)\n  if prefix is not None:frame=frame[frame.model.str.startswith(prefix)]\n  print(str(len(frame))+' saved rows; display at most24. Complete table: '+str(p))\n  display(frame.head(24))\n elif p.suffix=='.md':display(Markdown(p.read_text(encoding='utf8')))\n else:display(json.loads(p.read_text(encoding='utf8')))"
    nb=nbformat.v4.new_notebook();nb.cells=[nbformat.v4.new_markdown_cell('# Experiment25 — Final Ensemble Selection\n\nThis notebook displays saved E25 measurements only. No model training, weight search, confirmation-seed access or submission.'),nbformat.v4.new_code_cell(setup)]
    for i,(title,name) in enumerate(SECTIONS,1):
        source=f'show({name!r})'
        if i in (10,11):source=f"show({name!r},prefix={'R21-' if i==10 else 'R22-'!r})"
        nb.cells.extend([nbformat.v4.new_markdown_cell(f'## {i}. {title}'),nbformat.v4.new_code_cell(source)])
    nb.cells.append(nbformat.v4.new_code_cell('for name in '+repr(PLOTS)+":\n p=OUT/name\n if p.exists():display(Image(filename=str(p)))"));nb.metadata.kernelspec=dict(name='python3',display_name='ml-gpu',language='python');return nb
def execute_notebook(nb):
    import nbformat
    from jupyter_client import KernelManager
    manager=KernelManager(kernel_name='python3');manager.kernel_spec.argv=[sys.executable,'-B','-X','utf8','-m','ipykernel_launcher','-f','{connection_file}'];client=None;count=0
    with (OUT/'notebook_kernel.log').open('w',encoding='utf8') as log:
        try:
            manager.start_kernel(cwd=str(ROOT),stdout=log,stderr=log,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));client=manager.blocking_client();client.start_channels();client.wait_for_ready(timeout=120)
            for cell in nb.cells:
                if cell.cell_type!='code':continue
                def capture(message):
                    if message['header']['msg_type'] in ('stream','display_data','execute_result','error'):cell.outputs.append(nbformat.v4.output_from_msg(message))
                reply=client.execute_interactive(cell.source,timeout=120,output_hook=capture);cell.execution_count=reply['content']['execution_count'];count+=1
                if reply['content']['status']!='ok':raise RuntimeError(reply)
        finally:
            if manager.has_kernel:manager.shutdown_kernel(now=True)
            if client:client.stop_channels()
    assert count==22;path=ROOT/'notebooks/25_final_ensemble_selection.ipynb';tmp=path.with_suffix('.ipynb.tmp');nbformat.write(nb,tmp);tmp.replace(path);save(OUT/'notebook_execution.json',dict(passed=True,code_cells=count,report_only=True,model_fits=0,confirmation_seed_accessed=False))

def table(frame):
    if frame.empty:return 'not_computed — no qualifying saved rows.'
    def value(v):return f'{v:.10g}' if isinstance(v,(float,np.floating)) else str(v).replace('|','/')
    return '| '+' | '.join(frame.columns)+' |\n|'+'|'.join(['---']*len(frame.columns))+'|\n'+'\n'.join('| '+' | '.join(value(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None))
def figures():
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    standalone=pd.read_csv(OUT/'standalone_model_results.csv');ensemble=pd.read_csv(OUT/'frozen_ensemble_results.csv');folds=pd.read_csv(OUT/'ensemble_fold_deltas.csv');ranks=pd.read_csv(OUT/'rank_correlations.csv');pairs=pd.read_csv(OUT/'complementarity_summary.csv');bootstrap=pd.read_csv(OUT/'paired_bootstrap.csv')
    fig,ax=plt.subplots(figsize=(10,5));standalone.pivot(index='model',columns='seed',values='mean_fold_AUC').reindex(MODELS).plot.bar(ax=ax);ax.set_ylim(standalone.mean_fold_AUC.min()-.001,ensemble[ensemble.model=='R21-01'].mean_fold_AUC.max()+.0007)
    for seed in SEEDS:ax.axhline(ensemble[(ensemble.model=='R21-01')&(ensemble.seed==seed)].mean_fold_AUC.iloc[0],linestyle='--',linewidth=1,label=f'R21 seed{seed}')
    ax.set_ylabel('Arithmetic mean of three fold AUCs');ax.legend();fig.tight_layout();fig.savefig(OUT/PLOTS[0]);plt.close(fig)
    labels=[];matrix=[]
    for name in ensemble.model.unique():
        if name=='R21-01':continue
        labels.append(name+(' diagnostic' if name=='R22-C' else ''));matrix.append([folds[(folds.model==name)&(folds.seed==s)&(folds.fold==f)].delta_AUC.iloc[0] for s in SEEDS for f in (1,2,3)])
    a=np.array(matrix);limit=max(.0005,float(np.abs(a).max()));fig,ax=plt.subplots(figsize=(11,6));im=ax.imshow(a,norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit),cmap='RdBu',aspect='auto');ax.set_yticks(range(len(labels)),labels);ax.set_xticks(range(6),['42/F1','42/F2','42/F3','2026/F1','2026/F2','2026/F3'])
    for i in range(len(labels)):
        for j in range(6):ax.text(j,i,f'{a[i,j]*1e4:+.2f}',ha='center',va='center',fontsize=8)
    fig.colorbar(im,ax=ax,label='Paired AUC delta; cell text in 1e-4 units');fig.tight_layout();fig.savefig(OUT/PLOTS[1]);plt.close(fig)
    names=MODELS+['R21-01'];correlation=np.eye(9);allrows=ranks[ranks.target.astype(str)=='all']
    for (left,right),frame in allrows.groupby(['model_a','model_b']):i=names.index(left);j=names.index(right);correlation[i,j]=correlation[j,i]=frame.Spearman.mean()
    fig,ax=plt.subplots(figsize=(8,7));im=ax.imshow(correlation,vmin=0,vmax=1,cmap='viridis');ax.set_xticks(range(9),names,rotation=45);ax.set_yticks(range(9),names);ax.set_title('Mean fold Spearman, descriptive only')
    for i in range(9):
        for j in range(9):ax.text(j,i,f'{correlation[i,j]:.3f}',ha='center',va='center',fontsize=7,color='white' if correlation[i,j]<.6 else 'black')
    fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(OUT/PLOTS[2]);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for seed,ax in zip(SEEDS,axes):
        data=pairs[pairs.seed==seed];maximum=max(data.mean_correction_rate.max(),data.mean_reversal_rate.max())*1.1;ax.plot([0,maximum],[0,maximum],'--',color='grey')
        for row in data.itertuples():ax.scatter(row.mean_reversal_rate,row.mean_correction_rate);ax.annotate(row.model,(row.mean_reversal_rate,row.mean_correction_rate),xytext=(3,3),textcoords='offset points',fontsize=8)
        ax.set_title(f'Seed{seed}: shared sampled pairs');ax.set_xlabel('Harmful reversal rate');ax.set_ylabel('Complementary correction rate')
    fig.tight_layout();fig.savefig(OUT/PLOTS[3]);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,6))
    for name in ensemble.model.unique():
        if name=='R21-01':continue
        data=ensemble[ensemble.model==name];x=float(data[data.seed==42].delta_mean_AUC.iloc[0]);y=float(data[data.seed==2026].delta_mean_AUC.iloc[0]);ax.scatter(x,y,color='grey' if name=='R22-C' else 'tab:blue');ax.annotate(name,(x,y),xytext=(3,3),textcoords='offset points',fontsize=8)
    for value in (0,.0005):ax.axhline(value,color='grey',linestyle='--');ax.axvline(value,color='grey',linestyle='--')
    ax.set_xlabel('Mean-fold delta, seed42');ax.set_ylabel('Mean-fold delta, seed2026');ax.set_title('Frozen candidate gains; strict threshold +0.0005 on both seeds');fig.tight_layout();fig.savefig(OUT/PLOTS[4]);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,8));labels=[]
    for i,row in enumerate(bootstrap.itertuples()):ax.plot([row.CI_95_lower,row.CI_95_upper],[i,i],color='tab:blue' if row.seed==42 else 'tab:orange');ax.scatter(row.point_estimate,i,color='tab:blue' if row.seed==42 else 'tab:orange',s=15);labels.append(f'{row.candidate} / {row.seed}')
    ax.axvline(0,color='grey',linestyle='--');ax.set_yticks(range(len(labels)),labels);ax.set_xlabel('Paired mean-fold delta AUC, conditional 95% percentile CI');ax.set_title('1000 paired stratified replicates/seed; no selection-bias correction');fig.tight_layout();fig.savefig(OUT/PLOTS[5]);plt.close(fig)

def generate():
    decision=read(OUT/'finalist_decision.json');protocol=read(PROTOCOL);ready=read(OUT/'full_data_readiness.json');tests=read(OUT/'test_results.json');assert tests['passed'] and tests['skipped']==0
    standalone=pd.read_csv(OUT/'standalone_model_results.csv',float_precision='round_trip');ensemble=pd.read_csv(OUT/'frozen_ensemble_results.csv',float_precision='round_trip');folds=pd.read_csv(OUT/'ensemble_fold_deltas.csv',float_precision='round_trip');boot=pd.read_csv(OUT/'paired_bootstrap.csv',float_precision='round_trip');candidates=pd.read_csv(OUT/'candidate_decisions.csv');pairs=pd.read_csv(OUT/'complementarity_summary.csv');parity=pd.read_csv(OUT/'historical_metric_parity.csv');registry=pd.read_csv(OUT/'model_registry_verified.csv');ranks=pd.read_csv(OUT/'rank_correlations.csv');assert len(boot)==18 and parity.passed.all()
    stages=[read(p) for p in (OUT/'resources').glob('*.json') if p.stem!='reporting'];resources=dict(scope='Measured no-training OOF audit, readiness, metrics, diversity, bootstrap and selection; excludes preflight/test/research/final reporting/hash overhead',seconds=sum(r['seconds'] for r in stages),CPU_seconds=sum(r['CPU_seconds'] for r in stages),peak_sampled_RSS_bytes=max(r['peak_RSS'] for r in stages),minimum_measured_available_RAM_bytes=min(r['minimum_available_RAM'] for r in stages),compute_threads=2,sequential=True,minimum_RAM_threshold=None,RSS_limit=None,runtime_limit=None,paging_allowed=True,GPU_training=False,model_fits=0,disk_free=shutil.disk_usage(ROOT).free,owned_bytes_before_report=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()),stages=[{k:v for k,v in r.items() if k!='measurements'} for r in stages]);save(OUT/'resource_usage.json',resources)
    baseline=[read(OUT/'metrics'/str(s)/'incumbent_parity.json') for s in SEEDS];save(OUT/'incumbent_reproduction.json',dict(passed=True,seeds=baseline,formula=protocol['baseline'],historical_parity_checks=len(parity),maximum_metric_error=float(parity.absolute_error.max())))
    save(OUT/'protocol_summary.json',{k:protocol[k] for k in ('experiment','baseline','candidate_allowlist','metrics','diversity','bootstrap','promotion','tie_break','resources','restrictions')})
    save(OUT/'readiness_summary.json',dict(passed=ready['passed'],recipes=ready['recipe_readiness'],existing_R21_vector_parity=ready['R21_existing_submission'],CNN_cap_hit_inner_fits=ready['convergence']['CNN']['cap_hit_inner_fits'],TAB_selected_inner_fits_converged=ready['convergence']['TAB']['reliable'],new_model_inference_runs=0,model_fits=0,full_details='full_data_readiness.json',future_nonfinalist_plans=ready['future_nonfinalist_plans']))
    historical=read(OUT/'artifact_integrity.json') if (OUT/'artifact_integrity.json').exists() else dict(passed=False,status='Final checksum verification required after reporting before completion')
    save(OUT/'reproducibility.json',dict(protocol_sha256=sha256(PROTOCOL),locked_before_new_performance=True,tests=tests,historical_integrity=historical,OOF_inventory_sha256=sha256(E24/'oof_inventory_verified.csv'),source_banks=16,distinct_examples=699960,repeated_partitions=2,precision='float64',stage_checkpoint_resume=True,bootstrap_checkpoint='Atomic per50replicate NPZ+SHA commit with RNG state; exact multinomial multiplicities',no_model_training=True,no_new_submission=True,no_confirmation_seed_access=True,E26_executed=False))
    (OUT/'experiment_boundaries.md').write_text('# E25 boundaries\n\nSynthesis of exactly16 self-trained source OOF banks and11 registered frozen recipes (incumbent,9challengers,1rank diagnostic). No training, new model family, external asset, HPO, weight optimization, threshold search, test prediction/submission or confirmation-seed access. Exactly one finalist, selected by fixed strict gates; keep R21 if none qualify. Repeated seeds share699960examples and are not independent datasets.\n',encoding='utf8')
    current=ensemble[ensemble.model=='R21-01'][['seed','mean_fold_AUC','mean_fold_AP','pooled_OOF_AUC','pooled_OOF_AP']]
    perf=ensemble[['model','seed','mean_fold_AUC','mean_fold_AP','delta_mean_AUC','positive_folds','worst_fold_delta']]
    best=standalone.sort_values('mean_fold_AUC',ascending=False).groupby('seed',sort=False).first().reset_index()[['seed','model','mean_fold_AUC','mean_fold_AP']]
    candidate_columns=['recipe','delta_seed42','delta_seed2026','positive_folds_total','worst_fold_delta','sum_gains_excluding_best_fold','status','convergence_reliable','full_data_ready']
    ci=boot[['candidate','seed','point_estimate','CI_95_lower','CI_95_upper','interval_crosses_zero','positive_replicate_fraction']]
    report=f'''# Experiment25 — Final Ensemble Selection: báo cáo A–N

**A. Executive decision.** Finalist duy nhất: **{decision['finalist']}**, status `{decision['status']}`. {decision['reason']}. Strict-qualified challengers: `{decision['strict_qualified']}`. Exploratory alternatives không được tự động thay incumbent. Không có model fit, weights search, submission hoặc E26 execution. Đây là quyết định tổng hợp trên development OOF, không phải kết quả confirmation mới.

**B. Input inventory/integrity.** Revalidate đủ **16 banks**, A1/B3/CAT/TAB/X1/G5/GB/CNN ×seeds42/2026, mỗi bank699.960 uniqueIDs, đủ3outer folds, exact target/fold parity, finite probabilities và SHA/source lineage. Nguồn exact paths trong `model_registry_verified.csv`. Dữ liệu có **699.960 distinct examples**, không phải1.399.920 observations độc lập; không cross-seed blending. E23 GPT và E24 source model không có complete eligible OOF nên không vào allowlist. No source labels/public predictions/pretrained weights.

**C. R21 reproduction.** R21-01=75%GB+25%B3 clipped-logits EPS1e−6, float64; sigmoid chỉ đổi representation. Mean-fold AUC khớp required references trong1e−10. Có **{len(parity)} historical/source/fold parity checks**, maximum recorded error **{parity.absolute_error.max():.12g}**. Không bỏ qua mismatch; runner dừng trước selection nếu có sai lệch vượt tolerance.

{table(current)}

Public0.95098 là **user-reported**, không independently verified và không dùng trong selection/tie-break. Các giá trị CV trên là newly recomputed trên predictions lịch sử, không phải new held-out data.

**D. Standalone models.** Primary=arithmetic mean3outerfoldROC-AUC riêng từng seed; secondary=mean-foldAP. Pooled AUC/AP chỉ diagnostic. Fold SD là descriptive sampleSD(ddof1), không independent-fold CI. Strongest standalone theo measured AUC:

{table(best)}

Toàn bộ16rows tại `standalone_model_results.csv`;114fold-level model/recipe rows tại `fold_metrics.csv`. Không auto-flip scores, không chọn model bằng pooled metric.

**E. Diversity.** **{len(ranks)} correlations** cho9models gồmR21, từng seed/fold và all/positive/negative targets: Spearman, Kendalltau-b có ties và Pearson secondary. Computation tuần tự, không giant pairwise matrix. Correlation thấp không tự đủ cho ensemble gain; class-conditional results giúp phân biệt thay đổi phân bố score với ranking complementarity. `rank_correlations.csv` giữ đầy đủ scopes; heatmap là mean-fold descriptive summary.

**F. Complementary ranking.** Mỗi fold dùng200.000 IID positive-negative pairs với replacement, cùng pairIDs cho mọi model, deterministic seed250913+10×seed+fold; IDs và SHA đã lưu. Đếm cả bothcorrect, correction, harmfulreversal, bothwrong và ties. Report unconditional correction/reversal, conditional error repair, netstrict và tie-aware sampled-credit difference.

{table(pairs[['seed','model','mean_correction_rate','mean_reversal_rate','mean_sampled_AUC_credit_difference','MC_SE_mean_three_folds']])}

MC SE/normal intervals chỉ đo **pair-sampling error conditional trên saved banks**, không generalization CI. Sampled credit không được gọi là exact ROC-AUC; weights không thay đổi theo các diagnostics này. Dùng exact full-row metrics để quyết định model ranking/performance.

**G. Frozen ensembles.** Replay chính xác R21-01…08 từE21, R22-A/B nested clipped-logitCNN10%/25% từ implementationE22. R22-C là75/25 fold-local midrank diagnostic, **không promotion/bootstrap challenger**. Pointwise original E21 arrays và pure frozen E22 function được đối chiếu; không đổi probability/logit/rank semantics, không flatten nested clipping tùy tiện.

{table(perf)}

**H. Fold generalization.** Sáu paired fold deltas, positive counts/worstfold và descriptive variability được lưu `ensemble_fold_deltas.csv`, `fold_heterogeneity.csv`. Kiểm leave-largest-gain-out theo rule để tránh gọi một-fold-driven result là exploratory. Không dùng sixfolds như sáu independent datasets.

{table(candidates[candidate_columns])}

**I. Paired bootstrap.** Đã thực thi **1.000 replicates/seed cho cả9 frozen challengers**,18 seed-specific intervals; mỗi replicate giữ exact class sizes trong mỗiouterfold, cùng sampled row multiplicities cho incumbent và tất cảchallengers. Tie-aware weighted AUC bằng rank-code bincount là exact so với expanded sampled rows; không downsample evaluation labels. Statistic=mean3pairedfoldΔAUC. Root250731/SeedSequence([root,developmentseed]), checkpoint50replicates có RNG/state/identity/SHA và resume.

{table(ci)}

**J. Selection bias.** Percentile CIs conditional trên fitted/selectedhistorical predictions, **không selection-bias-corrected hoặc simultaneous multiple-candidate intervals**. Không chọn recipe bằng CI đẹp nhất. Cùng examples/fold training overlaps và adaptive historyE00–E24 hạn chế phát biểu generalization; repeated seeds không độc lập. MCpair intervals khác row-bootstrap CIs. `selection_bias_limitations.md` giải thích đầy đủ; E25 không tạo unbiased validation mới.

**K. Promotion gates.** Strict: gain≥0.0005 mỗi seed;≥2/3positive folds/seed;worst≥−0.001;provenance/correctness/full-data reproducibility/convergence đều pass. Exploratory:bothmeans>0,≥4/6positive folds,sumgain−bestfold>0,worst≥−0.001; không được promote khi chưa strict. R22-C excluded;3/6CNN inner cap hits vẫn **convergence_inconclusive**. TABD2 có12selected inner fits đều ghi nhận hội tụ; không nhầm vớiD0/D1. Tie-break đã khóa theo minseedgain/positivefolds/worstfold/physicalpredictorcount/existingbundle/incumbent, không Public.

**L. Full-data feasibility.** Existing full-data GB/B3 bundles được kiểm hash/data/schema/encoder/GLM+tree pairing, environment/recipe và saved original full-vector parity. Newly checked existing R21 saved probabilities khớp blend của saved GB/B3 với maxerror **{ready['R21_existing_submission']['max_error_vs_existing_members']:.12g}**; **không freshmodelinference**. Full budgets GB279/B31110 trees là original calibrated values. HistoricalM21.5 probes/parities được ghi là historical, không nhận là mới train/predict trongE25. CAT/TAB/X1/CNN chưa có verified full-data bundles; `full_data_readiness.json` có kế hoạch train-only encoders, inner-derived budget policy, preserved averaging, resource/parity/inference cho từngfamily. Không thay dev-fold model bằng full-data model ngầm. Giữ incumbent không đòi refit mới.

**M. Reproducibility/resources.** Protocol khóa trước candidate metrics/bootstrap, SHA256 **`{sha256(PROTOCOL)}`**;exact inputs/16bankhashes/splits/sourcecode/packages/candidates/gates được pin. **{tests['tests_run']} executed tests**,failures={tests['failures']},errors={tests['errors']},skips={tests['skipped']};actualR21parity cũng nằm trong executed test suite. Tests gồm alignment, scoreorientation, originalrecipeparity, exact weighted bootstrap/stratification/deterministicRNGresume, promotion/ties, no-training APIguard, sourceASTaudit và report-only. Completed stages skip only when output hashes match; bootstrap resume giữ committed replicates/RNG.

Measured analysis stages **{resources['seconds']:.3f}s**,CPU **{resources['CPU_seconds']:.3f}s**,peak sampledRSS **{resources['peak_sampled_RSS_bytes']/2**30:.3f}GiB**,minimum AvailableRAM observed **{resources['minimum_measured_available_RAM_bytes']/2**30:.3f}GiB**. Scope excludes preflight/tests/research/finalreport/hash overhead. CPU≤2,sequential,noGPUtraining,no AvailableRAM/RSS/runtime veto,pagingallowed. Owned disk trướcreport **{resources['owned_bytes_before_report']/2**20:.3f}MiB**,free **{resources['disk_free']/2**30:.3f}GiB**. Historical preservation: **{json.dumps(historical,ensure_ascii=False)}**;final completion requires checksum pass. Notebook22codecells report-only;no wholearrays/hugeframes printed. Seed3407 không truy cập; không E26/model fitting/submission/GitHubpush.

**N. Finalist/E26 handoff.** Lock **{decision['finalist']}** trong `locked_finalist_recipe.json`, exactweights/epsilon/componentbundles/protocol/dataSHA. `experiment26_handoff.md` nêu exactsourceconfigs/feature schemas/freshfold-local nested validation, confirmationmetric/stop/recovery và future refit/inference plan. Chỉ E26 được yêu cầu sau này mới mở reservedseed3407; không tạo splits hoặc confirmationAUC trongE25. Confirmationpartition vẫn dùng cùng examples nên không được gọi independentdataset. Không retune theo confirmation/Public, không tự chạyE26 hoặc tạo test submission. Các smallgain alternatives chỉ lưu exploratory; confirmed E25finalist không đồng nghĩa đã passed freshconfirmation.
'''
    (OUT/'final_report_vi.md').write_text(report,encoding='utf8');figures();execute_notebook(notebook())
    command=f"& '{sys.executable}' -B -X utf8 '{ROOT/'scripts/run_final_ensemble_selection.py'}'"
    (OUT/'resume_instructions.md').write_text('# E25 run/resume/report\n\nNo training/no confirmationseed/no submission. Single OS lock, CPU2, paging allowed, no RAM threshold.\n\n```powershell\n'+command+' --run\n```\nCompleted validated stages reuse; bootstrap resumes committed50replicate checkpoints with RNG. Saved-artifact report-only:\n```powershell\n'+command+' --report\n```\nNotebook: `notebooks/25_final_ensemble_selection.ipynb`. Never run E26 automatically.\n',encoding='utf8')
    return [OUT/n for n in ['final_report_vi.md','resource_usage.json','incumbent_reproduction.json','protocol_summary.json','readiness_summary.json','reproducibility.json','experiment_boundaries.md','notebook_execution.json','resume_instructions.md',*PLOTS]]+[ROOT/'notebooks/25_final_ensemble_selection.ipynb']

def finalize_integrity():
    baseline=read(OUT/'historical_input_manifest.json');changed=[p for p,h in baseline.items() if not (ROOT/p).exists() or sha256(ROOT/p)!=h];save(OUT/'artifact_integrity.json',dict(passed=not changed,historical_files_checked=len(baseline),changed=changed,confirmation_seed_accessed=False));assert not changed,changed
    protocol=read(PROTOCOL);assert sha256(PROTOCOL)==read(OUT/'protocol_locked.json')['sha256']
    for p,h in protocol['code_sha256'].items():assert sha256(ROOT/p)==h,p
    files=[p for p in OUT.rglob('*') if p.is_file() and p.name not in ('artifact_manifest.json','runner.lock') and not p.name.endswith('.tmp')]+[ROOT/p for p in protocol['code_sha256']]+[PROTOCOL,ROOT/'notebooks/25_final_ensemble_selection.ipynb'];manifest={str(p.relative_to(ROOT)):sha256(p) for p in files};save(OUT/'artifact_manifest.json',manifest);assert all(sha256(ROOT/p)==h for p,h in manifest.items());print('E25 integrity PASS:',len(baseline),'historical files;',len(manifest),'owned files',flush=True)
