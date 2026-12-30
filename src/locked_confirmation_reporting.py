"""E26 report-only rendering; consumes saved results, never trains."""
import json,sys,time
from pathlib import Path
import numpy as np,pandas as pd
from src.locked_confirmation import ROOT,OUT,CONFIG,E25,read,sha256,atomic_json,relative

def table(df):
    cols=list(df.columns);lines=['| '+' | '.join(cols)+' |','|'+'|'.join(['---']*len(cols))+'|']
    for row in df.itertuples(index=False,name=None):lines.append('| '+' | '.join(f'{x:.10f}' if isinstance(x,float) else str(x) for x in row)+' |')
    return '\n'.join(lines)

def execute_notebook(nb):
    """Existing E24/E25 Jupyter-client mechanism, pinned to the current interpreter."""
    import nbformat,subprocess
    from jupyter_client import KernelManager
    manager=KernelManager(kernel_name='python3');manager.kernel_spec.argv=[sys.executable,'-B','-X','utf8','-m','ipykernel_launcher','-f','{connection_file}'];client=None
    with (OUT/'notebook_kernel.log').open('w',encoding='utf8') as log:
        try:
            manager.start_kernel(cwd=str(ROOT),stdout=log,stderr=log,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));client=manager.blocking_client();client.start_channels();client.wait_for_ready(timeout=120)
            for cell in nb.cells:
                if cell.cell_type!='code':continue
                def capture(message):
                    if message['header']['msg_type'] in ['stream','display_data','execute_result','error']:cell.outputs.append(nbformat.v4.output_from_msg(message))
                reply=client.execute_interactive(cell.source,timeout=None,output_hook=capture);cell.execution_count=reply['content']['execution_count']
                if reply['content']['status']!='ok':raise RuntimeError(reply)
        finally:
            if manager.has_kernel:manager.shutdown_kernel(now=True)
            if client:client.stop_channels()

def report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import nbformat
    m=read(OUT/'confirmation_metrics.json');f=pd.read_csv(OUT/'fold_metrics.csv');dev=pd.read_csv(OUT/'development_comparison.csv');tr=pd.read_csv(OUT/'fold_training_summary.csv');r=read(OUT/'resource_usage.json');h=read(OUT/'historical_integrity.json');tests=read(OUT/'test_results.json');p=read(CONFIG);c=m['models']['R21'];plots=[]
    for column,label,name in [('roc_auc','ROC-AUC','roc_auc_by_fold.png'),('average_precision','Average Precision','ap_by_fold.png')]:
        fig,ax=plt.subplots(figsize=(8,4.5));f.pivot(index='fold',columns='model',values=column).plot.bar(ax=ax);ax.set_ylabel(label);ax.set_title('Seed3407 — held-out outer folds');fig.tight_layout();fig.savefig(OUT/name,dpi=160);plt.close(fig);plots.append(name)
    fig,ax=plt.subplots(figsize=(7,4));ax.bar(dev.seed.astype(str),dev.mean_fold_AUC,color=['#7694b5','#7694b5','#439582']);ax.set_ylabel('Mean-fold ROC-AUC');ax.set_ylim(dev.mean_fold_AUC.min()-.001,dev.mean_fold_AUC.max()+.001);ax.set_title('Repeated partitions of the same dataset');fig.tight_layout();fig.savefig(OUT/'development_confirmation.png',dpi=160);plt.close(fig);plots.append('development_confirmation.png')
    fig,ax=plt.subplots(figsize=(7,4));
    for i,(model,g) in enumerate(f.groupby('model')):ax.scatter([i]*len(g),g.roc_auc,label=model);ax.hlines(g.roc_auc.mean(),i-.2,i+.2)
    ax.set_xticks(range(3),sorted(f.model.unique()));ax.set_ylabel('Outer-fold ROC-AUC');ax.set_title('Fold variability; bars = arithmetic mean');fig.tight_layout();fig.savefig(OUT/'fold_variability.png',dpi=160);plt.close(fig);plots.append('fold_variability.png')
    bundle=read(OUT/'full_data_bundle_integrity.json');bundle_lines=[]
    for model,b in bundle['bundles'].items():bundle_lines.append(f"- {model}: `{b['bundle']}`, manifest `{b['bundle_manifest_sha256']}`, rounds {b['selected_rounds']}; reference-only, không dùng cho confirmation V.")
    handoff=f'''# Experiment27 handoff — chưa thực thi

E26 status `confirmation_completed` chỉ sau final validation; locked finalist **R21-01**, GB0.75/B30.25, clipped probability-logits EPS1e-6, float64. Không reselect theo confirmation.

Seed3407 mean-fold ROC-AUC **{c['mean_fold_AUC']:.12f}**, mean-fold AP **{c['mean_fold_AP']:.12f}**; worst-fold {c['worst_fold_AUC']:.12f}. Đây là repeated partition trên cùng699960 examples, không independent external holdout và không xóa historical selection bias. Public0.95098 do user báo, không được dùng để điều chỉnh.

E25 protocol `{p['E25_protocol_sha256']}`; E26 protocol `{sha256(CONFIG)}`.

## Existing full-data bundles — reuse, không thay bằng fold models
{chr(10).join(bundle_lines)}

Không cần refit699960-row models chỉ vì confirmation. E27 phải được người dùng yêu cầu riêng; xác minh lại manifests/source/package/encoder+GLM+tree pairing trước reuse. Budgets279/1110 là original full-data calibration, không đổi theo confirmation iterations.

Test schema: `data/raw/test.csv`, đúng299984 rows,24 raw features theo frozen E26 `original_features`, `id` unique; không target. Exact ordered columns, types/category/boolean/numeric semantics, sample IDs và dataset/template SHA lấy từ verified full-data frozen protocols. Không fit scalers/encoders/GLMs trong inference. Các lineage prediction và hashes đã có trong `full_data_bundle_integrity.json` → `bundles.*.persisted`; yêu cầu exact input IDs/order, source bundle/checkpoint/config hashes, expit(GLM margin + raw tree correction), clipping/weight/epsilon, save-load và chunk/full parity≤1e-12. Chỉ reuse saved test predictions khi matching toàn bộ lineage; không dùng seed3407 fold OOF như test inference.

Nếu được cho phép tạo submission sau này: kiểm exact [id,is_fraud], ID/order299984, finite probabilities[0,1], template/rawtest hashes, output CSV SHA256 và recipe/component/versions provenance. Giữ nguyên existing submissions, không tự nộp Kaggle. Không có unresolved correctness blocker khi `final_validation.json.passed=true`; resource/convergence diagnostics tại E26. E26 không chạy E27, không tạo hay sửa submission.
'''
    (OUT/'experiment27_handoff.md').write_text(handoff,encoding='utf8')
    sections=[
    ('A. Quyết định điều hành',f"Đã hoàn thành fresh nested confirmation R21-01; giữ finalist đã khóa. Mean-fold AUC={c['mean_fold_AUC']:.12f}, AP={c['mean_fold_AP']:.12f}. Technical completion không phụ thuộc việc vượt0.950 hay development scores."),
    ('B. Finalist bất biến','GB0.75+B30.25 trong clipped probability-logit space EPS1e-6; score raw weighted logit, probability=expit(score). Không tuning weights, thresholds, calibration hoặc chọn model khác.'),
    ('C. Provenance',f"Train699960rows/24predictors, SHA `{p['inputs']['data/raw/train.csv']}`. E25 SHA `{p['E25_protocol_sha256']}`; E26 SHA `{sha256(CONFIG)}`. Source/data/split/package identities verified, original full-data bundles chỉ reference."),
    ('D. Split3407','Original make_splits: StratifiedKFold3 shuffle seed3407; J20% từ T, inner random_state3407+fold one-based. T466640/V233320/I373312/J93328. Saved exact indices/orderedIDs/SHA; I∩J=T∩V=∅, I∪J=T, mỗi row thuộc đúng một V; không thử split khác.'),
    ('E. GB method','Reuse E20: G5 separate60keys m50 CF5 seed731, log1p(amount,balance,hours), sparse train-only scaling/OHE+joint one-hot(minfrequency5), C0.01/lbfgs/max3000/tol1e-6. Correction tree input42A1features m20. In-sample GLM margins trên I/T có cross-fitted training TE; J/V transforms từ permitted training only.'),
    ('F. B3 method','Reuse E18 B2: exact42A1features, raw numeric StandardScaler, flags0/1, categorical OHE ignoreunknown, scaled clipped logit18TE; C0.3/lbfgs/max1000/tol1e-6. B3 correction LightGBM external init_score, không bỏ GLM base.'),
    ('G. Inner selection',table(tr[tr.phase.eq('inner')][['fold','model','stage','GLM_iterations','rounds','converged','fit_seconds']])),
    ('H. Outer refit',table(tr[tr.phase.eq('outer')][['fold','model','stage','training_rows','GLM_iterations','rounds','converged','fit_seconds']])+'\n\nFresh components fit T, đúng model-specific best iteration từ J; không eval_set V, không cố định279/1110 cho outer folds.'),
    ('I. Init-score và inference parity','Original saved historical GB/B3 probes và synthetic native objective/init-score tests pass. Fresh pipeline GLM+rawtree margin added exactly once, eval_init_score trên J; full heldout savedtree correction reload equality, probe1000rows fresh encoder/GLM/tree reconstruction và chunk137 parity≤1e-12. Shapes/dtypefloat64/finite/bounds đã kiểm; chi tiết init_score_parity.json.'),
    ('J. Fold metrics',table(f[['fold','model','roc_auc','average_precision']])+'\n\n'+table(pd.DataFrame([dict(model=k,**v) for k,v in m['models'].items()]))),
    ('K. OOF integrity','GB/B3/R21 banks đều699960uniqueIDs theo original roworder, seed3407, fold/target/prediction/protocolSHA; exactlyoneheldout prediction/row. R21 lưu rawscore và probability; full-data bundles/old seed42/2026foldmodels không được dùng cho OOF.'),
    ('L. Development vs confirmation',table(dev)+f"\n\nΔAUC3407 − mean(development42,2026) = {m['confirmation_minus_mean_development_AUC']:+.12f}, chỉ descriptive. Pooled OOF là diagnostic; arithmetic mean3fold AUC primary. Cùng examples và overlapping training scopes nên không coi independent datasets."),
    ('M. Convergence và reliability','12GLM và12LightGBM fits hoàn thành. Tất cảGLM converged với frozen maxiter, cả6innerboosters early-stop trướccap6000. Đã ghi n_iter/warnings/train–validation distributions/gaps, exactbestiterations/outertreecounts. Không nângbudget/đổi solver sau score. FoldSD(ddof1) descriptive, không generalization CI hay bias correction. Public0.95098 user-reported, không independentlyverified.'),
    ('N. Resources và resume',f"SequentialCPU≤2, không GPUtraining, không RAM/RSS/time veto. Stage wall {r['stage_wall_seconds']:.3f}s; CPU {r['CPU_seconds']:.3f}s; peak sampledRSS {r['peak_sampled_RSS_bytes']/2**30:.3f}GiB; minimumAvailable {r['minimum_available_RAM_bytes']/2**30:.3f}GiB, sampling0.5s. Scope includes36train/encodingstages, excludes notebook/test/hash overhead. Stage commits atomic; complete outputs checked before reuse; incomplete stages cannot be accepted. See resume_validation.json for actual replay; slow GLM is not restart trigger."),
    ('O. Historical integrity',f"{h['historical_files_checked']} pre-existing files hash-verified unchanged, bao gồm E25 và earlier history. {tests['tests_run']} tests actually executed, failures={len(tests['failures'])}, errors={len(tests['errors'])}, skips={len(tests['skipped'])}. Complete stage manifests/data/source/split hashes rechecked; no submission modifications."),
    ('P. Kết luận confirmation','Giữ R21-01 final. Fresh confirmation là quan sát mới của partition đã khóa trên cùng dataset, không independent finaltest. Score cao/thấp không mở lại selection; technical acceptance dựa correctness/convergence/coverage/protocol/integrity/report. Không điều chỉnh recipe theo confirmation hay Public.'),
    ('Q. E27 handoff','Đã tạo experiment27_handoff.md: verified existing full-dataGB279/B31110, reuse-vs-refit, source/schema/encoder/predictionlineage, requiredinference/submissionchecks. E27 chưa chạy; chưa tạo/nộp submission.')]
    report_text='# Experiment26 — Locked Finalist Confirmation\n\n'+'\n\n'.join('## '+title+'\n\n'+body for title,body in sections)+'\n'
    (OUT/'final_report_vi.md').write_text(report_text,encoding='utf8')
    command=f"& '{sys.executable}' -B -X utf8 '{ROOT/'scripts/run_experiment26_confirmation.py'}'"
    (OUT/'resume_instructions.md').write_text(f'# E26 resume/report\n\nRun/resume (verified completed stages reused):\n```powershell\n{command} --run\n```\n\nSaved-artifact report only, no fits:\n```powershell\n{command} --report\n```\n\nĐọc run_state.json và execution.stdout.log trước khi launch; single-worker lock ngăn duplicate. Không đổi protocol/source/data/splits. Không cần giải phóng RAM theo ngưỡng.\n',encoding='utf8')
    nb=nbformat.v4.new_notebook();cells=[nbformat.v4.new_markdown_cell('# Experiment26 — Locked Finalist Confirmation\nSaved-artifact report only; no fitting or E27 execution.'),nbformat.v4.new_code_cell("from pathlib import Path\nimport json\nimport pandas as pd\nfrom IPython.display import display, Markdown, Image\nROOT=Path(r'"+str(ROOT)+"')\nOUT=ROOT/'results/evaluations/experiment26_locked_confirmation'\ndef load(name): return json.loads((OUT/name).read_text(encoding='utf8'))\n")]
    for i,(title,body) in enumerate(sections):
        cells.append(nbformat.v4.new_markdown_cell('## '+title));cells.append(nbformat.v4.new_code_cell('display(Markdown('+repr(body)+'))'))
        if i==9:
            for name in plots:cells.append(nbformat.v4.new_code_cell('display(Image(filename=str(OUT/'+repr(name)+')))'))
    nb.cells=cells;nb.metadata=dict(kernelspec=dict(display_name='Python (ml-gpu)',language='python',name='python3'),language_info=dict(name='python'))
    path=ROOT/'notebooks/26_locked_finalist_confirmation.ipynb'
    execute_notebook(nb);nbformat.write(nb,str(path))
    code=[x for x in nb.cells if x.cell_type=='code'];assert all(x.execution_count is not None and not any(v.output_type=='error' for v in x.outputs) for x in code)
    atomic_json(OUT/'notebook_execution.json',dict(passed=True,report_only=True,code_cells=len(code),path=relative(path),executed_unix=time.time(),training_calls=0,E27_executed=False))
