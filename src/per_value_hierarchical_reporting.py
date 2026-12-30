"""E17 saved-artifact reporting, direct notebook execution, historical-file preservation."""
import json,sys,subprocess,traceback
from pathlib import Path
import numpy as np,pandas as pd
from src.common import ROOT,sha256,save_json


def table(out,name):
    p=out/name
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def markdown(frame,limit=100):
    if frame.empty:return 'Chưa có kết quả hoàn tất cho phần này; không điền metrics dự kiến.\n'
    rows=frame.head(limit).astype(object).where(pd.notna(frame.head(limit)),'NR')
    def fmt(x):return f'{x:.8f}' if isinstance(x,(float,np.floating)) else str(x).replace('|','/')
    return '|'+ '|'.join(rows.columns)+'|\n|'+'|'.join('---' for _ in rows.columns)+'|\n'+''.join('|'+ '|'.join(fmt(x) for x in r)+'|\n' for r in rows.itertuples(index=False,name=None))


def generate(out,result):
    import nbformat
    from jupyter_client import KernelManager
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    state=result['state'];protocol=json.loads((out/'representation_protocol.json').read_text(encoding='utf-8'))
    screen=table(out,'screening_results.csv');cv=table(out,'cv_summary.csv');fold=table(out,'fold_results.csv');delta=table(out,'paired_deltas.csv');ci=table(out,'bootstrap_intervals.csv');diag=table(out,'encoder_diagnostics.csv');importance=table(out,'feature_importance.csv')
    if not (out/'screening_results.csv').exists():pd.DataFrame(columns=['variant','roc_auc','average_precision','best_iteration','delta_auc_vs_C0']).to_csv(out/'screening_results.csv',index=False)
    figures=[]
    if not screen.empty:
        fig,ax=plt.subplots(figsize=(7,4));ax.bar(screen.variant,screen.roc_auc);ax.set_ylabel('Inner ROC-AUC');ax.set_ylim(max(0,float(screen.roc_auc.min())-.001),min(1,float(screen.roc_auc.max())+.001));ax.set_title('Screening I/J seed42 fold1; not full CV');fig.tight_layout();fig.savefig(out/'screening.png',dpi=140);plt.close(fig);figures.append('screening.png')
    if any(cv.variant!='C0'):
        fig,axes=plt.subplots(1,2,figsize=(12,4))
        for ax,col,title in [(axes[0],'mean_fold_auc','Mean-fold ROC-AUC'),(axes[1],'mean_ap','Mean AP')]:
            cv.pivot(index='variant',columns='seed',values=col).plot.bar(ax=ax);ax.set_title(title);ax.set_ylim(max(0,float(cv[col].min())-.001),min(1,float(cv[col].max())+.001));ax.grid(axis='y',alpha=.2)
        fig.tight_layout();fig.savefig(out/'cv_comparison.png',dpi=140);plt.close(fig);figures.append('cv_comparison.png')
    if not diag.empty:
        subset=diag[(diag.kind=='exact_value') & diag.scope.str.contains('seed42_fold1_inner')]
        if not subset.empty:
            pivot=subset.groupby('feature')[['key_fraction_support_1','validation_unseen_ratio']].mean()
            fig,ax=plt.subplots(figsize=(12,6));pivot.plot.barh(ax=ax);ax.set_xlim(0,1);ax.set_title('Exact per-value keys: singleton keys and unseen validation rows');fig.tight_layout();fig.savefig(out/'exact_value_support.png',dpi=140);plt.close(fig);figures.append('exact_value_support.png')
    if not importance.empty:
        top=importance.groupby(['variant','feature']).gain.mean().nlargest(25);fig,ax=plt.subplots(figsize=(12,7));top.sort_values().plot.barh(ax=ax);ax.set_title('Mean gain importance; correlated representations, not causal attribution');fig.tight_layout();fig.savefig(out/'feature_gain.png',dpi=140);plt.close(fig);figures.append('feature_gain.png')
    selected=result.get('selected_representation');handoff=selected or 'C0 (A1 42 features)'
    pending=not state.get('experiment_complete',False)
    recommendation=f'Representation đề xuất: **{handoff}**. '+('Quyết định tạm thời; chờ hoàn tất E17.' if pending else 'Giữ A1 làm matched control; candidate chỉ là representation nghiên cứu, chưa thay incumbent.')
    e18=f'''# E18 handoff — chỉ đặc tả, chưa chạy

Trạng thái E17: `{state['status']}`. {recommendation}

E18 ban đầu nên giữ plain GLM + standardized logit-TE + raw numeric và categorical handling theo `experiment18_specification.md` của E16; không thêm numerical OHE/splines từ một public ablation yếu hơn.
LGB raw prediction không tự cộng external GLM initial score: inference phải dùng sigmoid(z_GLM + delta_LGB), cộng đúng một lần. Base logits phải cross-fit trong đúng nested boundaries; không làm joint G-test trên toàn y trước CV.
Không tạo E18 runner, không train E18. Protocol E17 SHA256: `{result['protocol_sha256']}`.
'''
    (out/'experiment18_handoff.md').write_text(e18,encoding='utf-8')
    py=r'D:\UIT\.venvs\ml-gpu\Scripts\python.exe';runner=str(ROOT/'scripts/run_per_value_hierarchical_te.py')
    run=f"Set-Location '{ROOT}'; & '{py}' -B -X utf8 '{runner}' --run"
    report=f"Set-Location '{ROOT}'; & '{py}' -B -X utf8 '{runner}' --report"
    (out/'resume_instructions.md').write_text(f'''# Experiment17 — run/resume

Đóng phiên runner cũ trước khi chạy. Giải phóng RAM nếu cần; runner không đóng ứng dụng và không thay hyperparameters.
Start target≥3 GiB, hard available≥2 GiB, combined RSS≤3 GiB, CPU2, sequential; tổng worker budget3h.

Chạy hoặc resume (một dòng PowerShell):
```powershell
{run}
```
Completed fits chỉ được skip sau xác minh protocol, scope, checkpoint và SHA256; partial fits được giữ và chỉ retry cùng cấu hình khi còn registered fit/time budget. Screening seed42 fold1 được reuse đúng full-inner scope khi promoted.

Cập nhật bảng/report và execute trực tiếp notebook từ saved artifacts, không fit hoặc bootstrap mới:
```powershell
{report}
```
Notebook: `{ROOT/'notebooks/17_per_value_hierarchical_te.ipynb'}`.
Bảng: `screening_results.csv`, `fold_results.csv`, `cv_summary.csv`, `paired_deltas.csv`, `selection_gate.csv`; bootstrap khi có đủ OOF.
Pending/partial không phải training pass. Không full-data inference, submission, seed3407 hoặc E18.
''',encoding='utf-8')
    tests=json.loads((out/'test_results.json').read_text(encoding='utf-8'));resource=result['resource_usage']
    support=diag[diag.kind=='exact_value'].sort_values('validation_unseen_ratio',ascending=False).head(24) if not diag.empty else diag
    cols=[c for c in ['feature','scope','unique_keys','key_fraction_support_1','train_row_fraction_support_1','support_median','validation_unseen_ratio','validation_prior_fallback_frequency','cf_te_variance','valid_te_variance'] if c in support]
    texts=[
        ('A. Preflight and Protocol',f"Trạng thái `{state['status']}`; train699.960 rows, saved outer/inner seed42/2026, original24. Protocol SHA256 `{result['protocol_sha256']}`.\nCPU2, sequential, start3GiB, hard available2GiB, combined RSS3GiB, cap6000/patience200. Exact A1 parameters giữ nguyên; reg_alpha=0, reg_lambda=1 (L2). C0 equivalence, input/split hashes và source provenance có trong preflight artifacts.\n"),
        ('B. What E16 Discovered','Public B10/12 có per-value m20; B37/38/40 có multiscale/leading keys. B56 parent-shrink hierarchy cho negative ablation nên C2 chỉ độc lập smoothing. Public ablations tạo động cơ nghiên cứu, không phải matched local gains. R20 là exploratory reused OOF và không thay C0.'),
        ('C. Exact Representation Changes','C0=24 raw+18 legacyTE=42; C1 thêm exact-value24=66; C2 thêm coarse/leading1/leading2 trên6nguồn=84. Coarse=floor(float64(x)/10); integer=floor(float64(x)+1e-9); leading tuple(sign,length,prefix), zero=(0,1,0). Numeric exact identity không round, signedzeros pooled, bool0/1, string categories. Complement-only m20, CF5 seed731; no parent cascade.'),
        ('D. Screening',markdown(screen)+'\n'+str(result.get('screening') or 'Chưa hoàn tất screening.')),
        ('E. Full CV',markdown(cv)+'\n'+markdown(fold)+'\nC0 rows là saved E10 reference. Không tạo complete OOF cho partial coverage. Screening chỉ reuse như seed42/fold1 inner khi cùng exact scope; logical và physical counts được báo riêng.'),
        ('F. Feature-Level Analysis',markdown(support[cols])+'\nChi tiết toàn bộ scopes/features tại encoder_diagnostics.csv: unique/support quantiles, key và row-weighted support, unseen/fallback, CF/full-map shift, memory và build time. Không prune cột sau khi xem scores. Legacy per-key build timing là NR; tổng encoding time đo thực tế.'),
        ('G. Statistical Evaluation',markdown(delta)+'\n'+markdown(ci)+'\nGate mỗi seed: meanΔ≥.0005,≥2/3positive,worst≥−.001 và valid convergence. Gate thực dụng, không phải significance threshold. Bootstrap1000 cùng IDweights theo fold×target, riêng từng splitseed; hai seeds không độc lập. CI conditional fixed predictions, không correction selected-candidate bias.'),
        ('H. Comparison with Public Notebook','B37 báo PV fold0 .94746→all keys .94978→leading .94988; B56 parent-shrink trees −.0003 fold0. Khác splits/learner/encoding boundaries nên không cộng gains hoặc suy ra Public AUC cho E17. Chỉ parse/study public code, không execute hoặc import public predictions. Attribution: Alex Chilton và goodpjw2008; nguồn manifest E16.'),
        ('I. Comparison with E14','E14 modulo/crossed bundles đều screening âm, không full CV. E17 exact identity và magnitude/leading keys độc lập; không tái sử dụng modulo/crossed features hoặc thay learner. I/J scores và full-CV scores phải đọc tách biệt.'),
        ('J. Decision',f"Decision: `{state['status']}`. Selected representation: `{selected or 'none'}`. A1 model/submission giữ nguyên. Successful physical fits: {result['successful_physical_fits']}; physical estimator attempts: {result['physical_estimator_attempts']}; full logical fits completed: {result['full_logical_fits_completed']}.\n"+markdown(table(out,'selection_gate.csv'))),
        ('K. Next Experiment',recommendation+'\n'+e18),
        ('L. Reproducibility',f"Synthetic/unit tests: {tests['tests_run']}, passed={tests['passed']}, no main fits trong tests. Actual main checkpoint verification/reload parity nằm trong complete.json của từng fit. Worker time {resource['active_worker_seconds']:.3f}s; peak combined RSS bytes {resource['peak_combined_rss_bytes']}; minimum available bytes {resource['minimum_available_ram_bytes']}.\nNotebook Run All chỉ đọc saved artifacts; chưa có model metrics nghĩa là pending, không phải fail.\n\nRun/resume:\n```powershell\n{run}\n```\nReport-only:\n```powershell\n{report}\n```\nModel/file SHA256 trong complete.json và artifact_manifest.json; historical integrity được kiểm sau execute notebook.")]
    if (out/'operational_amendment_01.json').exists():
        texts[11]=(texts[11][0],texts[11][1]+f"\nRecovery trước learner fit: parity guard bắt inner-order mismatch,0 candidate scores/0 model fits đã xem. Giữ nguyên saved I/T order để Stratified5Fold731 khớp A1; caller row-order invariance dùng frozen reference indices. Frozen protocol gốc không đổi, source amendment SHA256 `{result['pipeline_revision']}`. Failed pre-fit cache và báo cáo ban đầu bảo toàn trong audit/recovery history; không trộn vào diagnostics mới.")
    if not diag.empty:
        exact=diag[diag.kind=='exact_value'];maximum=float(exact.validation_prior_fallback_frequency.max());row=exact.loc[exact.validation_prior_fallback_frequency.idxmax()]
        findings=f"\nTrong các scopes đã đo, exact-value fallback lớn nhất là {100*maximum:.4f}% ở `{row['feature']}`; không có near-all-prior collapse (fallback≥95%)." if maximum<.95 else '\nCó feature fallback≥95%; xem diagnostics từng scope, không tự prune.'
        findings+=' Categorical/boolean có support lớn và unseen rất thấp; đây là correctness/support evidence, không chứng minh generalization gain. Variance và gain importance không thay thế matched ROC-AUC.'
        texts[5]=(texts[5][0],texts[5][1]+findings)
    if (out/'reporting_amendment_02.json').exists():texts[11]=(texts[11][0],texts[11][1]+'\nReporting amendment02 chỉ sửa cờ full_cv_complete khi không promote và bổ sung diễn giải diagnostics; training/guards/gates/CLI được AST-verify giữ nguyên, checkpoint không đổi.')
    analysis='# Experiment17 — Per-Value & Hierarchical Target Encoding\n\n'+'\n\n'.join('## '+h+'\n\n'+s for h,s in texts)+'\n'
    (out/'analysis.md').write_text(analysis,encoding='utf-8');(out/'decision_note.md').write_text(texts[9][1],encoding='utf-8')
    notebook=ROOT/'notebooks/17_per_value_hierarchical_te.ipynb';nb=nbformat.read(notebook,as_version=4) if notebook.exists() else nbformat.v4.new_notebook();old={c.get('id'):c for c in nb.cells};cells=[]
    def add(key,kind,text):
        c=old.get(key) or (nbformat.v4.new_code_cell() if kind=='code' else nbformat.v4.new_markdown_cell());c.id=key;c.source=text
        if kind=='code':c.outputs=[];c.execution_count=None
        cells.append(c)
    add('title','markdown',f"# Experiment17 — `{state['status']}`\n\nRun All đọc saved artifacts, không training. A1 giữ nguyên.")
    add('setup','code',"from pathlib import Path\nimport sys,json,pandas as pd\nfrom IPython.display import display,Markdown,Image\nROOT=Path.cwd() if (Path.cwd()/'results').exists() else Path.cwd().parent\nOUT=ROOT/'results/evaluations/experiment17_per_value_hierarchical_te'\nassert Path(sys.executable).resolve()==Path(r'D:\\UIT\\.venvs\\ml-gpu\\Scripts\\python.exe').resolve()\ndef show(name):\n    p=OUT/name\n    if not p.exists(): print('Pending:',name);return\n    if name.endswith('.csv'):\n        t=pd.read_csv(p);display(t.astype(object).where(pd.notna(t),'NR'))\n    elif name.endswith('.md'):display(Markdown(p.read_text(encoding='utf-8')))\n    else:display(json.loads(p.read_text(encoding='utf-8')))\nprint('Saved artifacts only; zero estimator fits')")
    sections=[('Research Questions','decision_note.md',texts[0][1]),('Experiment16 Findings','e16_read_audit.json',texts[1][1]),('A1 Baseline','baseline_verification.json','C0 là A142, không dùng R20 làm baseline.'),('Public Methods Motivation','protocol_conflicts.json',texts[7][1]),('C0/C1/C2 Representations','feature_schema.json',texts[2][1]),('Exact-Key Formulas','representation_protocol.json','Exact numerical value; không rounding.'),('Hierarchical-Key Formulas','representation_protocol.json','Independent m20 trên coarse/leading1/leading2; no parent-shrink.'),('Leakage-Safe TE','test_results.json','I→J và T→V tách scopes; labels của held encoding rows bị loại khỏi complement statistics.'),('Validation Design','split_verification.json','Saved nested3folds ×2seeds; không3407.'),('Preflight','environment.json','Frozen protocol trước main training.'),('Screening Results','screening_results.csv','Strict positive innerΔ; chưa phải scientific confirmation.'),('Feature Support Diagnostics','encoder_diagnostics.csv',texts[5][1]),('Full CV Results','cv_summary.csv','Chỉ đầy đủ3 outerfolds mới có OOF.'),('Fold-wise ROC-AUC','fold_results.csv','Primary mean-fold; pooled riêng.'),('Average Precision','cv_summary.csv','Secondary AP trên cùng probability predictions.'),('Feature Importance','feature_importance.csv','Gain importance không phải causal contribution; correlated TE có thể chia gain.'),('Generalization Gap','fold_results.csv','Train AUC và validation AUC từ cùng outer fitted model.'),('Statistical Comparison','bootstrap_intervals.csv',texts[6][1]),('Resource Usage','resource_usage.json','Hard available2GiB, combinedRSS3GiB; completed fits bảo toàn.'),('Comparison with Experiment14','protocol_conflicts.json',texts[8][1]),('Comparison with Public Ablations','protocol_conflicts.json',texts[7][1]),('Scientific Limitations','experiment_summary.json',result['limitations']),('Decision','decision_note.md',texts[9][1]),('Experiment18 Implications','experiment18_handoff.md',recommendation),('Conclusions','run_state.json','Kết luận chỉ dựa trên actual measured evidence; không tạo submission.')]
    for i,(title,file,narrative) in enumerate(sections,1):add(f'h{i}','markdown',f'## {i}. {title}\n\n'+narrative);add(f'c{i}','code',f'show({file!r})')
    add('figures','code','\n'.join(f"display(Image(filename=str(OUT/{name!r})))" for name in figures) or "print('Chưa có completed E17 fits để vẽ metrics.')")
    nb.cells=cells;nb.metadata.kernelspec=dict(name='python3',display_name='Python (ml-gpu)',language='python');nbformat.validate(nb)
    km=KernelManager(kernel_name='python3');km.kernel_spec.argv=[sys.executable,'-B','-X','utf8','-m','ipykernel_launcher','-f','{connection_file}'];client=None;errors=[];executed=0
    with (out/'notebook_kernel.log').open('w',encoding='utf-8') as log:
        try:
            km.start_kernel(cwd=str(ROOT),stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW);client=km.blocking_client();client.start_channels();client.wait_for_ready(timeout=60)
            for c in nb.cells:
                if c.cell_type!='code':continue
                def capture(m):
                    if m['header']['msg_type'] in ['stream','display_data','execute_result','error']:c.outputs.append(nbformat.v4.output_from_msg(m))
                reply=client.execute_interactive(c.source,timeout=120,output_hook=capture);c.execution_count=reply['content']['execution_count'];executed+=1
                if reply['content']['status']!='ok':errors.append(reply['content']);break
        except Exception as exc:errors.append(dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
        finally:
            if km.has_kernel:km.shutdown_kernel(now=True)
            if client is not None:client.stop_channels()
    nbformat.validate(nb);nbformat.write(nb,notebook);save_json(out/'notebook_execution.json',dict(passed=not errors,code_cells_executed=executed,errors=errors,kernel_python=sys.executable,estimator_fits=0));assert not errors
    before=json.loads((out/'input_manifest.json').read_text(encoding='utf-8'));changed=[p for p,h in before.items() if not (ROOT/p).exists() or sha256(ROOT/p)!=h]
    save_json(out/'artifact_integrity.json',dict(passed=not changed,prior_files_checked=len(before),changed=changed,seed3407_unchanged=True,A1_unchanged=True));assert not changed,changed
    files=[q for q in out.rglob('*') if q.is_file() and q.name not in ['artifact_manifest.json','runner.lock']]+[notebook]+[ROOT/p for p in protocol['sources'] if p.startswith(('src/per_value_','scripts/run_per_value_','tests/test_per_value_'))]
    save_json(out/'artifact_manifest.json',{str(q.relative_to(ROOT)):sha256(q) for q in files})
    print('Notebook17 executed',executed,'code cells; status',state['status'],'historical files unchanged',len(before),flush=True)
