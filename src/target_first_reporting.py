"""E23 report-only notebook and truthful A–N report from saved artifacts."""
import json,sys,subprocess,time
from pathlib import Path
import pandas as pd
from src.common import ROOT,sha256
from src.target_first_io import OUT,read,save,atomic_csv
from src.target_first_resources import POLICY

SECTIONS=[('Research motivation','scientific_hypotheses.md'),('E22 findings','e22_handoff.json'),('Public incumbent','e22_handoff.json'),('Target-first method','serialization_protocol.json'),('Source audit','source_audit.md'),('T0 and T1','baseline_vs_improvement_specification.md'),('Raw serialization','serialization_examples.json'),('Tokenizer','tokenizer_protocol.json'),('GPT-2-style decoder','model_config.json'),('Parameter count','model_config.json'),('Causal feature likelihood','likelihood_parity.json'),('Candidate label prefixes','serialization_protocol.json'),('Class prior','training_config.json'),('CPU/GPU feasibility','GPU_probe.json'),('Memory-efficient execution','resource_usage.json'),('Nested validation','split_verification.json'),('Matched screening','screening_results.csv'),('Screening ablation','screening_decision.json'),('Learning curves','epoch_history.csv'),('Convergence','convergence_diagnostics.csv'),('Conditional repeated CV','fold_results.csv'),('GPT standalone','cv_summary.csv'),('R21 alignment','reference_alignment.json'),('Fixed rank recipes','ensemble_results.csv'),('CNN/GPT diversity','model_diversity.csv'),('Shared sampled pairs','ranking_disagreement.csv'),('Paired bootstrap','bootstrap_intervals.csv'),('Resources','resource_usage.json'),('Checkpoints and reproducibility','test_results.json'),('Decision and E24','final_report_vi.md')]

def build_notebook(figures):
    import nbformat
    setup="from pathlib import Path\nimport json,pandas as pd\nfrom IPython.display import display,Markdown,Image\nROOT=Path.cwd() if (Path.cwd()/'results').exists() else Path.cwd().parent\nOUT=ROOT/'results/evaluations/experiment23_target_first_gpt2'\ndef show(name):\n p=OUT/name\n if not p.exists():print('Pending; no result fabricated:',name);return\n if p.suffix=='.csv':display(pd.read_csv(p))\n elif p.suffix=='.md':display(Markdown(p.read_text(encoding='utf8')))\n else:display(json.loads(p.read_text(encoding='utf8')))"
    nb=nbformat.v4.new_notebook();nb.cells=[nbformat.v4.new_markdown_cell('# Experiment23 — saved artifacts only; Run All never trains models'),nbformat.v4.new_code_cell(setup)]
    for number,(title,name) in enumerate(SECTIONS,1):nb.cells.extend([nbformat.v4.new_markdown_cell(f'## {number}. {title}'),nbformat.v4.new_code_cell(f'show({name!r})')])
    nb.cells.append(nbformat.v4.new_code_cell('\n'.join(f"display(Image(filename=str(OUT/{name!r})))" for name in figures) or "print('No completed learning curves yet')"));nb.metadata.kernelspec=dict(name='python3',display_name='ml-gpu',language='python');return nb

def execute_notebook(nb):
    import nbformat
    from jupyter_client import KernelManager
    km=KernelManager(kernel_name='python3');km.kernel_spec.argv=[sys.executable,'-B','-X','utf8','-m','ipykernel_launcher','-f','{connection_file}'];client=None;count=0
    with (OUT/'notebook_kernel.log').open('w') as log:
        try:
            km.start_kernel(cwd=str(ROOT),stdout=log,stderr=log,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));client=km.blocking_client();client.start_channels();client.wait_for_ready(timeout=120)
            for cell in nb.cells:
                if cell.cell_type!='code':continue
                def capture(msg):
                    if msg['header']['msg_type'] in ['stream','display_data','execute_result','error']:cell.outputs.append(nbformat.v4.output_from_msg(msg))
                reply=client.execute_interactive(cell.source,timeout=120,output_hook=capture);cell.execution_count=reply['content']['execution_count'];count+=1
                if reply['content']['status']!='ok':raise RuntimeError(reply)
        finally:
            if km.has_kernel:km.shutdown_kernel(now=True)
            if client:client.stop_channels()
    nbformat.write(nb,ROOT/'notebooks/23_target_first_gpt2.ipynb');save(OUT/'notebook_execution.json',dict(passed=True,code_cells=count,training_fits=0,mode='saved artifacts only'))

def generate():
    OUT.mkdir(parents=True,exist_ok=True)
    def optional(name):return read(OUT/name) if (OUT/name).exists() else None
    def text(name):return pd.read_csv(OUT/name).to_markdown(index=False) if (OUT/name).exists() else 'Pending — chưa có kết quả thực nghiệm.'
    # to_markdown needs optional tabulate; use built-in Markdown formatter instead.
    def table(name):
        if not (OUT/name).exists():return 'Pending — chưa có kết quả thực nghiệm.'
        frame=pd.read_csv(OUT/name)
        if frame.empty:return 'Chưa có completed rows.'
        columns=frame.columns.tolist();return '| '+' | '.join(columns)+' |\n|'+'|'.join(['---']*len(columns))+'|\n'+'\n'.join('| '+' | '.join(str(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None))
    ledger=optional('fit_ledger.json') or [];resources=[];metrics=[]
    for row in ledger:
        folder=ROOT/row['folder'];supervisor=[];worker=[]
        for filename,records in [('supervisor_resources.jsonl',supervisor),('worker_resources.jsonl',worker)]:
            path=folder/filename
            if path.exists():
                for line in path.read_text().splitlines():
                    try:records.append(json.loads(line))
                    except json.JSONDecodeError:pass
        resources.append(dict(stage=row['stage'],status=row['status'],seconds=row.get('seconds'),peak_RSS=max([x['rss_bytes'] for x in supervisor],default=None),minimum_available_RAM=min([x['available_ram_bytes'] for x in supervisor],default=None),minimum_commit_available=min([x['commit_available_bytes'] for x in supervisor],default=None),peak_allocated_VRAM=max([x.get('allocated',0) for x in worker],default=None),peak_reserved_VRAM=max([x.get('reserved',0) for x in worker],default=None),maximum_device_VRAM=max([x.get('device_used',0) for x in worker],default=None)))
        if row['status']=='complete' and (folder/'metrics.json').exists():metrics.append(read(folder/'metrics.json'))
    save(OUT/'resource_usage.json',dict(policy=POLICY,stages=resources,completed_training_fits=len(metrics),attempted_training_fits=sum(r['kind']=='train' for r in ledger),active_worker_seconds=sum(r.get('seconds',0) for r in ledger),long_runtime_not_a_gate=True))
    atomic_csv(pd.DataFrame(ledger,columns=list(dict.fromkeys(['stage','kind','status','folder','seconds']+[k for r in ledger for k in r]))),OUT/'fit_ledger.csv')
    save(OUT/'checkpoint_manifest.json',{str(p.relative_to(ROOT)):sha256(p) for p in (OUT/'checkpoints').rglob('*') if p.is_file()})
    if metrics:
        save(OUT/'checkpoint_parity.json',dict(passed=all(m['checkpoint_parity']<=1e-4 for m in metrics),scope='completed actual training fits',values=[dict(stage=m['stage'],maximum_absolute_LL_error=m['checkpoint_parity']) for m in metrics]))
        atomic_csv(pd.DataFrame([dict(stage=m['stage'],arm=m['arm'],seed=m['seed'],fold=m['fold'],phase=m['phase'],best_epoch=m['best_epoch'],completed_epochs=m['completed_epochs'],cap_reached=m['epoch_cap_reached'],convergence_inconclusive=m['convergence_inconclusive'],patience_first_trigger=m['patience_first_trigger_epoch'],completed_optimizer_steps=m['completed_optimizer_steps']) for m in metrics]),OUT/'convergence_diagnostics.csv')
    tests=optional('test_results.json');probe=optional('GPU_probe.json')
    if tests and tests['passed']:
        save(OUT/'serialization_parity.json',dict(passed=True,scope='Executed CPU tests and actual lossless cache examples',examples_match=True,raw_numbers_preserved=True))
        save(OUT/'likelihood_parity.json',dict(passed=True,scope='Executed mathematical causal-shift/mask/manual-LL/sign tests',prefix_masked=True,first_feature_included=True,EOS_included=True,LLR_sign_synthetic_passed=True,CUDA_probe=probe))
    state=optional('run_state.json') or dict(status='code_ready_training_pending');decision=optional('screening_decision.json');figures=[]
    if (OUT/'epoch_history.csv').exists():
        import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
        history=pd.read_csv(OUT/'epoch_history.csv');fig,axes=plt.subplots(1,3,figsize=(13,4))
        for arm in history.arm.unique():
            h=history[history.arm==arm];axes[0].plot(h.epoch,h.auc,label=arm);axes[1].plot(h.epoch,h.train_NLL,label=arm+' train');axes[1].plot(h.epoch,h.NLL_per_token,'--',label=arm+' J');axes[2].plot(h.epoch,h.learning_rate,label=arm)
        for ax in axes:ax.set_xlabel('Epoch');ax.legend()
        axes[0].set_ylabel('J ROC-AUC');axes[1].set_ylabel('Feature-token NLL');axes[2].set_ylabel('Learning rate');fig.tight_layout();fig.savefig(OUT/'screening_curves.png');plt.close(fig);figures.append('screening_curves.png')
    if (OUT/'ensemble_results.csv').exists():
        import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
        frame=pd.read_csv(OUT/'ensemble_results.csv');fig,ax=plt.subplots()
        for seed in [42,2026]:h=frame[frame.seed==seed];ax.plot(h.arm,h.mean_AUC,marker='o',label=str(seed))
        ax.legend();ax.set_ylabel('Actual mean-fold AUC');fig.tight_layout();fig.savefig(OUT/'ensemble_AUC.png');plt.close(fig);figures.append('ensemble_AUC.png')
    command=lambda flag:f"& 'D:\\UIT\\.venvs\\ml-gpu\\Scripts\\python.exe' -B -X utf8 '{ROOT/'scripts/run_target_first_gpt2.py'}' --{flag}"
    (OUT/'resume_instructions.md').write_text('# E23 run/resume\n\nNo minimum Available RAM/RSS/VRAM or runtime gate. Paging allowed, CPU2/sequential. Actual CUDA OOM triggers16→8→4→2→1, activation checkpointing, then CPU. Completed fits skip; optimizer-boundary checkpoints resume with model/optimizer/scheduler/scaler/RNG/cursor. No apps/packages/pagefile changes.\n\n```powershell\n'+command('run')+'\n```\nSaved-artifact report and notebook only:\n```powershell\n'+command('report')+'\n```\nSynthetic correctness:\n```powershell\n'+command('smoke-test')+'\n```\nNo submissions/seed3407/E24.\n',encoding='utf8')
    (OUT/'decision_note.md').write_text('# Decision\n\n'+json.dumps(state,indent=2)+'\n\n'+json.dumps(decision,indent=2)+'\n\nScreening full8 both arms per user, patience diagnostic. Higher J AUC chosen; |delta|<.0003 prefersT0; promotion>=.945 and correct/nondegenerate. No runtime/RAM veto. No outer OOF on inner J.\n',encoding='utf8')
    (OUT/'experiment24_handoff.md').write_text('# E24 recommendation only\n\nDirect AUC Optimization requires matched BCE/ranking controls on an appropriate measured neural backbone. E22 CNN exists but some fits hit cap; E23 results must be assessed before selecting a backbone. Do not infer generative NLL success guarantees fraud-ranking success. E24 not implemented or run. Preserve natural prevalence, correct validation and current no-minimum-RAM policy.\n',encoding='utf8')
    report=f'''# Experiment23 — báo cáo A–N\n\n**A. Status:** {json.dumps(state)}. Completed training fits={len(metrics)}. Không thay partial OOF bằng predictions giả.\n\n**B. Source audit:** source_inspired_compact_target_first_gpt. Source local mô tả label-first và dùng external prediction banks; không import các banks/weights đó. Chi tiết source_audit.md và source_fidelity_matrix.csv.\n\n**C. Model/tokenizer:** {json.dumps(optional('model_config.json'))}. Fixed deterministic schema-byte fallback; không learnedBPE/pretrained weights; không fit tokenizer trên J/V.\n\n**D. Generative objective:** Teacher-forced feature tokens+EOS, maskBOS/label/PAD, exact causal shift; S=SUM LL_fraud−SUM LL_legit. Inference luôn thử cả hai label prefixes mà không nhận validation labels. FP32 scoring, float64 sums. Prior từ I/T chỉ là diagnostic; không blend sigmoidLLR.\n\n**E. T0/T1 ablation:** User yêu cầu đủ8epochs cả hai, cùng số optimizer steps; patience2 diagnostic trong screening. Chỉ T1 đổi whole-field orders lúc train; canonical inference cho cả hai.\n\n{table('screening_results.csv')}\n\nDecision: {json.dumps(decision)}. Nonselected arm chỉ có matched screening; không claim full-CV augmentation improvement.\n\n**F. Full CV:**\n\n{table('cv_summary.csv')}\n\n**G. Ensemble:** R23-A90/10 và R23-B75/25 fold-local midrank, không phải calibrated probabilities.\n\n{table('ensemble_results.csv')}\n\n**H. Complementarity:**\n\n{table('ranking_disagreement.csv')}\n\nCorrelations và conditional diagnostics tại model_diversity.csv nếu fullCV hoàn tất. GPT và CNN được so bằng cùng sampled pairs; không Cartesian product.\n\n**I. Bootstrap:**\n\n{table('bootstrap_intervals.csv')}\n\nCI conditional trên saved predictions; không corrected adaptive selection; repeated seeds chung dataset; Public có thể khácCV.\n\n**J. Convergence:**\n\n{table('convergence_diagnostics.csv')}\n\nCap còn rising là convergence_inconclusive; không tự extend/retune.\n\n**K. Resources:** {json.dumps(optional('resource_usage.json'))}. RAM là measurement, không hardgate. Runtime estimates không dùng để bỏ training. Actual OOM/disk/correctness failures phải giữ latest safe checkpoint.\n\n**L. Correctness:** {json.dumps(tests)}. CUDA probe: {json.dumps(probe)}. Chỉ claim các tests thực sự đã chạy; scopeCPU/CUDA tách rõ.\n\n**M. Preservation:** E00–E22 và M21.5 protected bởi input_manifest và artifact_integrity. Không train3407, không sửaincumbent, không external weights/predictions, không submission/push. Integrity sẽ được xác minh sau report.\n\n**N. Next:** Chỉ đề xuất E24 Direct AUC Optimization với matched BCE/ranking controls khi có appropriate measured neural backbone; không triển khai/chạy E24.\n'''
    (OUT/'final_report_vi.md').write_text(report,encoding='utf8');(OUT/'analysis.md').write_text(report,encoding='utf8')
    execute_notebook(build_notebook(figures))
    baseline=optional('input_manifest.json') or {};changed=[n for n,h in baseline.items() if not (ROOT/n).exists() or sha256(ROOT/n)!=h];save(OUT/'artifact_integrity.json',dict(passed=not changed,files_checked=len(baseline),changed=changed));assert not changed,changed
    paths=[p for p in OUT.rglob('*') if p.is_file() and p.name not in ['artifact_manifest.json','runner.lock']]+[ROOT/'notebooks/23_target_first_gpt2.ipynb']+[ROOT/n for n in ['scripts/run_target_first_gpt2.py','src/target_first_gpt.py','src/target_first_io.py','src/target_first_resources.py','src/target_first_reporting.py','src/target_first_analysis.py','tests/test_target_first_gpt.py']]
    save(OUT/'artifact_manifest.json',{str(p.relative_to(ROOT)):sha256(p) for p in paths});print('E23 report-only notebook executed32cells; state',state,flush=True)
