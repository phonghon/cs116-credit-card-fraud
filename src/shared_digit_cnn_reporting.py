"""E22 saved-artifact reporting; notebook never trains models."""
import json,sys,subprocess
from pathlib import Path
import pandas as pd
from src.common import ROOT,sha256

def artifact_paths(out,notebook):
    # Windows byte-range locks deliberately deny reading runner.lock while we own it.
    paths=[p for p in out.rglob('*') if p.is_file() and p.name not in ['artifact_manifest.json','runner.lock']]
    return paths+[notebook]+[ROOT/n for n in ['scripts/run_shared_digit_cnn.py','src/shared_digit_cnn.py','src/shared_digit_cnn_reporting.py','src/shared_digit_resources.py','tests/test_shared_digit_cnn.py','tests/test_shared_digit_resources.py']]
def generate(out):
    import nbformat
    from jupyter_client import KernelManager
    def obj(name):return json.loads((out/name).read_text()) if (out/name).exists() else None
    state=obj('run_state.json');screen=pd.read_csv(out/'screening_results.csv').to_string(index=False) if (out/'screening_results.csv').exists() else 'Pending; no screening metrics fabricated.'
    command=lambda flag:f"& 'D:\\UIT\\.venvs\\ml-gpu\\Scripts\\python.exe' -B -X utf8 '{ROOT/'scripts/run_shared_digit_cnn.py'}' --{flag}"
    (out/'resume_instructions.md').write_text('# E22 resume\n\nUser-authorized memory policy supersedes original resource thresholds: low physical RAM or RSS>3GiB does not stop E22. Existing Windows paging is allowed; no pagefile settings/apps/packages changed. Stop for actual allocation failure or critical commit headroom<128MiB; CPU2/sequential/VRAM4.5GiB unchanged. Worker budget24h allows slower paging. See user_authorized_memory_amendment.json. Architecture/optimizer/effective batch/CV/gates unchanged. Completed fits verify checkpoints and skip; interrupted fits resume last fully completed epoch and optimizer/RNG.\n\n```powershell\n'+command('run')+'\n```\nReport only:\n```powershell\n'+command('report')+'\n```\nSynthetic correctness only:\n```powershell\n'+command('smoke-test')+'\n```\nNotebook Run All loads saved artifacts. No submissions/seed3407/E23.\n',encoding='utf8')
    decision=obj('screening_decision.json');(out/'decision_note.md').write_text('# Decision\n\n'+json.dumps(state,indent=2)+'\n\n'+json.dumps(decision,indent=2)+'\n\nAUC>=.946 fixed screening gate. No matched inner ensemble claim: existing outer OOF is not a held-out reference on J. No architecture/weight/epoch rescue. Full CV files exist only after all6folds complete.\n',encoding='utf8')
    (out/'experiment23_handoff.md').write_text('# Recommendation only\n\nNext planned study is Target-first GPT-2 under a separate frozen protocol and compute feasibility audit. E22 has not implemented E23. Preserve raw lexical precision, train-only vocabularies and proper nested epoch selection. Do not treat any negative CNN screening as evidence that external language models must succeed. No Public forecast.\n',encoding='utf8')
    (out/'analysis.md').write_text('# Experiment22 Shared Digit CNN\n\nState: '+json.dumps(state)+'\n\nFidelity: source_inspired_controlled_adaptation; original architecture/optimizer/tokenizer not inspectable. See source_audit.md.\n\nScreening:\n'+screen+'\n\nDecision:\n'+json.dumps(decision,indent=2)+'\n\nGPU probe:\n'+json.dumps(obj('gpu_probe.json'),indent=2)+'\n\nResources:\n'+json.dumps(obj('resource_usage.json'),indent=2)+'\n\nTests:\n'+json.dumps(obj('test_results.json'),indent=2)+'\n\nOnly labeled training used. No TE, external weights/OOF, test predictions, submissions, or seed3407. Conditional bootstraps are not selection-bias corrected; repeated seeds share the dataset. Rank recipe is diagnostic only. Raw test used for structural lexical audit only.\n',encoding='utf8')
    figures=[]
    if (out/'epoch_history.csv').exists():
        import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
        h=pd.read_csv(out/'epoch_history.csv');fig,axes=plt.subplots(1,2,figsize=(10,4));axes[0].plot(h.epoch,h.roc_auc);axes[0].set(xlabel='Epoch',ylabel='Inner-J ROC-AUC',title='Screening only');axes[1].plot(h.epoch,h.train_loss,label='I training');axes[1].plot(h.epoch,h.validation_loss,label='J validation');axes[1].legend();axes[1].set(xlabel='Epoch',ylabel='BCE');fig.tight_layout();fig.savefig(out/'screening_curve.png');plt.close(fig);figures.append('screening_curve.png')
    if (out/'ensemble_results.csv').exists():
        import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
        frame=pd.read_csv(out/'ensemble_results.csv');fig,ax=plt.subplots(figsize=(9,4))
        for seed in [42,2026]:
            t=frame[frame.seed==seed];ax.plot(t.arm,t.mean_auc,marker='o',label=str(seed))
        ax.legend(title='Saved split seed');ax.set(ylabel='Mean-fold ROC-AUC',title='Actual held-out OOF results');fig.tight_layout();fig.savefig(out/'ensemble_auc.png');plt.close(fig);figures.append('ensemble_auc.png')
    sections=[('Motivation','scientific_hypotheses.md'),('Historical user-reported Public scores','scientific_hypotheses.md'),('Public source audit','source_audit.md'),('Source vs adaptation','source_adaptation_specification.md'),('Feature schema','feature_schema.json'),('Raw lexemes','raw_lexeme_audit.csv'),('Vocabulary','tokenizer_protocol.json'),('Encoding examples','tokenizer_protocol.json'),('Shared architecture','model_config.json'),('Column identity','model_config.json'),('DeepSets aggregation','model_config.json'),('Categories/booleans','source_adaptation_specification.md'),('Parameter count','screening_results.csv'),('Frozen training','frozen_protocol.json'),('Nested CV','split_verification.json'),('Leakage tests','test_results.json'),('GPU feasibility','gpu_probe.json'),('Screening AUC/AP','screening_results.csv'),('Epoch curves','epoch_history.csv'),('Promotion','screening_decision.json'),('Conditional CV','fold_results.csv'),('Standalone','cv_summary.csv'),('R21 reference','source_audit.md'),('R22 recipes','ensemble_results.csv'),('Ranking disagreement','ranking_disagreement.csv'),('Bootstrap','bootstrap_intervals.csv'),('Resources','resource_usage.json'),('Reproducibility','test_results.json'),('Limitations','analysis.md'),('Decision and E23','experiment23_handoff.md')]
    sections[7]=('Encoding examples','encoding_examples.json');sections[12]=('Parameter count','architecture_validation.json');sections[22]=('R21 reference','reference_protocol.json')
    nb=nbformat.v4.new_notebook();nb.cells=[nbformat.v4.new_markdown_cell('# E22 — saved artifacts only; no training/inference'),nbformat.v4.new_code_cell("from pathlib import Path\nimport json,pandas as pd\nfrom IPython.display import display,Markdown,Image\nROOT=Path.cwd() if (Path.cwd()/'results').exists() else Path.cwd().parent\nOUT=ROOT/'results/evaluations/experiment22_shared_digit_cnn'\ndef show(n):\n p=OUT/n\n if not p.exists():print('Pending:',n);return\n if n.endswith('.csv'):display(pd.read_csv(p))\n elif n.endswith('.md'):display(Markdown(p.read_text(encoding='utf8')))\n else:\n  v=json.loads(p.read_text())\n  if n=='frozen_protocol.json':v={k:x for k,x in v.items() if k not in ['inputs','sources']}\n  display(v)")]
    for i,(title,name) in enumerate(sections,1):nb.cells.extend([nbformat.v4.new_markdown_cell(f'## {i}. {title}'),nbformat.v4.new_code_cell(f'show({name!r})')])
    nb.cells.append(nbformat.v4.new_code_cell('\n'.join(f"display(Image(filename=str(OUT/{n!r})))" for n in figures) or "print('No completed learning curves yet')"));nb.metadata.kernelspec=dict(name='python3',display_name='ml-gpu',language='python')
    km=KernelManager(kernel_name='python3');km.kernel_spec.argv=[sys.executable,'-B','-X','utf8','-m','ipykernel_launcher','-f','{connection_file}'];client=None;count=0
    with (out/'notebook_kernel.log').open('w') as log:
        try:
            km.start_kernel(cwd=str(ROOT),stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW);client=km.blocking_client();client.start_channels();client.wait_for_ready(timeout=60)
            for c in nb.cells:
                if c.cell_type!='code':continue
                def capture(m):
                    if m['header']['msg_type'] in ['stream','display_data','execute_result','error']:c.outputs.append(nbformat.v4.output_from_msg(m))
                reply=client.execute_interactive(c.source,timeout=120,output_hook=capture);c.execution_count=reply['content']['execution_count'];count+=1;assert reply['content']['status']=='ok',reply
        finally:
            if km.has_kernel:km.shutdown_kernel(now=True)
            if client:client.stop_channels()
    notebook=ROOT/'notebooks/22_shared_digit_cnn.ipynb';nbformat.write(nb,notebook);(out/'notebook_execution.json').write_text(json.dumps(dict(passed=True,cells=count,training_runs=0)))
    baseline=obj('input_manifest.json');changed=[n for n,h in baseline.items() if not (ROOT/n).exists() or sha256(ROOT/n)!=h];(out/'artifact_integrity.json').write_text(json.dumps(dict(passed=not changed,files_checked=len(baseline),changed=changed)));assert not changed,changed
    paths=artifact_paths(out,notebook);(out/'artifact_manifest.json').write_text(json.dumps({str(p.relative_to(ROOT)):sha256(p) for p in paths},indent=2));print('E22 notebook executed',count,'cells; state',state,flush=True)
