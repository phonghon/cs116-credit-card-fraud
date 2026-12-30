"""M21.5 saved-artifact reporting and directly executed notebook. No inference."""
import json,sys,subprocess,traceback
import numpy as np,pandas as pd
from src.common import ROOT,sha256,save_json


def optional(out,name,default=None):
    p=out/name
    if not p.exists():return default
    return pd.read_csv(p) if name.endswith('.csv') else json.loads(p.read_text(encoding='utf8'))


def generate(out,result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    submissions=optional(out,'submission_validation.json',{});diag=optional(out,'prediction_diagnostics.json');replay=optional(out,'oof_recipe_replay.json');chunks=optional(out,'chunk_ledger.csv');audit=optional(out,'bundle_audit.json');recipe=optional(out,'frozen_recipe.json');parity=optional(out,'inference_parity.json');tests=optional(out,'test_results.json',dict(passed=False,tests_run=0));figures=[]
    if diag:
        fig,ax=plt.subplots(figsize=(9,4))
        for arm in ['GB','B3','R21']:
            q=diag[arm]['quantiles'];ax.plot([float(k) for k in q],list(q.values()),'o-',label=arm)
        ax.set_title('Actual test probabilities; diagnostic only, no recipe adjustment');ax.legend();ax.set_xlabel('Quantile');ax.set_ylabel('Probability');fig.tight_layout();fig.savefig(out/'test_quantiles.png',dpi=150);plt.close(fig);figures.append('test_quantiles.png')
    if chunks is not None:
        fig,axes=plt.subplots(1,2,figsize=(10,4));axes[0].bar(chunks.chunk_index,chunks.rows);axes[0].set_title('Completed test chunk rows');axes[1].plot(chunks.chunk_index,chunks.available_ram_bytes/1024**3,'o-');axes[1].axhline(2,color='red',linestyle='--');axes[1].set_title('Available RAM at chunk boundary (GiB)');fig.tight_layout();fig.savefig(out/'chunk_resources.png',dpi=150);plt.close(fig);figures.append('chunk_resources.png')
    source='''# Local source provenance

E21 primary R21-01 is frozen at 75% complete GB +25% complete B3 in clipped probability-logit space, epsilon1e-6, float64. Recipe hash b71cf019bf9e8078779b7d5a63ed8f777b718a5490c160f849f5610a2481e271; original E21 scientific protocol b977ea1007be567dcc0796951325915c4e5e07cdbac464fe1f1e5f8c816fe50c. E21 operational reporting amendments did not change recipes or scientific results. No recipe reselection.
GB bundle is located through the actual M20.5 model manifest; B3 through M18.5. Models were trained locally on699960 labeled rows. Complete GB=expit(G5 margin + raw A1 correction), selected279 trees. Complete B3=expit(B2 GLM margin + raw correction), selected1110 trees. Both have exact42 A1 tree inputs; GB uses separate expanded m50 GLM encoder. No components are borrowed from another fold/model. Source hashes, config, serialized files, train/test/template hashes and versions checked before use.
Verified original persisted probabilities/components are preferred. New isolated1000-row probes compare independent component loads, saved original full-fit probe and different chunk boundaries. Historical full299984-row parity from source milestones is explicitly labeled historical, not a new M21.5 full-vector model reload. Source-member reuse and reconstruction are recorded per member. If source predictions are unavailable but bundle remains valid, only transform/predict is permitted. No replacement training.
M21.5 actually executes the fixed blend on all299984 rows in bounded25000-row chunks. Each chunk stores IDs, GB GLM margin/raw correction/probability, B3 probability, R21 probability, source/protocol key and SHA256. No train/test preprocessing statistics are fitted. Runtime fitting APIs are blocked. No estimator fit, supervised stacking, public prediction bank, Kaggle upload or GitHub push.
'''
    (out/'source_provenance.md').write_text(source,encoding='utf8')
    limitations='''# Scientific limitations

R21-01 is an exploratory E21 ensemble. Mean-fold AUC .95017372/.95015904; deltas vsGB +.00020492/+.00017658, positive6/6 folds. It did not reach strict+.0005 per-seed gate. Paired bootstrap intervals condition on saved OOF; recipe selection bias is uncorrected and repeated seeds are not independent datasets. B3 .95047 remains the user-reported Public incumbent. No new Public ROC-AUC or .955/Top5% claim is made here. Test distributions are correctness diagnostics only; weights/epsilon/rounds/models remain unchanged.
Historical E18 R18 raw-margin semantics are different. Production R21 uses per-member clipped complete probabilities and E21's original implementation, not raw correction blending or probability averaging.
'''
    (out/'scientific_limitations.md').write_text(limitations,encoding='utf8')
    ready=dict(state=result['state'],submissions=submissions,status='generated_not_submitted' if submissions else 'pending',estimator_fits=0,Kaggle_uploaded=False,new_Public_score=None)
    (out/'submission_readiness.md').write_text('# Manual Kaggle readiness\n\n'+json.dumps(ready,ensure_ascii=False,indent=2)+'\n\nWhen both files are validated, upload `submission_r21_01_gb75_b325.csv` first using your own Kaggle account. `submission_gb_joint_glm_boost.csv` is the standalone diagnostic. Check file SHA256 against submission_validation.json. Runner never uploads.\n',encoding='utf8')
    (out/'next_milestone_handoff.md').write_text('''# Next step — manual Public check only

User may submit the validated R21-01 primary, then GB standalone as a diagnostic, and record the actual Kaggle score with filename/SHA256/timestamp. Compare against the existing user-reported B3 .95047. If R21 leads, retain the exact frozen recipe pending Private uncertainty. If GB/B3 leads, preserve them and examine OOF/Public disagreement without adjusting weights to chase Public score. No automatic new experiment, retraining or stacking campaign. All further work requires its own task/protocol. M21.5 does not claim this future check has happened.
''',encoding='utf8')
    py=r'D:\UIT\.venvs\ml-gpu\Scripts\python.exe';script=ROOT/'scripts/run_r21_frozen_submission.py';commands={f:f"& '{py}' -B -X utf8 '{script}' --{f}" for f in ['run','report','validate-submissions','preflight']}
    (out/'resume_instructions.md').write_text('# M21.5 run/resume\n\nZero new estimator fits. CPU2, one sequential worker, preferred start Available>=3GiB, hard Available>=2GiB, combined RSS<=3GiB. No apps closed. Completed stages and chunks verify hashes before reuse. Partial chunks are never filled with placeholders; corrupt/stale completed chunks fail validation. No repeated automatic retries. Both original bundles and all historical artifacts remain immutable.\n\n'+ '\n\n'.join(label+'\n```powershell\n'+commands[flag]+'\n```' for flag,label in [('run','Run/resume inference and CSV validation:'),('report','Update directly executed notebook/reports from saved artifacts only; no prediction regeneration:'),('validate-submissions','Validate existing CSVs/manifests without inference:'),('preflight','Audit sources and replay OOF formula:')])+f'\n\nNotebook: `{ROOT/"notebooks/21_5_frozen_ensemble_submission.ipynb"}`. Run All reads saved artifacts only. Outputs: `{out}`. New CSVs are in results/submissions; never overwrite original B3/A1/R18/M20.5 CSVs.\n',encoding='utf8')
    def dump(x):return json.dumps(x,ensure_ascii=False,indent=2)
    text='# Milestone21.5 — frozen GB/B3 inference, zero refits\n\n'+'\n\n'.join([
        '## A. Status\n\n'+dump(result['state']),
        '## B. Bundle audit\n\n'+dump(audit),
        '## C. E21 recipe replay\n\n'+dump(replay),
        '## D. GB reconstruction and parity\n\n'+dump(None if parity is None else parity['new_M215_probe'].get('GB')),
        '## E. B3 provenance and parity\n\n'+dump(None if parity is None else parity['new_M215_probe'].get('B3')),
        '## F. R21 formula\n\n'+dump(recipe)+'\n\nComplete probabilities, epsilon1e-6, float64; sigmoid after weighted logits exactly once. Diagnostic CSV uses original GB probability without substituting G5 standalone.',
        '## G. Test diagnostics\n\n'+dump(diag),
        '## H. Actual submission files\n\n'+dump(submissions),
        '## I. Resources\n\n'+dump(result['resources']),
        '## J. Tests\n\n'+dump(tests),
        '## K. Preservation\n\nHistorical files are checked against input_manifest.json after report generation. Bundle bytes, source predictions, E21 OOF/recipe/selection/bootstrap and seed3407 are unchanged. No estimator fits. Completed chunk hashes and stage markers are resume authority.',
        '## L. Manual Kaggle check\n\nPrimary R21-01 first; GB standalone diagnostic. Generated files remain generated_not_submitted. No new Public score.',
        '## M. Next step\n\nSee next_milestone_handoff.md; no new experiment is executed.\n\n'+limitations,
        '## Exact commands\n\n```powershell\n'+commands['run']+'\n```\n\n```powershell\n'+commands['report']+'\n```\n\n'+source])
    (out/'analysis.md').write_text(text,encoding='utf8');execute_notebook(out,result,figures)
    before=json.loads((out/'input_manifest.json').read_text(encoding='utf8'));changed=[n for n,h in before.items() if not (ROOT/n).exists() or sha256(ROOT/n)!=h]
    save_json(out/'artifact_integrity.json',dict(passed=not changed,historical_files_checked=len(before),changed=changed,source_bundles_unchanged=not changed,E21_unchanged=not changed,old_submissions_unchanged=not changed,seed3407_unchanged=not changed));assert not changed,changed
    files=[p for p in out.rglob('*') if p.is_file() and p.name not in ['artifact_manifest.json','runner.lock']]+[ROOT/'notebooks/21_5_frozen_ensemble_submission.ipynb']+[ROOT/n for n in ['scripts/run_r21_frozen_submission.py','src/r21_frozen_inference.py','src/r21_frozen_reporting.py','tests/test_r21_frozen_submission.py']]
    for r in submissions.values():files +=[ROOT/r['path'],ROOT/r['manifest']]
    save_json(out/'artifact_manifest.json',{str(p.relative_to(ROOT)):sha256(p) for p in files});print('M21.5 reports complete; historical unchanged',len(before),'state',result['state']['status'],flush=True)


def execute_notebook(out,result,figures):
    import nbformat
    from jupyter_client import KernelManager
    notebook=ROOT/'notebooks/21_5_frozen_ensemble_submission.ipynb';nb=nbformat.v4.new_notebook();cells=[]
    def add(kind,source,key):
        c=nbformat.v4.new_code_cell(source) if kind=='code' else nbformat.v4.new_markdown_cell(source);c.id=key;cells.append(c)
    add('markdown',f'# Milestone21.5 — {result["state"]["status"]}\n\nFrozen R21-01 and GB diagnostic. Run All reads saved artifacts; zero fitting, inference workers or upload.','title')
    add('code',"from pathlib import Path\nimport sys,json,pandas as pd\nfrom IPython.display import display,Markdown,Image\nROOT=Path.cwd() if (Path.cwd()/'results').exists() else Path.cwd().parent\nOUT=ROOT/'results/evaluations/milestone21_5_frozen_ensemble_submission'\nassert Path(sys.executable).resolve()==Path(r'D:\\UIT\\.venvs\\ml-gpu\\Scripts\\python.exe').resolve()\npd.set_option('display.precision',10)\ndef show(name):\n    p=OUT/name\n    if not p.exists():print('Pending:',name);return\n    if name.endswith('.csv'):display(pd.read_csv(p))\n    elif name.endswith('.md'):display(Markdown(p.read_text(encoding='utf8')))\n    else:display(json.loads(p.read_text(encoding='utf8')))\nprint('Saved artifact reporting only; no inference, model fits or upload')",'setup')
    sections=[('Milestone objective','run_state.json'),('E21 source evidence','oof_recipe_replay.json'),('R21-01 selection rationale','source_provenance.md'),('Current B3 Public incumbent, user-reported .95047','scientific_limitations.md'),('Frozen recipe identity','frozen_recipe.json'),('GB M20.5 bundle audit','bundle_audit.json'),('B3 M18.5 bundle audit','source_bundle_manifest.json'),('Raw data/test schema and IDs','test_alignment.json'),('GB GLM baseline','inference_parity.json'),('GB raw LightGBM correction','inference_parity.json'),('B3 self-generated provenance','source_bundle_manifest.json'),('Exact clipped logit blend','frozen_recipe.json'),('OOF pointwise replay and fold metrics','oof_recipe_replay.json'),('Actual test chunks','chunk_ledger.csv'),('Memory and CPU measurements','resource_usage.json'),('Actual probability diagnostics','prediction_diagnostics.json'),('GB standalone CSV','submission_validation.json'),('R21-01 CSV','submission_manifest.json'),('Submission validation','submission_validation.json'),('Model/inference hashes','submission_manifest.json'),('Executed correctness tests and resume','test_results.json'),('Scientific limitations','scientific_limitations.md'),('Manual Kaggle readiness','submission_readiness.md'),('Recommended next step only','next_milestone_handoff.md')]
    for i,(title,name) in enumerate(sections,1):add('markdown',f'## {i}. {title}',f'h{i}');add('code',f'show({name!r})',f'c{i}')
    add('code','\n'.join(f'display(Image(filename=str(OUT/{n!r})))' for n in figures) or "print('Plots pending completed predictions')",'figures');nb.cells=cells;nb.metadata.kernelspec=dict(name='python3',display_name='Python (ml-gpu)',language='python');nbformat.validate(nb)
    km=KernelManager(kernel_name='python3');km.kernel_spec.argv=[sys.executable,'-B','-X','utf8','-m','ipykernel_launcher','-f','{connection_file}'];client=None;errors=[];count=0
    with (out/'notebook_kernel.log').open('w',encoding='utf8') as log:
        try:
            km.start_kernel(cwd=str(ROOT),stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW);client=km.blocking_client();client.start_channels();client.wait_for_ready(timeout=60)
            for c in nb.cells:
                if c.cell_type!='code':continue
                def capture(m):
                    if m['header']['msg_type'] in ['stream','display_data','execute_result','error']:c.outputs.append(nbformat.v4.output_from_msg(m))
                reply=client.execute_interactive(c.source,timeout=120,output_hook=capture);c.execution_count=reply['content']['execution_count'];count+=1
                if reply['content']['status']!='ok':errors.append(reply['content']);break
        except Exception as exc:errors.append(dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
        finally:
            if km.has_kernel:km.shutdown_kernel(now=True)
            if client is not None:client.stop_channels()
    nbformat.validate(nb);nbformat.write(nb,notebook);save_json(out/'notebook_execution.json',dict(passed=not errors,code_cells_executed=count,errors=errors,model_fits=0,inference_runs=0,python=sys.executable));assert not errors,errors
