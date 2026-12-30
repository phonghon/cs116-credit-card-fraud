"""M20.5 reports and executed notebook, exclusively from saved artifacts."""
import json, sys, subprocess, traceback
import numpy as np
import pandas as pd
from src.common import ROOT, sha256, save_json


def optional(out, name, default=None):
    p=out/name
    if not p.exists():return default
    return pd.read_csv(p) if name.endswith('.csv') else json.loads(p.read_text(encoding='utf8'))


def generate(out,result):
    import nbformat
    from jupyter_client import KernelManager
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cal=optional(out,'calibration_fold_results.csv');rounds=optional(out,'round_selection.json');sub=optional(out,'submission_validation.json',{});pred=optional(out,'prediction_diagnostics.json');figures=[]
    if cal is not None and not cal.empty:
        fig,axes=plt.subplots(1,2,figsize=(11,4));axes[0].bar(cal.fold,cal.best_iteration);axes[0].set_title('Training-only calibration best rounds')
        if rounds:axes[0].axhline(rounds['selected_rounds'],color='orange',label='Median, no scaling');axes[0].legend()
        axes[1].plot(cal.fold,cal.roc_auc,'o-',label='ROC-AUC');axes[1].set_title('Calibration, not independent evaluation');axes[1].legend();fig.tight_layout();fig.savefig(out/'calibration.png',dpi=140);plt.close(fig);figures.append('calibration.png')
    if pred:
        fig,ax=plt.subplots(figsize=(9,4))
        for arm in ['g5','g5_boost']:
            q=pred[arm]['quantiles'];ax.plot([float(k) for k in q],list(q.values()),'o-',label=arm)
        ax.set_title('Actual test quantiles; never used for tuning');ax.legend();fig.tight_layout();fig.savefig(out/'prediction_quantiles.png',dpi=140);plt.close(fig);figures.append('prediction_quantiles.png')
    resources=result.get('resources',{})
    if resources.get('stages'):
        rows=resources['stages'];fig,ax=plt.subplots(figsize=(12,4));ax.bar([r['stage_id'] for r in rows],[(r.get('peak_combined_rss_bytes') or 0)/1024**3 for r in rows]);ax.axhline(3,color='red',label='RSS guard');ax.set_ylabel('GiB sampled peak combined RSS');ax.tick_params(axis='x',rotation=70);ax.legend();fig.tight_layout();fig.savefig(out/'resources.png',dpi=130);plt.close(fig);figures.append('resources.png')
    source='''# Provenance

Local chain: raw labeled train -> permitted-training CF5/731 expanded TE(m50) -> E20 G5 joint OHE/scalers/float64 CSR -> local G5 GLM -> local A1 42-feature correction(m20) -> separately reloaded pipeline -> official test -> own CSV.
G5 source and CSR amendment are reused exactly from E20; no G1-G4 fitting, feature selection, dtype or hyperparameter changes. The E20 original protocol and two authorized operational amendments are bound through its final artifact manifest. Full-fit calibration was not frozen by E20: user fallback StratifiedKFold5/731 with median of all five converged counts, no scaling.
Method motivation remains E16 audited public sources goodpjw2008 Part12/B74 gboost.py and attributed megayak v7. Public code/predictions are never executed/loaded here. No external prediction bank.
Optional E20-R reuses only the verified self-trained M18.5 B3 CSV, at fixed 75/25 clipped logit blend with new standalone G5, never G5-Boost. M18.5 files remain unchanged.
'''
    (out/'source_provenance.md').write_text(source,encoding='utf8')
    script=ROOT/'scripts/run_g5_boost_full_refit.py';py=r'D:\UIT\.venvs\ml-gpu\Scripts\python.exe'
    commands={flag:f"& '{py}' -B -X utf8 '{script}' --{flag}" for flag in ['run','report','preflight','validate-submissions']}
    (out/'resume_instructions.md').write_text(f'''# M20.5 run/resume

Run one command when memory is sufficient:
```powershell
{commands['run']}
```
Verifies frozen source/input/checkpoint SHA256 before skipping completed fits. Six G5 and six correction logical fits maximum, at most two estimator attempts per stage on explicit resume; no automatic retry. Encoding-only interruption consumes the 3h active worker budget. Start Available RAM >=3GiB, hard minimum2GiB, combined RSS cap3GiB, CPU2, sequential. Recommended 5.5-6GiB is headroom guidance, not permission to relax guards. No apps closed. Convergence/parity failure stops before CSV creation.

Saved-artifact reports/notebook only, zero model fits or inference:
```powershell
{commands['report']}
```
Validate existing generated submissions only:
```powershell
{commands['validate-submissions']}
```
Preflight only (tiny synthetic correctness tests on first freeze):
```powershell
{commands['preflight']}
```
Notebook: `{ROOT/'notebooks/20_5_g5_boost_full_refit.ipynb'}`. Run All reads saved artifacts only. Result tables: `{out/'calibration_fold_results.csv'}` and full fit manifests in this folder. If pending, no AUC/AP or submission is fabricated.

Manual Kaggle: sign in to your own account on S6E11, choose Submit Predictions and the validated local CSV from results/submissions. Primary submission_g5_joint_glm_boost.csv; optional submission_e20r_b3_g5_logit.csv. Check local SHA256 against submission_validation.json first. Runner never uploads. Record Public score only after Kaggle actually returns it.
''',encoding='utf8')
    readiness=dict(state=result['state'],submissions=sub,uploaded=False,new_public_score=None)
    (out/'submission_readiness.md').write_text('# Submission readiness\n\n'+json.dumps(readiness,ensure_ascii=False,indent=2)+'\n\nPending artifacts do not imply training/inference success. B3 Public .95047 remains user-reported incumbent until a user-controlled submission establishes otherwise.\n',encoding='utf8')
    handoff='''# Experiment21 handoff — recommendation only

Consider self-generated stacking/ensembles using honest saved repeated outer OOF from E18/E19/E20 and frozen matched splits. M20.5 calibration scores are training-only round-selection diagnostics, not new independent OOF evidence. Full-data probabilities here are inference candidates, never stacking training labels. Freeze member provenance, nested fitting and selection before any E21 fits; account for repeated-development selection bias. No borrowed public OOF, no seed3407, no Public weight optimization. E21 is not implemented or executed in this milestone.
'''
    (out/'experiment21_handoff.md').write_text(handoff,encoding='utf8')
    evidence=pd.read_csv(ROOT/'results/evaluations/experiment20_plain_joint_glm/cv_summary.csv');evidence.to_csv(out/'e20_evidence.csv',index=False)
    def saved(name):
        value=optional(out,name)
        if isinstance(value,pd.DataFrame):return value.to_string(index=False)
        return json.dumps(value,ensure_ascii=False,indent=2)
    blocks=[('A. Milestone state',json.dumps(result['state'],ensure_ascii=False)),('B. G5 config audit',saved('g5_config.json')+'\nProtocol SHA256: '+str(result['protocol_sha256'])),('C. Calibration',saved('calibration_fold_results.csv')+'\n'+saved('calibration_diagnostics.json')),('D. Full G5 training',saved('g5_full_fit_manifest.json')+'\n'+saved('glm_convergence.json')),('E. Full LightGBM',saved('full_booster_manifest.json')),('F. Inference correctness',saved('inference_parity.json')),('G. Test predictions',saved('prediction_diagnostics.json')),('H. Primary submission',json.dumps(sub.get('G5-Boost'),ensure_ascii=False)),('I. Secondary E20-R',json.dumps(sub.get('E20-R'),ensure_ascii=False)+'\n'+saved('b3_provenance.json')),('J. Resources',json.dumps(resources,ensure_ascii=False,indent=2)),('K. Reproducibility',saved('test_results.json')+f"\nCompleted estimator fits: {result['completed_estimator_fits']}; actual estimator attempts: {result['physical_estimator_attempts']}. Sealed stage complete markers and component SHA256; completed stages skip before RAM guard.\nHistorical integrity is checked against input_manifest.json at each report; no E20/M18.5/A1/seed3407 changes allowed."),('L. Kaggle limitations','No new Public score. B3 .95047 is user-reported. CV/calibration cannot promise .955/Top5%; repeated development and Public/Private variation remain. Generated CSV status is generated_not_submitted. No upload.'),('M. Next step',handoff)]
    (out/'analysis.md').write_text('# Milestone20.5 — G5 Joint GLM + initialized correction\n\n'+'\n\n'.join('## '+title+'\n\n'+body for title,body in blocks)+'\n\n'+source+'\n\nRun/resume:\n```powershell\n'+commands['run']+'\n```\nReport only:\n```powershell\n'+commands['report']+'\n```\n',encoding='utf8')
    notebook=ROOT/'notebooks/20_5_g5_boost_full_refit.ipynb';nb=nbformat.read(notebook,as_version=4) if notebook.exists() else nbformat.v4.new_notebook();cells=[]
    def add(kind,source,key):
        c=nbformat.v4.new_code_cell(source) if kind=='code' else nbformat.v4.new_markdown_cell(source);c.id=key;cells.append(c)
    add('markdown',f"# Milestone20.5 — {result['state']['status']}\n\nSaved artifacts only. Run All performs zero model fits/inference/upload.",'title')
    add('code',"from pathlib import Path\nimport sys,json,pandas as pd\nfrom IPython.display import display,Markdown,Image\nROOT=Path.cwd() if (Path.cwd()/'results').exists() else Path.cwd().parent\nOUT=ROOT/'results/evaluations/milestone20_5_g5_boost_full_refit'\nassert Path(sys.executable).resolve()==Path(r'D:\\UIT\\.venvs\\ml-gpu\\Scripts\\python.exe').resolve()\ndef show(name):\n    p=OUT/name\n    if not p.exists():print('Pending:',name);return\n    if name.endswith('.csv'):display(pd.read_csv(p))\n    elif name.endswith('.md'):display(Markdown(p.read_text(encoding='utf8')))\n    else:\n        v=json.loads(p.read_text(encoding='utf8'))\n        if name=='frozen_protocol.json':v={k:x for k,x in v.items() if k not in ['inputs','sources','registry']}\n        if name=='model_bundle_manifest.json':v={k:x for k,x in v.items() if k not in ['inputs','files']}\n        display(v)\nprint('Saved artifacts only: no estimator fits, inference or upload')",'setup')
    sections=[('Objective and selected candidate','run_state.json'),('E20 repeated CV evidence','e20_evidence.csv'),('Current B3 Public incumbent: user-reported .95047','submission_readiness.md'),('G5 frozen configuration','g5_config.json'),('Expanded G5 registry','feature_registry.csv'),('A1 tree representation, separate m20','feature_schema.json'),('GLM + raw correction architecture','booster_config.json'),('E20 rounds: 42=[500,28,389]; 2026=[41,106,90]','source_provenance.md'),('Five-fold calibration design','calibration_split_manifest.json'),('Calibration results, not independent evaluation','calibration_fold_results.csv'),('Median selected rounds, no scaling','calibration_diagnostics.json'),('Full-data GLM fit','g5_full_fit_manifest.json'),('Full-data correction','full_booster_manifest.json'),('Model bundle and provenance','model_bundle_manifest.json'),('Fresh process and full-vector parity','inference_parity.json'),('Actual test predictions','prediction_diagnostics.json'),('Primary G5-Boost CSV','submission_validation.json'),('Optional E20-R: B3 + standalone G5','b3_provenance.json'),('Resource measurements','training_resource_usage.json'),('Correctness tests','test_results.json'),('Limitations and Public risk','analysis.md'),('Submission readiness','submission_readiness.md'),('E21 recommendation only','experiment21_handoff.md')]
    for i,(title,name) in enumerate(sections,1):add('markdown',f'## {i}. {title}',f'h{i}');add('code',f'show({name!r})',f'c{i}')
    add('code','\n'.join(f'display(Image(filename=str(OUT/{n!r})))' for n in figures) or "print('Plots pending actual measurements')",'figures');nb.cells=cells;nb.metadata.kernelspec=dict(name='python3',display_name='Python (ml-gpu)',language='python');nbformat.validate(nb)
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
    before=json.loads((out/'input_manifest.json').read_text(encoding='utf8'));changed=[n for n,h in before.items() if not (ROOT/n).exists() or sha256(ROOT/n)!=h]
    save_json(out/'artifact_integrity.json',dict(passed=not changed,historical_files_checked=len(before),changed=changed,E20_unchanged=not changed,M185_unchanged=not changed,A1_unchanged=not changed,seed3407_unchanged=not changed));assert not changed,changed
    files=[p for p in out.rglob('*') if p.is_file() and p.name not in ['artifact_manifest.json','runner.lock']]+[notebook]+[ROOT/n for n in ['scripts/run_g5_boost_full_refit.py','src/g5_boost_full_inference.py','src/g5_boost_full_reporting.py','tests/test_g5_boost_full_refit.py']]
    for r in sub.values():files +=[ROOT/r['path'],ROOT/r['manifest']]
    save_json(out/'artifact_manifest.json',{str(p.relative_to(ROOT)):sha256(p) for p in files});print('M20.5 notebook executed',count,'code cells; historical unchanged',len(before),'state',result['state']['status'],flush=True)
