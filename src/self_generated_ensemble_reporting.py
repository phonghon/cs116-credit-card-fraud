"""E21 small saved-artifact tables/figures and notebook execution; zero model fitting."""
import json,sys,subprocess,traceback
import numpy as np,pandas as pd
from src.common import ROOT,sha256,save_json


def optional(out,name,default=None):
    p=out/name
    if not p.exists():return default
    return pd.read_csv(p) if name.endswith('.csv') else json.loads(p.read_text(encoding='utf8'))


def table(frame):
    if frame is None or frame.empty:return 'Pending: no completed artifact; no imputed scores.'
    cols=frame.columns.tolist();records=frame.astype(object).where(pd.notna(frame),'NR')
    def value(x):return f'{x:.10f}' if isinstance(x,(float,np.floating)) else str(x).replace('|','/')
    return '|'+ '|'.join(cols)+'|\n|'+'|'.join('---' for _ in cols)+'|\n'+''.join('|'+ '|'.join(value(v) for v in r)+'|\n' for r in records.itertuples(index=False,name=None))


def generate(out,result):
    import nbformat
    from jupyter_client import KernelManager
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    selection=optional(out,'candidate_selection.json',{});registry=optional(out,'model_registry.csv');summary=optional(out,'ensemble_results.csv');paired=optional(out,'paired_deltas.csv');bootstrap=optional(out,'bootstrap_intervals.csv');diversity=optional(out,'diversity_matrix.csv');ranking=optional(out,'ranking_disagreement.csv');availability=optional(out,'full_model_availability.json',{});estimates=optional(out,'compute_estimates.csv');tests=optional(out,'test_results.json',{});figures=[]
    resource_planning=optional(out,'full_data_resource_estimates.csv');recipe_costs=optional(out,'recipe_full_data_costs.csv');nested_decision=optional(out,'nested_recommendation.json')
    new=None if summary is None else summary[summary.arm.str.startswith('R21-')].copy()
    if new is not None and not new.empty:
        fig,axes=plt.subplots(1,2,figsize=(12,4),sharey=True)
        for ax,seed in zip(axes,[42,2026]):
            rows=new[(new.seed==seed)&new.eligible];ax.bar(rows.arm,rows.delta_vs_GB);ax.axhline(0,color='black',linewidth=.8);ax.axhline(.0005,color='red',linestyle='--',label='Strict gate');ax.set_title(f'Seed {seed}: mean-fold delta vs GB');ax.tick_params(axis='x',rotation=60);ax.legend()
        fig.tight_layout();fig.savefig(out/'fixed_recipe_deltas.png',dpi=150);plt.close(fig);figures.append('fixed_recipe_deltas.png')
    if bootstrap is not None:
        fig,ax=plt.subplots(figsize=(9,4));labels=[f'{r.candidate}/{r.seed}' for r in bootstrap.itertuples()];x=np.arange(len(labels));ax.vlines(x,bootstrap.ci_lower,bootstrap.ci_upper);ax.scatter(x,bootstrap.point_estimate);ax.axhline(0,color='black');ax.set_xticks(x,labels,rotation=25);ax.set_title('Paired bootstrap: selected finalists vs GB; selection bias uncorrected');fig.tight_layout();fig.savefig(out/'bootstrap_intervals.png',dpi=150);plt.close(fig);figures.append('bootstrap_intervals.png')
    if diversity is not None:
        pooled=diversity[(diversity.reference=='GB')&(diversity.fold.astype(str)=='pooled')&(diversity.target.astype(str)=='all')];fig,ax=plt.subplots(figsize=(9,4))
        for seed in [42,2026]:
            rows=pooled[pooled.seed==seed];ax.plot(rows.model,rows.spearman,'o-',label=f'seed{seed}')
        ax.set_title('Pooled Spearman against GB; disagreement alone is not benefit');ax.legend();fig.tight_layout();fig.savefig(out/'score_diversity.png',dpi=150);plt.close(fig);figures.append('score_diversity.png')
    caveats='''# Scientific limitations

E21 evaluates exactly eight frozen fixed logit recipes on self-generated honest outer OOF. Their weights are fixed before E21 metrics, but selecting among eight recipes still introduces selection bias. Paired bootstrap conditions on saved predictions, does not correct recipe selection or previous experiment reuse, and two seeds reuse the same dataset. Calibration/test/Public labels never choose weights. No Public score is measured here; B3 .95047 remains user-reported Public incumbent, while GB is strongest known CV standalone. Neither CV nor bootstrap promises .955 or Top5%.
Naive supervised fitting/evaluation on the same OOF is invalid. A second-level split over whole-dataset OOF is not fully nested because base training may include outer meta-validation labels. No meta performance is claimed. E21 performs zero estimator fits, zero test inference and creates no submissions.
Historical namespace: R18 here is E18 A1/B3 with B3 raw final margin, not the independently clipped M18.5 submission formula. R19-A is E19 B3/X1; E16-R19 is separately labeled old probability blend; R20 is E16 50/25/25 A1/CAT/TAB logit. E20-R is B3/G5 standalone 75/25, never boosted G5.
'''
    (out/'scientific_limitations.md').write_text(caveats,encoding='utf8')
    nested='''# Frozen future nested stacking specification (not executed)

Only M1 is proposed: L2 logistic regression, C=.1, LBFGS, intercept=True, class_weight=None, max_iter=1000,tol=1e-6; raw clipped logits of the seven approved fixed base recipes. No feature/weight/regularization search. M2 is not implemented or evaluated.
For each saved outer seed42/2026 and fold1..3, set T=complement and V=outer holdout. Inside T use StratifiedKFold3(shuffle=True,random_state=21731+outer_seed*10+outer_fold). Every T row receives exactly one inner-held H prediction. Base fitting, supervised TE statistics, vocabulary/scalers/PLE bins and any early-stop/round/epoch selection must use T\\H only; a further train/selection split must be inside T\\H. Never use H or V labels for a model producing meta-training features on H. Generate CF5/731 TE on each permitted fitting population separately. No cached whole-dataset TE or full-training OOF is reusable as inner features.
Fit M1 only on complete inner-OOF features for T and y_T. Outer-V predictions may reuse exactly verified existing base models trained on T with no V-label preprocessing/early stopping. Apply M1 once to V. Evaluate V only after all inner construction and meta fitting. Store actual training/preprocessing/selection/TE row sets or bound hashes for every prediction origin, not merely a declaration.
Synthetic contracts implemented in src/self_generated_ensemble.py reject same-row meta evaluation, forbidden outer-V labels in base fitting/selection/preprocessing and incomplete inner coverage. Actual saved outer populations are split-checked in nested_split_audit.json when feasibility stage completes. No estimator is trained in these checks.
Conditional additional budget across six outer folds with three inner folds: 18 inner base refits per single learner. Approximate estimator counts including held-out round selection: A1 36; B3 72; G5 18; GB 72; CAT 54 if both E12 depth arms selected inside training; TAB 72 networks for two learners with inner selection/refit; X1 36. Total roughly360 estimator invocations before possible outer models that cannot be reused. These are estimates, not executed fits; exact implementation must freeze caches/selection and budget first. Reducing the member set requires a separate approved protocol, not validation-based feature selection.
Use two CPU threads and one worker; Available RAM hard2GiB, preferred start3GiB, RSS cap3GiB. TAB additionally inherits existing GPU VRAM guards and pinned FP32/PLE-B recipe; benchmark nested worker first. No seed3407 or test labels. Nonconvergence or provenance mismatch blocks confirmatory claims.
'''
    (out/'nested_stacking_protocol.md').write_text(nested,encoding='utf8')
    stack='''# Supervised stacking feasibility

No learned stack was fitted. Whole-dataset OOF is sufficient for frozen pointwise recipes but insufficient for fully nested meta fitting/evaluation. Existing I/J selection predictions cover only part of outer T and cannot be treated as complete inner OOF. New base models inside each outer T are required. Reuse verified T->V predictions only after source/config/scope checks.
Compute estimates below are extrapolated from measured historical outer runs, excluding preprocessing, selection models, startup and nested-cache overhead. TAB timings are per learner and may include worker overhead; CAT median spans observed refits. They are lower-bound planning aids, not promised runtimes or measured full-fit peaks.
'''+table(estimates)+'\n\nActual recommendation: '+json.dumps(nested_decision,ensure_ascii=False)+'\n\nPrioritize a separately approved fixed-finalist full-data milestone if positive gains and model costs justify it. Fully nested supervised stacking is a separate expensive experiment; no naive meta-CV is reported.\n'
    (out/'stacking_feasibility.md').write_text(stack,encoding='utf8')
    full='''# Full-data inference feasibility — audit only

Existing verified full bundles: A1 from E11, B3 from M18.5, standalone G5 and GB from M20.5 when availability audit below succeeds. No model is loaded for prediction in E21. G5 and GB share a bundle but represent distinct prediction semantics: standalone G5 omits the correction; GB adds it exactly once.
CAT/TAB/X1 outer checkpoints are not full699960 models. They require independently approved full-data calibration/refit and serialization before deployment. No ensemble may silently substitute A1/B3/GB for a missing member, omit a learner, or average outer models instead of the declared full refit.
'''+json.dumps(availability,ensure_ascii=False,indent=2)+'\n\n'+table(estimates)+'\n\n'+table(resource_planning)+'\n\nPer-recipe costs:\n\n'+table(recipe_costs)+'\n\nMissing full-fit RAM ranges are rough 1.5–2x historical development RSS estimates, not measurements or guarantees. TAB upper planning bound can exceed3GiB RSS: a future probe must stop without relaxing guards. Device VRAM is sampled historical total use, not a new full-fit measurement; preserve4.5GiB peak VRAM guard. Existing-bundle inference RSS and worker seconds come from M18.5/M20.5 saved telemetry with their original chunk/pass scopes; serial independent member workers avoid adding their model-memory peaks. Calibration/preprocessing/report overhead is excluded from missing-fit runtime estimates.\n\nDependencies are already pinned in source protocols: LightGBM/sklearn/SciPy for A1/B3/G5/GB; CatBoost for CAT; torch/tabm/rtdl-num-embeddings/CUDA for TAB; XGBoost for X1. No installation performed. Audit exact versions and CPU/GPU compatibility in the future milestone. Full-data peak memory remains unmeasured for missing models; outer-fold RSS/VRAM cannot guarantee full-data fit.\n'
    (out/'full_data_inference_feasibility.md').write_text(full,encoding='utf8')
    specs=[]
    for finalist in selection.get('finalists',[]):
        members=finalist['weights'];missing=[m for m in members if not availability.get(m,{}).get('available',False)]
        specs.append(dict(recipe_id=finalist['recipe_id'],recipe_sha256=finalist['recipe_sha256'],weights=members,missing_full_models=missing,all_existing_full_bundles=not missing,inference_formula='expit(sum(w_i*logit(clip(p_i,1e-6,1-1e-6))))',member_sources={m:availability.get(m) for m in members}))
    (out/'finalist_refit_specification.md').write_text('''# Finalist full-data handoff — no execution authorized here

'''+json.dumps(specs,ensure_ascii=False,indent=2)+'''

For an approved future milestone, verify immutable raw train/test/template hashes and each source protocol. Reuse available full bundles byte-for-byte. Stream test in bounded chunks; preserve canonical IDs. Generate each member's own probability using its original inference entrypoint; do not use booster-only probabilities for GB/B3. Apply exactly the frozen recipe with per-member epsilon1e-6, no normalization/weight/temperature fitting. Retain float64 blending. Do not merge encoders merely because names match; demonstrate parity before sharing any computation.
If CAT is required: exact E12 CatBoost42 native categorical recipe and m20 CF5/731 TE; audit the six selected depths before freezing a full-fit recipe. If depths agree, retain that depth; if not, pre-register E12 depth{2,4} training-only selection before any future calibration metrics. Five-fold731 training-only calibration for rounds, cap6000/patience200, valid-fold median without row scaling; full699960 CF TE then fixed-round native refit. Preserve every other E12 parameter. This is a future proposed protocol, not a fit performed here.
If TAB is required: preserve D2 TabM-mini k8/3x256/PLE-B, FP32, A1 TE42, and both learner seeds42/2909. Freeze five-fold731 training-only epoch calibration per learner, valid-fold median; full-data CF encoding and training-only PLE bins/scalers/categories. Average the two sigmoid-probability vectors arithmetically before applying the outer recipe logit. No replacement with one learner. Preserve existing batch/VRAM/CPU/RAM guards; full-fit VRAM is unmeasured.
If X1 is required: exact E19 fixed dense float32 raw54+TE18 design (keys remain float64), CPU histogram, depth4/LR.05/lambda5/bin128, all other frozen parameters. Five-fold731 training-only cap1500/patience100 round calibration, median, then full-data fixed-round refit. Do not use implicit sparse-zero missing semantics.
Missing-model calibration above must be frozen and reviewed in the separate milestone; do not choose rounds/epochs/depth from Public score or one E21 outer fold. All preprocessing fitted only on permitted labeled training; test transform only. Persist complete encoder/design/model/schema/version/input bundles. Require in-memory1000-row and separate-process full299984-row parity, finite [0,1], unique ordered IDs against test/template, checksummed manifests and measured resource guards before generating any CSV. No auto Kaggle upload. Do not regenerate existing M18.5/M20.5 files in place.
''',encoding='utf8')
    with (out/'finalist_refit_specification.md').open('a',encoding='utf8') as stream:
        stream.write('\n\n## Concrete existing-bundle path for selected GB/B3 finalists\n\nGB entrypoint: `src.g5_boost_full_inference.G5BoostBundle` on `results/evaluations/milestone20_5_g5_boost_full_refit/model_bundle`; B3 entrypoint: `src.b3_full_inference.B3Bundle` on `results/evaluations/milestone18_5_b3_full_refit/model_bundle`. Each returns its complete `prediction` vector (GLM plus raw correction). Keep native selected279 GB trees and1110 B3 trees and original encoders/configs. Use independent serial workers, chunks20000, save IDs/probabilities, then perform the exact selected clipped-logit weights. This is a plan only: neither entrypoint was invoked for test inference in E21.\n\nMeasured historical member inference workers used about0.48GiB combined RSS each and12–14seconds with their original pass/chunk scopes. A future serial two-member generation plus independent full parity passes is roughly1–3minutes including overhead, an estimate rather than a new E21 measurement. No additional model refit is required for R21-01/R21-02.\n\n'+table(recipe_costs)+'\n')
    decision=dict(state=result['state'],selection=selection,bootstrap_is_conditional=True,Public_incumbent='B3 user-reported .95047',test_predictions_generated=False,supervised_stack_evaluated=False,nested_recommendation=nested_decision)
    (out/'decision_note.md').write_text('# E21 decision\n\n'+json.dumps(decision,ensure_ascii=False,indent=2)+'\n\n'+caveats,encoding='utf8')
    (out/'next_milestone_handoff.md').write_text('# Recommendation only; no automatic E22\n\n'+('Evaluate deployment cost and paired uncertainty for '+str(selection.get('primary',{}).get('recipe_id'))+'. ' if selection.get('primary') else 'Resolve missing OOF provenance before candidate promotion. ')+('Prefer retaining GB if selected fixed recipe has no positive gain on both seeds. ' if result['state']['status']=='fixed_ensemble_no_material_gain' else 'A positive saved-OOF result is exploratory until independently assessed. ')+ 'Use finalist_refit_specification.md for a separately approved full-data milestone. Nested supervised stacking requires the separate compute budget in nested_stacking_protocol.md. No Public guarantee, no borrowed predictions, no seed3407.\n',encoding='utf8')
    script=ROOT/'scripts/run_self_generated_ensemble.py';py=r'D:\UIT\.venvs\ml-gpu\Scripts\python.exe';commands={f:f"& '{py}' -B -X utf8 '{script}' --{f}" for f in ['run','report','validate','preflight']}
    (out/'resume_instructions.md').write_text('# E21 run/resume\n\nCPU2, sequential, start Available>=3GiB, hard Available>=2GiB, RSS<=3GiB, active worker budget3h; no apps closed. Completed stage hashes verified and reused before RAM guard. Interrupted bootstrap resumes every50 replicates from saved RNG state; no automatic retry loop.\n\n'+ '\n\n'.join(label+'\n```powershell\n'+commands[flag]+'\n```' for flag,label in [('run','Run/resume all eligible saved-OOF analyses:'),('report','Saved-artifact reports and directly executed notebook only; no expensive reanalysis:'),('validate','Validate saved outputs and historical hashes:'),('preflight','Validate source registry/alignment only:')])+f'\n\nNotebook: `{ROOT/"notebooks/21_self_generated_ensemble.ipynb"}`. Run All loads saved artifacts only. Results: `{out}`. No base/meta fitting, full-data refitting, test inference or submission generation in E21.\n',encoding='utf8')
    display_cols=['arm','seed','eligible','mean_auc','mean_ap','pooled_auc','delta_vs_GB','delta_vs_B3','positive_folds_vs_GB','worst_fold_delta_vs_GB']
    results_table=summary[[c for c in display_cols if c in summary]] if summary is not None else None
    text=f'# Experiment21 — {result["state"]["status"]}\n\nProtocol SHA256 `{result["protocol_sha256"]}`. No estimator fits or test inference.\n\n'
    text+='\n\n'.join(['## A. State\n\n'+json.dumps(result['state'],ensure_ascii=False),'## B. Admitted/rejected OOF\n\n'+table(None if registry is None else registry[[c for c in ['model_id','seed','eligible','status','recipe_sha256'] if c in registry]]),'## C–F. Fixed recipes, seed-specific metrics and fold consistency\n\n'+table(results_table)+'\n\n'+table(paired),'## G. Diversity\n\n'+table(None if diversity is None else diversity[(diversity.reference=='GB')&(diversity.fold.astype(str)=='pooled')&(diversity.target.astype(str)=='all')])+'\n\n'+table(ranking),'## H. Paired uncertainty\n\n'+table(bootstrap),'## I. Historical parity\n\n'+json.dumps(optional(out,'historical_recipe_parity.json'),ensure_ascii=False,indent=2),'## J. Nested stacking\n\n'+stack,'## K. Full-data feasibility\n\n'+full,'## L. Tests/integrity\n\n'+json.dumps(tests,ensure_ascii=False,indent=2)+'\nHistorical files are checked against the pre-E21 input_manifest; no old files may change.','## M. Resources\n\n'+json.dumps(result['resources'],ensure_ascii=False,indent=2),'## N–P. Outputs, commands and handoff\n\nSee resume_instructions.md, decision_note.md and finalist_refit_specification.md.\n\n'+caveats])
    (out/'analysis.md').write_text(text,encoding='utf8')
    execute_notebook(out,result,figures)
    before=json.loads((out/'input_manifest.json').read_text(encoding='utf8'));changed=[n for n,h in before.items() if not (ROOT/n).exists() or sha256(ROOT/n)!=h]
    save_json(out/'artifact_integrity.json',dict(passed=not changed,historical_files_checked=len(before),changed=changed,seed3407_unchanged=not changed,old_submissions_unchanged=not changed));assert not changed,changed
    files=[p for p in out.rglob('*') if p.is_file() and p.name not in ['artifact_manifest.json','runner.lock']]+[ROOT/'notebooks/21_self_generated_ensemble.ipynb']+[ROOT/n for n in ['scripts/run_self_generated_ensemble.py','src/self_generated_ensemble.py','src/self_generated_ensemble_sources.py','src/self_generated_ensemble_reporting.py','tests/test_self_generated_ensemble.py']]
    save_json(out/'artifact_manifest.json',{str(p.relative_to(ROOT)):sha256(p) for p in files});print('E21 reports complete; historical unchanged',len(before),'state',result['state']['status'],flush=True)


def execute_notebook(out,result,figures):
    import nbformat
    from jupyter_client import KernelManager
    notebook=ROOT/'notebooks/21_self_generated_ensemble.ipynb';nb=nbformat.v4.new_notebook();cells=[]
    def add(kind,source,key):
        c=nbformat.v4.new_code_cell(source) if kind=='code' else nbformat.v4.new_markdown_cell(source);c.id=key;cells.append(c)
    add('markdown',f'# Experiment21 — {result["state"]["status"]}\n\nFixed self-generated ensembles. Run All reads saved artifacts only; zero training, test inference or expensive reanalysis.','title')
    add('code',"from pathlib import Path\nimport sys,json,pandas as pd\nfrom IPython.display import display,Markdown,Image\nROOT=Path.cwd() if (Path.cwd()/'results').exists() else Path.cwd().parent\nOUT=ROOT/'results/evaluations/experiment21_self_generated_ensemble'\nassert Path(sys.executable).resolve()==Path(r'D:\\UIT\\.venvs\\ml-gpu\\Scripts\\python.exe').resolve()\npd.set_option('display.precision',10)\npd.set_option('display.max_rows',300)\ndef show(name):\n    p=OUT/name\n    if not p.exists():print('Pending:',name);return\n    if name.endswith('.csv'):\n        frame=pd.read_csv(p)\n        if name=='model_registry.csv':frame=frame.drop(columns=['proofs','split_hashes'],errors='ignore')\n        display(frame)\n    elif name.endswith('.md'):display(Markdown(p.read_text(encoding='utf8')))\n    else:\n        value=json.loads(p.read_text(encoding='utf8'))\n        if name=='oof_alignment_report.json':value={'all_passed':value['all_passed'],'seeds':[{'seed':s['seed'],'rows':s['rows'],'passed':s['passed'],'models':[{'model':m['model_id'],'eligible':m['eligible']} for m in s['models']]} for s in value['seeds']]}\n        display(value)\nprint('Saved artifact reporting only; no fitting or test inference')",'setup')
    sections=[('Objective','run_state.json'),('Historical leaderboard: user-reported B3 .95047 remains incumbent','scientific_limitations.md'),('E12/E13/E16/E18/E19/E20 evidence','model_registry.csv'),('Current GB/B3 references','ensemble_results.csv'),('Candidate registry','model_registry.csv'),('OOF provenance','oof_alignment_report.json'),('Canonical ID/fold alignment','oof_alignment_report.json'),('Leakage safeguards','nested_stacking_protocol.md'),('Exactly eight frozen recipes','frozen_ensemble_recipes.json'),('Pointwise clipped logit blending','frozen_ensemble_recipes.json'),('Seed42 results','ensemble_results.csv'),('Seed2026 results','ensemble_results.csv'),('Fold-wise deltas versus GB/B3','paired_deltas.csv'),('AP and pooled OOF, secondary metrics','ensemble_results.csv'),('Score diversity and scales','diversity_matrix.csv'),('Sampled ranking corrections/damage','ranking_disagreement.csv'),('Historical recipe parity and semantic differences','historical_recipe_parity.json'),('Candidate selection before bootstrap','candidate_selection.json'),('Paired bootstrap, conditional uncertainty','bootstrap_intervals.csv'),('Supervised stacking caveats','scientific_limitations.md'),('Nested feasibility and split tests','stacking_feasibility.md'),('Full-data inference feasibility','finalist_refit_specification.md'),('Measured resource usage','resource_usage.json'),('Tests and preservation','test_results.json'),('Scientific limitations','scientific_limitations.md'),('Final decision','decision_note.md'),('Next milestone recommendation only','next_milestone_handoff.md')]
    for i,(title,name) in enumerate(sections,1):
        add('markdown',f'## {i}. {title}',f'h{i}')
        if i in [11,12]:add('code',f"p=OUT/'ensemble_results.csv'\nif p.exists():display(pd.read_csv(p).query('seed == {42 if i==11 else 2026}'))\nelse:print('Pending: ensemble results')",f'c{i}')
        else:add('code',f'show({name!r})',f'c{i}')
    add('code','\n'.join(f'display(Image(filename=str(OUT/{n!r})))' for n in figures) or "print('Plots pending completed analysis')",'figures');nb.cells=cells;nb.metadata.kernelspec=dict(name='python3',display_name='Python (ml-gpu)',language='python');nbformat.validate(nb)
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
    nbformat.validate(nb);nbformat.write(nb,notebook);save_json(out/'notebook_execution.json',dict(passed=not errors,code_cells_executed=count,errors=errors,model_fits=0,test_inference_runs=0,expensive_analyses=0,python=sys.executable));assert not errors,errors
