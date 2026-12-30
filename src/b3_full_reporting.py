"""M18.5 saved-artifact reporting. Notebook execution never launches training or inference."""
import json,sys,subprocess,traceback
import numpy as np,pandas as pd
from src.common import ROOT,sha256,save_json


def read_optional(out,name,default=None):
    p=out/name
    if not p.exists():return default
    return pd.read_csv(p) if name.endswith('.csv') else json.loads(p.read_text(encoding='utf8'))


def md(frame):
    if frame is None or frame.empty:return 'Pending: chưa có completed artifact; không điền metrics dự kiến.\n'
    a=frame.astype(object).where(pd.notna(frame),'NR')
    def value(x):return f'{x:.8f}' if isinstance(x,(float,np.floating)) else str(x).replace('|','/')
    return '|'+ '|'.join(a.columns)+'|\n|'+'|'.join('---' for _ in a.columns)+'|\n'+''.join('|'+ '|'.join(value(x) for x in r)+'|\n' for r in a.itertuples(index=False,name=None))


def generate(out,result):
    import nbformat
    from jupyter_client import KernelManager
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    state=result['state'];cal=read_optional(out,'calibration_results.csv');rounds=read_optional(out,'round_selection.json');full=read_optional(out,'full_fit_manifest.json');glm=read_optional(out,'glm_convergence.json');parity=read_optional(out,'inference_parity.json');pred=read_optional(out,'prediction_diagnostics.json');sub=read_optional(out,'submission_validation.json',{});tests=read_optional(out,'test_results.json',dict(passed=False,tests_run=0));a1=read_optional(out,'a1_provenance.json',{});figures=[]
    if cal is not None and not cal.empty:
        fig,axes=plt.subplots(1,2,figsize=(10,4));axes[0].bar(cal.fold,cal.best_iteration);axes[0].set_title('Training-only calibration rounds');axes[0].set_xlabel('Calibration fold')
        if rounds:axes[0].axhline(rounds['selected_rounds'],color='tab:orange',label='Median selected rounds');axes[0].legend()
        axes[1].plot(cal.fold,cal.roc_auc,'o-');axes[1].set_title('Calibration AUC; not independent CV evidence');axes[1].set_xlabel('Calibration fold');fig.tight_layout();fig.savefig(out/'calibration.png',dpi=140);plt.close(fig);figures.append('calibration.png')
    if pred:
        q=pred['probability']['quantiles'];fig,ax=plt.subplots(figsize=(8,4));ax.plot([float(k) for k in q],list(q.values()),'o-');ax.set_xlabel('Test probability quantile');ax.set_ylabel('B3 probability');ax.set_title('Correctness diagnostic; no distribution matching/tuning');fig.tight_layout();fig.savefig(out/'test_quantiles.png',dpi=140);plt.close(fig);figures.append('test_quantiles.png')
    source='''# Source attribution và own execution

Method motivation: [goodpjw2008 Part12](https://www.kaggle.com/code/goodpjw2008/s6e11-part-12-wide-stack-2nd-lm-lb-0-95298), B74 gboost.py; upstream megayak v7 as attributed by B74; Alex Chilton as complementary source audited in E16.
Own implementation reuses E18 Design/fit_glm, exact legacy A1 encoder and exact A1 booster parameters. No public code executed, no public OOF/test vectors loaded. Local chain: competition raw train → CF5 TE → local GLM → initialized local booster → reloaded bundle → official test → own CSV.
A1 secondary source is the project's E11 locally trained model/encoder; full test vector regenerated and checked against its original local CSV. A1 model/submission remain immutable.
Calibration is a new training-only round-selection step; E18 repeated CV remains selection evidence. M18.5 R18 clips both probabilities1e-6 as explicitly requested; E18 raw-B3 margin difference quantified in r18_clipping_audit.json, no weight search.
'''
    (out/'source_provenance.md').write_text(source,encoding='utf8')
    py=r'D:\UIT\.venvs\ml-gpu\Scripts\python.exe';script=str(ROOT/'scripts/run_b3_full_refit_submission.py');run=f"& '{py}' -B -X utf8 '{script}' --run";report=f"& '{py}' -B -X utf8 '{script}' --report";validate=f"& '{py}' -B -X utf8 '{script}' --validate-submissions"
    (out/'resume_instructions.md').write_text(f'''# M18.5 run/resume

Một runner tại một thời điểm, đúng ml-gpu environment. CPU2,sequential,start available≥3GiB,hard available≥2GiB,combinedRSS≤3GiB; worker budget3h. Không tự đóng apps/đổi model configuration.

```powershell
{run}
```
Resume verify config/input/checkpoint hashes rồi skip completed stages: calibration GLM/booster, full GLM/booster, bundle, B3/A1 inference, CSVs.12 nominal estimator fits; interrupted estimators tối đa2attempts/logical stage, retry chỉ qua explicit run lại, không HPO. Encoding-only interruption vẫn tiêu time budget.
Nonconverged GLM hoặc cap-limited calibration không được đi tới refit/submission. Sau resource block, completed stages được giữ nguyên. Pending không có nghĩa model đã fit.

Report-only, không training/inference:
```powershell
{report}
```
Validate existing submissions, không refit:
```powershell
{validate}
```
Notebook duy nhất: `{ROOT/'notebooks/18_5_full_refit_submission.ipynb'}`.
Outputs: `{out}`. CSVs được tạo khi thành công tại `{ROOT/'results/submissions'}`; không ghi đè original A1 CSV.
Kaggle: đăng nhập đúng tài khoản, tự chọn file CSV mong muốn trên trang competition Submit Predictions. Runner không upload. Public score chỉ ghi nhận sau khi bạn cung cấp kết quả Kaggle.
''',encoding='utf8')
    readiness=f"State: `{state['status']}`.\n\n"+('\n'.join(f"- {arm}: `{r['path']}`, SHA256 `{r['sha256']}`, `{r['status']}`." for arm,r in sub.items()) if sub else 'Chưa có validated submission CSV; không upload partial artifacts.')
    (out/'submission_readiness.md').write_text(readiness+'\n\nGenerated files chưa được nộp Kaggle. Không có Public AUC mới.\n',encoding='utf8')
    handoff='''# E19 handoff — recommendation only

Đề xuất E19: XGBoost + exact Digit-Key TE, matched saved nested splits, fixed small protocol và correctness/resource preflight; không copy public predictions, không tự mở HPO lớn hoặc seed3407. So standalone và predefined ensemble theo frozen protocol mới.
M18.5 ưu tiên manual Public check B3/R18 từ models tự train trước khi quyết định research budget tiếp theo. Không dùng calibration AUC để forecast Public0.955. E19 chưa implement/train.
''';(out/'experiment19_handoff.md').write_text(handoff,encoding='utf8')
    text=f'''# Milestone18.5 — B3 full-data refit and self-generated submission

## A. Model selection

State: `{state['status']}`. E18 B3 mean AUC .94937202/.94926475, Δ+.00050950/+.00061486,6/6positive. R18 cũng qua gate; frozen tie1e-4 ưu tiên standalone B3. A1 incumbent không đổi. Protocol SHA `{result['protocol_sha256']}`.

## B. Training-only calibration

E18 chưa có complete calibration protocol: fallback5fold Stratified/seed731, split namespace độc lập TE CF731 trong từng A. B labels chỉ evaluation/ES200; cap6000. Median của5integer best iterations, không scale/best-fold selection. Không independent performance estimate và không dùng test/Public feedback.

{md(cal)}
Selected rounds: {json.dumps(rounds,ensure_ascii=False)}.

## C. Final training

Full fit: {json.dumps(full,ensure_ascii=False)}.
GLM convergence: {json.dumps(glm,ensure_ascii=False)}.
Same A142/CF5/m20/seed731; GLM C.3/LBFGS/max1000/tol1e-6/raw scaling/in-sample training logits; fixed A1 LightGBM depth2/leaves4/LR.05/bin127/CPU2. Full booster fixed rounds, không eval_set/test early stopping.
Completed estimator fits: {result['completed_estimator_fits']}; physical attempts: {result['physical_estimator_attempts']}.
Resources: {json.dumps(result['resources'],ensure_ascii=False)}.

## D. Correctness and complete bundle

{json.dumps(parity,ensure_ascii=False)}
Final p=expit(GLM margin + raw correction), cộng GLM đúng một lần. Bundle gồm schema/encoder/scalers/OHE/GLM/native booster/rounds/inputs/versions/source/config/inference entrypoint. In-memory vs serialized parity scope1000testrows; two freshly loaded bundle passes toàn299984rows khi inference hoàn tất. Không lưu booster đơn lẻ như complete predictor.

## E. Test prediction diagnostics

{json.dumps(pred,ensure_ascii=False)}
IDs/order/schema checked against original test và sample template. Diagnostics không dùng để điều chỉnh distribution/weights/rounds.

## F. B3 CSV

{json.dumps(sub.get('B3'),ensure_ascii=False)}

## G. R18 optional CSV

{json.dumps(sub.get('R18'),ensure_ascii=False)}
A1 provenance: {json.dumps(a1,ensure_ascii=False)}.
Fixed logit50/50, both probabilities clipped1e-6 theo M18.5; không probability average và không borrowed banks. Nếu thiếu A1 provenance, B3 vẫn được hoàn tất, R18 giữ pending.

## H. Reproducibility

Tests run={tests.get('tests_run',0)}, passed={tests.get('passed',False)}. Tiny synthetic tests không phải main fits. Sealed complete markers và validated component hashes; no reuse mismatched scopes, no repetition completed fits. Notebook Run All và report-only chỉ đọc artifacts.
Historical3293 files baseline được hash trước milestone; kiểm lại khi seal. E18 checkpoints, A1 model/CSV, seed3407 giữ nguyên. Nếu có thay đổi bất ngờ, integrity check fail, không che giấu.

## I. Public-score limitations

CSV status `generated_not_submitted` chỉ khi inference/validation thành công. Không có Public AUC mới; target≥.955/Top5% không được suy từ CV/calibration. Public/Private noise và repeated development reuse vẫn tồn tại. Không Kaggle submission API/browser automation.

## J. Next experiment

{handoff}
{source}

Run/resume:
```powershell
{run}
```
Report-only:
```powershell
{report}
```
'''
    (out/'analysis.md').write_text(text,encoding='utf8')
    notebook=ROOT/'notebooks/18_5_full_refit_submission.ipynb';nb=nbformat.read(notebook,as_version=4) if notebook.exists() else nbformat.v4.new_notebook();previous={c.get('id'):c for c in nb.cells};cells=[]
    def add(key,kind,source):
        c=previous.get(key) or (nbformat.v4.new_code_cell() if kind=='code' else nbformat.v4.new_markdown_cell());c.id=key;c.source=source
        if kind=='code':c.outputs=[];c.execution_count=None
        cells.append(c)
    add('title','markdown',f"# Milestone18.5 — `{state['status']}`\n\nSaved artifacts only; Run All không train/infer/submit. A1 unchanged.")
    add('setup','code',"from pathlib import Path\nimport sys,json,pandas as pd\nfrom IPython.display import display,Markdown,Image\nROOT=Path.cwd() if (Path.cwd()/'results').exists() else Path.cwd().parent\nOUT=ROOT/'results/evaluations/milestone18_5_b3_full_refit'\nassert Path(sys.executable).resolve()==Path(r'D:\\UIT\\.venvs\\ml-gpu\\Scripts\\python.exe').resolve()\ndef show(name):\n    p=OUT/name\n    if not p.exists():print('Pending:',name);return\n    if name.endswith('.csv'):display(pd.read_csv(p))\n    elif name.endswith('.md'):display(Markdown(p.read_text(encoding='utf8')))\n    else:display(json.loads(p.read_text(encoding='utf8')))\nprint('Zero model fits/inference; saved artifacts only')")
    sections=[('Milestone objective','run_state.json'),('E18 performance evidence','source_provenance.md'),('Selected B3 procedure','model_config.json'),('Training/test data audit','feature_schema.json'),('A1 feature parity','feature_schema.json'),('GLM margin construction','glm_convergence.json'),('LightGBM init-score semantics','model_config.json'),('Full-train calibration design','frozen_protocol.json'),('Calibration fold results','calibration_results.csv'),('Selected boosting rounds','round_selection.json'),('Full-data model refit','full_fit_manifest.json'),('Model bundle','model_bundle_manifest.json'),('Inference parity','inference_parity.json'),('Test prediction distributions','prediction_diagnostics.json'),('B3 submission validation','submission_validation.json'),('Optional R18 logit ensemble','r18_diagnostics.json'),('R18 provenance','a1_provenance.json'),('Resource usage','training_resource_usage.json'),('Reproducibility tests','test_results.json'),('Source attribution','source_provenance.md'),('Limitations and Public/Private risk','analysis.md'),('Submission readiness','submission_readiness.md'),('Next milestone','experiment19_handoff.md')]
    for i,(title,file) in enumerate(sections,1):add(f'h{i}','markdown',f'## {i}. {title}');add(f'c{i}','code',f'show({file!r})')
    add('figures','code','\n'.join(f"display(Image(filename=str(OUT/{n!r})))" for n in figures) or "print('No completed calibration/inference figures yet.')")
    nb.cells=cells;nb.metadata.kernelspec=dict(name='python3',display_name='Python (ml-gpu)',language='python');nbformat.validate(nb)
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
    nbformat.validate(nb);nbformat.write(nb,notebook);save_json(out/'notebook_execution.json',dict(passed=not errors,code_cells_executed=count,errors=errors,model_fits=0,inference_runs=0,python=sys.executable));assert not errors
    before=json.loads((out/'input_manifest.json').read_text(encoding='utf8'));changed=[n for n,h in before.items() if not (ROOT/n).exists() or sha256(ROOT/n)!=h];save_json(out/'artifact_integrity.json',dict(passed=not changed,historical_files_checked=len(before),changed=changed,A1_unchanged=True,E18_unchanged=True,seed3407_unchanged=True));assert not changed,changed
    files=[p for p in out.rglob('*') if p.is_file() and p.name not in ['artifact_manifest.json','runner.lock']]+[notebook]+[ROOT/n for n in ['scripts/run_b3_full_refit_submission.py','src/b3_full_inference.py','src/b3_full_reporting.py','tests/test_b3_full_refit_submission.py']]
    for r in sub.values():files +=[ROOT/r['path'],ROOT/r['manifest']]
    save_json(out/'artifact_manifest.json',{str(p.relative_to(ROOT)):sha256(p) for p in files});print('Notebook18.5 executed',count,'code cells; state',state['status'],'historical files unchanged',len(before),flush=True)
