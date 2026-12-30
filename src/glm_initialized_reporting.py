"""Saved-artifact E18 tables, figures and direct execution of the single notebook18."""
import json,sys,subprocess,traceback
from pathlib import Path
import numpy as np,pandas as pd
from src.common import ROOT,sha256,save_json


def table(out,name):
    p=out/name;return pd.read_csv(p) if p.exists() else pd.DataFrame()


def md(frame):
    if frame.empty:return 'Pending hoặc không được protocol yêu cầu chạy; chưa có metrics cho phần này.\n'
    a=frame.head(100).astype(object).where(pd.notna(frame.head(100)),'NR')
    def value(x):return f'{x:.8f}' if isinstance(x,(float,np.floating)) else str(x).replace('|','/')
    return '|'+ '|'.join(a.columns)+'|\n|'+'|'.join('---' for _ in a.columns)+'|\n'+''.join('|'+ '|'.join(value(x) for x in row)+'|\n' for row in a.itertuples(index=False,name=None))


def generate(out,result):
    import nbformat
    from jupyter_client import KernelManager
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    state=result['state'];screen=table(out,'screening_results.csv');glm=table(out,'glm_diagnostics.csv');correction=table(out,'correction_diagnostics.csv');cv=table(out,'cv_summary.csv');paired=table(out,'paired_deltas.csv');ci=table(out,'bootstrap_intervals.csv');importance=table(out,'feature_importance.csv')
    tests=json.loads((out/'test_results.json').read_text(encoding='utf-8')) if (out/'test_results.json').exists() else dict(passed=False,tests_run=0,status='pending')
    parity=json.loads((out/'init_score_parity.json').read_text(encoding='utf-8')) if (out/'init_score_parity.json').exists() else dict(passed=False,status='pending')
    figures=[]
    if not screen.empty:
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        for ax,c,title in [(axes[0],'roc_auc','Inner ROC-AUC'),(axes[1],'average_precision','Inner AP')]:
            ax.bar(screen.arm,screen[c]);ax.set_ylim(max(0,float(screen[c].min())-.001),min(1,float(screen[c].max())+.001));ax.set_title(title+'; seed42/fold1 I/J');ax.grid(axis='y',alpha=.2)
        fig.tight_layout();fig.savefig(out/'screening.png',dpi=140);plt.close(fig);figures.append('screening.png')
    if not glm.empty:
        fig,axes=plt.subplots(1,2,figsize=(12,4));labels=glm.fit_id
        axes[0].scatter(range(len(glm)),glm.train_auc,label='Train');axes[0].scatter(range(len(glm)),glm.roc_auc,label='Held-out');axes[0].legend();axes[0].set_title('GLM train/validation ROC-AUC')
        axes[1].bar(np.arange(len(glm))-.15,glm.train_logit_std,.3,label='Train logit std');axes[1].bar(np.arange(len(glm))+.15,glm.valid_logit_std,.3,label='Validation logit std');axes[1].legend();axes[1].set_title('GLM score-scale shift')
        for ax in axes:ax.set_xticks(range(len(glm)),labels,rotation=35,ha='right');ax.grid(axis='y',alpha=.2)
        fig.tight_layout();fig.savefig(out/'glm_shift.png',dpi=140);plt.close(fig);figures.append('glm_shift.png')
    if not cv.empty:
        fig,ax=plt.subplots(figsize=(8,4));cv.pivot(index='arm',columns='seed',values='mean_fold_auc').plot.bar(ax=ax);ax.set_title('Complete3-fold CV only');ax.set_ylim(max(0,float(cv.mean_fold_auc.min())-.001),min(1,float(cv.mean_fold_auc.max())+.001));fig.tight_layout();fig.savefig(out/'cv_auc.png',dpi=140);plt.close(fig);figures.append('cv_auc.png')
    if not importance.empty:
        top=importance.groupby('feature').gain.mean().nlargest(18).sort_values();fig,ax=plt.subplots(figsize=(10,6));top.plot.barh(ax=ax);ax.set_title('Correction booster gain importance; no causal attribution');fig.tight_layout();fig.savefig(out/'correction_importance.png',dpi=140);plt.close(fig);figures.append('correction_importance.png')
    decision=f"Trạng thái `{state['status']}`. Full repeated CV hoàn tất: {result['full_cv_complete']}. Candidates qua gate: {result.get('eligible_candidates',[])}. Incumbent A1 giữ nguyên."
    source='''# Scientific provenance

Nguồn chính: [goodpjw2008, Part12](https://www.kaggle.com/code/goodpjw2008/s6e11-part-12-wide-stack-2nd-lm-lb-0-95298), source B61/62/69/74/76/Part6.5 theo manifest E16.
B74 embedded gboost.py ghi upstream [megayak v7](https://www.kaggle.com/code/megayak/s6e11-per-value-digit-te-shallow-tree-stack), Apache2.0 theo attribution của B74; upstream page chưa truy cập trực tiếp được, không nhận là source độc lập đã tải/kiểm tra.
Nguồn đối chiếu: [Alex Chilton](https://www.kaggle.com/code/alexchilton/credit-card-fraud-lb-0-9524-shallow-tree-stack), A43/A45; XGBoost base_margin trong A45 khác LightGBM init_score.
[LightGBM4.7 official API](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMClassifier.html) xác nhận fit có init_score/eval_init_score; semantics inference được kiểm bằng installed-version synthetic tests.
Public code chỉ được parse/read, không execute. Không load borrowed predictions, token keys, joint G-test, test data hoặc external data.

Đây là own controlled adaptation: A1 compact18TE m20/seed731, train-only preprocessing, saved nested3folds×2seeds; booster exact local depth2/leaves4/LR.05/cap6000/ES200.
Public systems dùng nhiều value/digit/leading/joint/token features, smoothing/solver/booster khác; không nhận tái lập public CV/LB và không cộng gains vào local results.
Theo user resolution E18 mới: GLM I/T logits in-sample, C.3/LBFGS/max1000/tol1e-6, raw scaling; không CF GLM/log1p/spline/numerical OHE rescue. J/V labels không vào training/preprocessing.
'''
    (out/'source_provenance.md').write_text(source,encoding='utf-8')
    py=r'D:\UIT\.venvs\ml-gpu\Scripts\python.exe';script=str(ROOT/'scripts/run_glm_initialized_lightgbm.py');run=f"& '{py}' -B -X utf8 '{script}' --run";report=f"& '{py}' -B -X utf8 '{script}' --report"
    instructions=f'''# Experiment18 — run/resume

Chạy một runner tại một thời điểm. Preferred available≥3GiB trước mỗi fit; hard available≥2GiB và combinedRSS≤3GiB trong worker. CPU2,sequential. Không tự đóng ứng dụng hoặc thay cấu hình.

```powershell
{run}
```
Tự verify protocol/source/input/split/model hashes và skip completed fits. B2/B3 screening được reuse cho đúng seed42/fold1 inner. Tối đa25 main estimator attempts, gồm12GLM42+12offsetbooster+1GLM24 nếu full CV được promote; worker budget3h. Interrupted estimator attempts tiêu budget, không tự tăng hoặc tự retry trong cùng phiên.
Nếu B2 nonconverged: `convergence_inconclusive`, giữ checkpoint, không train B3 hoặc tăng max_iter/đổi representation để cứu scores. Main stages chưa chạy thì metrics là pending.

Chỉ cập nhật report và execute notebook từ saved artifacts, không model fitting hoặc bootstrap mới:
```powershell
{report}
```
Notebook duy nhất: `{ROOT/'notebooks/18_glm_initialized_lightgbm.ipynb'}`.
Results tại `{out}`; `screening_results.csv`, `glm_diagnostics.csv`, `correction_diagnostics.csv`. Full-CV tables/OOF chỉ tạo khi có actual outer predictions/coverage.
'''
    (out/'resume_instructions.md').write_text(instructions,encoding='utf-8');(out/'decision_note.md').write_text(decision,encoding='utf-8')
    deployment='''# Deployment specification — chưa thực hiện

Chỉ sau authorization riêng: full training CF5 target encoding m20/seed731; GLM42 fit full-training CF feature design, obtain **in-sample GLM logits**, fit fixed-round offset LightGBM on same42 features. Final rounds cần freeze riêng từ development, không xem test labels.
Serialize encoder+trainingcategoryschema+GLM numeric/TE scalers+OHE+GLM model+booster+parameters+scope/version hashes. Test: transform với full-training TE maps; preserve raw category strings cho GLM OHE; native category mapping cho booster; z=GLM.decision_function; delta=booster.predict(raw_score=True); p=sigmoid(z+delta), cộng baseline đúng một lần.
R18 cần final A1 và B3 predictions cùng IDs/order; dùng fixed logit50/50, không tuning theo test hoặc public LB. Chưa tạo final model/test predictions/submission trong E18.
Calibration nếu làm phải là training-only procedure đã đăng ký riêng; không thêm calibration vào E18 sau scores.
'''
    (out/'deployment_specification.md').write_text(deployment,encoding='utf-8')
    findings=''
    if not screen.empty and {'B1','B2'}<=set(screen.arm):
        s=screen.set_index('arm');findings+=f"B2−B1 innerΔAUC={s.loc['B2','roc_auc']-s.loc['B1','roc_auc']:+.8f}; đây là so sánh additive control có thay C/tol/max_iter đã freeze, không thuần feature-only effect. "
        if 'B3' in s:findings+=f"B3−B2 innerΔAUC={s.loc['B3','roc_auc']-s.loc['B2','roc_auc']:+.8f}; correction-only AUC không phải composite AUC. "
    text=f'''# Experiment18 — GLM-Initialized LightGBM

## 1. State và protocol

{decision}
Frozen SHA256: `{result.get('protocol_sha256')}`. B0=savedA142; B1=LR24 E15-compatible C1/max500; B2=LR42 C.3/max1000/tol1e-6/LBFGS/L2; B3=exact A1 booster initialized bằng B2 logits. User chọn raw scaling và in-sample training logits; E16 CF/log1p/max3000 giữ cho ablation riêng. Không thay sau AUC.

## 2. Init-score correctness

{json.dumps(parity,ensure_ascii=False)}

Final margin=z_GLM+raw_tree_correction, probability=sigmoid(final margin). Native J evaluation phải khớp explicit reconstruction≤1e-12. GLM/preprocessors và native booster serialize riêng, checkpoint binding theo cache/population/protocol hash.

## 3. Screening B0/B1/B2/B3 và predefined R18

{md(screen)}
R18=sigmoid(.5logit(clip(A1,1e-6,1−1e-6))+.5B3_final_margin), không additional fit/weight search.

## 4. GLM value, convergence và overfitting

{findings}
{md(glm)}
Training GLM logits **in-sample, không OOF**. J/V labels absent khỏi fit/scaler/OHE/encoder; TE training rows vẫn complement-only CF5. Detailed logits/class-conditional quantiles, warnings, coefficients, block contributions và TE-logit correlation lưu theo checkpoint. Mean/std shift và train–validation gaps là descriptive, không chứng minh causal failure.

## 5. Correction behavior

{md(correction)}
Correction mean/std, class distributions, GLM/correction correlations, correction-only/final AUC và native-eval parity được lưu; feature gain không causal attribution.

## 6. Full repeated CV và gate

{md(cv)}
{md(paired)}
{md(ci)}
Chỉ khi B3 hoặc R18 screeningΔ>0 với valid convergence mới full seed42/2026×3folds; reuse exact screening inner checkpoints. Gate mỗi seed meanΔ≥.0005,≥2/3positive,worst≥−.001. B3/R18 là hai candidates riêng. B2 research lead không tự thay challenger. Không điền CV khi screening dừng hoặc partial coverage.

## 7. Resources và reproducibility

Tests đã chạy: {tests.get('tests_run',0)}, passed={tests.get('passed',False)}. Successful main fits={result['successful_estimator_fits']}; main attempts={result['physical_estimator_attempts']}. Tiny synthetic fits tách main25budget. Resource usage: {json.dumps(result['resource_usage'],ensure_ascii=False)}.
CPU2/sequential/start3GiB/hard2GiB/RSS3GiB; no downsample/hyperparameter reduction. Report-only/notebook Run All không fit. Historical source/model/notebook hashes kiểm khi seal.

## 8. Source adaptation và limitations

{source}
{result['limitations']}
Public B76 GLM.95047→trees.95137 là source result khác protocol; không expected local gain. CV/Public gap có thể lớn; không suy leaderboard hoặc rank từ screening/AP.

## 9. Decision và roadmap

{decision}
Nếu screening âm hoặc nonconvergence: giữ A1; E16 strict CF/log1p là ablation riêng có thể nghiên cứu sau, chưa mở E19. Nếu B3/R18 qua repeated-CV gate: giữ recipe và deployment prerequisites, chưa full-data train/test inference/submission.

## 10. Commands

Run/resume:
```powershell
{run}
```
Report-only:
```powershell
{report}
```
'''
    if (out/'historical_notebook15_recovery.json').exists():
        text+='\n## Historical notebook15 recovery\n\nTrong phiên E18, notebook15 bị lưu ngược về resource_blocked. User yêu cầu khôi phục:55 source/output payloads phục hồi từ pre-E18 audit, giữ stale-file backup; không rerun/retrain E15. Metadata/cell ID của cell thiếu được dựng lại nên SHA không bằng bản gốc. Input manifest gốc giữ nguyên;2706 historical files khác byte-identical. Xem historical_notebook15_recovery.json. Reporting-only amendment không thay model/OOF/gates hoặc scientific protocol.\n'
    (out/'analysis.md').write_text(text,encoding='utf-8')
    notebook=ROOT/'notebooks/18_glm_initialized_lightgbm.ipynb';nb=nbformat.read(notebook,as_version=4) if notebook.exists() else nbformat.v4.new_notebook();previous={c.get('id'):c for c in nb.cells};cells=[]
    def add(key,kind,text):
        c=previous.get(key) or (nbformat.v4.new_code_cell() if kind=='code' else nbformat.v4.new_markdown_cell());c.id=key;c.source=text
        if kind=='code':c.outputs=[];c.execution_count=None
        cells.append(c)
    add('title','markdown',f"# Experiment18 — `{state['status']}`\n\nSaved artifacts only. A1 unchanged; raw scaling/in-sample GLM protocol.")
    add('setup','code',"from pathlib import Path\nimport sys,json,pandas as pd\nfrom IPython.display import display,Markdown,Image\nROOT=Path.cwd() if (Path.cwd()/'results').exists() else Path.cwd().parent\nOUT=ROOT/'results/evaluations/experiment18_glm_initialized_lightgbm'\nassert Path(sys.executable).resolve()==Path(r'D:\\UIT\\.venvs\\ml-gpu\\Scripts\\python.exe').resolve()\ndef show(name):\n    p=OUT/name\n    if not p.exists():print('Pending/not executed:',name);return\n    if name.endswith('.csv'):\n        d=pd.read_csv(p);display(d.astype(object).where(pd.notna(d),'NR'))\n    elif name.endswith('.md'):display(Markdown(p.read_text(encoding='utf-8')))\n    else:display(json.loads(p.read_text(encoding='utf-8')))\nprint('Zero estimator fits; saved artifacts only')")
    sections=[('Objective','decision_note.md','ROC-AUC primary; additive baseline + nonlinear correction.'),('E17 findings','protocol_conflicts.json','C1/C2 screening âm; E18 chỉ dùng A142.'),('Public-method motivation and citations','source_provenance.md','Own controlled adaptation, không borrowed predictions.'),('Mathematical formulation','init_score_parity.json','z_final=z_GLM+delta_tree; p=sigmoid(z_final), cộng baseline đúng một lần.'),('A1 representation and controls','baseline_verification.json','42 features, exact saved I/J order.'),('B0–B3 arms','glm_config.json','B0=A1, B1=GLM24, B2=GLM42, B3=GLM-initialized A1 booster.'),('GLM preprocessing','glm_config.json','Train-only scaler/OHE; flags0/1; float64 CSR.'),('GLM logit transforms','glm_config.json','18 legacy TE probabilities clipped1e-6 rồi logit và train-only scaling.'),('LightGBM init_score semantics','init_score_parity.json','Native evaluation versus explicit margin reconstruction trước main training.'),('Leakage protocol','split_verification.json','GLM I/T logits in-sample, J/V hoàn toàn held-out; TE complement-only.'),('Preflight','environment.json','No packages installed; source/data/model hash verification.'),('Correctness tests','test_results.json','Chỉ ghi pass cho tests thực thi.'),('Inner screening','screening_results.csv','Positive B3 hoặc R18ΔAUC và valid convergence mới promote.'),('GLM vs LightGBM results','screening_results.csv',findings),('Correction diagnostics','correction_diagnostics.csv','Correction-only ranking, final ranking và score distributions.'),('R18 predefined ensemble','screening_results.csv','Fixed logit50/50 A1+B3; không weight grid.'),('Full repeated CV','cv_summary.csv','Chỉ xuất hiện khi có actual outer results.'),('Fold-wise ROC-AUC/AP','fold_results.csv','Aligned same rows/folds/seeds; primary mean-fold.'),('Generalization gaps','glm_diagnostics.csv','Train/validation logit scales và AUC gaps; không coi in-sample training logits là OOF.'),('Statistical uncertainty','bootstrap_intervals.csv','1000 paired fold×target bootstrap; two seeds correlated; no selected-candidate bias correction.'),('Feature importance','feature_importance.csv','Correlated features; importance không causal.'),('Computational resources','resource_usage.json','CPU2,sequential,available hard2GiB/RSS3GiB.'),('Comparison with public notebook','source_provenance.md','Different representation/learner/solver/boundaries; không extrapolate LB.'),('Scientific limitations','experiment_summary.json',result['limitations']),('Decision','decision_note.md',decision),('Next roadmap','deployment_specification.md','Không tự mở E19 hoặc final inference.')]
    for i,(title,file,body) in enumerate(sections,1):add(f'h{i}','markdown',f'## {i}. {title}\n\n'+body);add(f'c{i}','code',f'show({file!r})')
    add('figures','code','\n'.join(f"display(Image(filename=str(OUT/{n!r})))" for n in figures) or "print('Pending actual training figures.')")
    nb.cells=cells;nb.metadata.kernelspec=dict(name='python3',display_name='Python (ml-gpu)',language='python');nbformat.validate(nb)
    km=KernelManager(kernel_name='python3');km.kernel_spec.argv=[sys.executable,'-B','-X','utf8','-m','ipykernel_launcher','-f','{connection_file}'];client=None;errors=[];count=0
    with (out/'notebook_kernel.log').open('w',encoding='utf-8') as log:
        try:
            km.start_kernel(cwd=str(ROOT),stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW);client=km.blocking_client();client.start_channels();client.wait_for_ready(timeout=60)
            for c in nb.cells:
                if c.cell_type!='code':continue
                def capture(msg):
                    if msg['header']['msg_type'] in ['stream','display_data','execute_result','error']:c.outputs.append(nbformat.v4.output_from_msg(msg))
                reply=client.execute_interactive(c.source,timeout=120,output_hook=capture);c.execution_count=reply['content']['execution_count'];count+=1
                if reply['content']['status']!='ok':errors.append(reply['content']);break
        except Exception as exc:errors.append(dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
        finally:
            if km.has_kernel:km.shutdown_kernel(now=True)
            if client is not None:client.stop_channels()
    nbformat.validate(nb);nbformat.write(nb,notebook);save_json(out/'notebook_execution.json',dict(passed=not errors,code_cells_executed=count,errors=errors,python=sys.executable,model_fits=0));assert not errors
    before=json.loads((out/'input_manifest.json').read_text(encoding='utf-8'));changed=[p for p,h in before.items() if not (ROOT/p).exists() or sha256(ROOT/p)!=h]
    authorized=[];unexpected=list(changed)
    recovery=out/'historical_notebook15_recovery.json'
    if recovery.exists():
        r=json.loads(recovery.read_text(encoding='utf-8'));name='notebooks\\15_classical_ml_benchmark.ipynb'
        assert r['user_authorized'] and r['expected_original_sha256']==before[name] and sha256(ROOT/name)==r['restored_sha256']
        original=json.loads((ROOT/r['source_audit']).read_text(encoding='utf-8'));restored=json.loads((ROOT/name).read_text(encoding='utf-8'));assert len(original['cells'])==len(restored['cells'])==55
        for a,b in zip(original['cells'],restored['cells']):assert a['source']==''.join(b['source']) and a['outputs']==b.get('outputs',[]) and a['type']==b['cell_type']
        authorized.append(dict(path=name,original_sha256=before[name],restored_sha256=r['restored_sha256'],byte_identical=False,source_and_outputs_identical=True,user_authorized=True))
        unexpected=[p for p in unexpected if p!=name]
    save_json(out/'artifact_integrity.json',dict(passed=not unexpected,historical_files_checked=len(before),byte_identical_files=len(before)-len(changed),changed=changed,unexpected_changes=unexpected,authorized_notebook_recoveries=authorized,A1_unchanged=True,seed3407_unchanged=True));assert not unexpected,unexpected
    files=[p for p in out.rglob('*') if p.is_file() and p.name not in ['artifact_manifest.json','runner.lock']]+[notebook]+[ROOT/p for p in ['scripts/run_glm_initialized_lightgbm.py','src/glm_initialized_lightgbm.py','src/glm_initialized_reporting.py','tests/test_glm_initialized_lightgbm.py']]
    save_json(out/'artifact_manifest.json',{str(p.relative_to(ROOT)):sha256(p) for p in files});print('Notebook18 executed',count,'code cells; state',state['status'],'historical files unchanged',len(before),flush=True)
