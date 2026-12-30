"""Saved-artifact-only E19 report and single executed notebook. Never calls a learner."""
import json,sys,subprocess,traceback
from pathlib import Path
import numpy as np,pandas as pd,nbformat,psutil
from jupyter_client import KernelManager
from src.common import ROOT,sha256,save_json

OUT=ROOT/'results/evaluations/experiment19_xgboost_digit_te'
SOURCES=['scripts/run_xgboost_digit_te.py','src/xgboost_digit_te.py','src/xgboost_digit_reporting.py','tests/test_xgboost_digit_te.py']


def table(name):
    p=OUT/name
    if not p.exists():return 'Pending: chưa có saved measurements.'
    return pd.read_csv(p).to_string(index=False)


def figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    paths=[]
    if (OUT/'screening_results.csv').exists():
        d=pd.read_csv(OUT/'screening_results.csv');fig,axes=plt.subplots(1,2,figsize=(10,3.6))
        for ax,metric in zip(axes,['roc_auc','average_precision']):ax.bar(d.arm,d[metric]);ax.set_title('Matched inner '+metric);ax.set_ylim(max(0,d[metric].min()-.01),min(1,d[metric].max()+.005));ax.grid(axis='y',alpha=.2)
        fig.tight_layout();p=OUT/'screening.png';fig.savefig(p,dpi=140);plt.close(fig);paths.append(p.name)
    if (OUT/'paired_deltas.csv').exists():
        d=pd.read_csv(OUT/'paired_deltas.csv');d=d[d.reference=='B3'];fig,axes=plt.subplots(1,2,figsize=(10,3.6),sharey=True)
        for ax,seed in zip(axes,[42,2026]):
            for a in ['X1','R19-A','R19-B']:
                r=d[(d.seed==seed)&(d.candidate==a)];ax.plot(r.fold,r.delta_auc,'o-',label=a)
            ax.axhline(0,color='black',lw=.7);ax.axhline(.0005,color='grey',ls='--');ax.set_title(f'Paired AUC delta vs B3, seed{seed}');ax.set_xticks([1,2,3]);ax.legend();ax.grid(alpha=.2)
        fig.tight_layout();p=OUT/'paired_deltas.png';fig.savefig(p,dpi=140);plt.close(fig);paths.append(p.name)
    return paths


def render(result):
    out=OUT;status=result['state']['status'];tests=json.loads((out/'test_results.json').read_text(encoding='utf8')) if (out/'test_results.json').exists() else dict(passed=False,tests_run=0)
    run=f"& '{sys.executable}' -B -X utf8 '{ROOT / 'scripts/run_xgboost_digit_te.py'}' --run";report=run.rsplit(' --run',1)[0]+' --report'
    instructions=f'''# Resume Experiment19

Chạy bằng PowerShell, không cần sửa code. Runner tự kiểm tra environment, hashes và saved splits; bỏ qua completed fits hợp lệ. Ưu tiên RAM available ≥3GiB trước mỗi worker, giữ hard2GiB, combinedRSS≤3GiB, CPU2, một worker. Không tự đóng ứng dụng.

Run/resume toàn bộ protocol (screening rồi CV nếu promoted):
```powershell
{run}
```

Chỉ cập nhật báo cáo và execute trực tiếp notebook19 từ saved artifacts, không train/infer:
```powershell
{report}
```

Khi resource-blocked: completed checkpoints được giữ. Lần --run kế tiếp là explicit retry, tối đa2attempt/X1 logical stage; không tự retry trong một lần chạy. X0 replay chỉ1attempt nếu provenance thiếu, nếu không reuse E15 inner. Runtimebudget10800s gồm interrupted workers/analysis. Screening âm hoặc nonconvergence sẽ dừng theo protocol, không tăng cap. Notebook `notebooks/19_xgboost_digit_te.ipynb`; kết quả `results/evaluations/experiment19_xgboost_digit_te/`. Không test inference/submission/seed3407.
'''
    (out/'resume_instructions.md').write_text(instructions,encoding='utf8')
    source='''# Source provenance

XGBoost learner và raw24 preprocessing: own E15 benchmark_protocol.json, classical_ml_preprocessing.py, cùng versions/environment. X0 chỉseed42. Raw E15 design prefix giữ nguyên rồi append18numericalTE; OHE train-only, numericunscaled, densefloat32 bảo toàn zeros.

Digit-Key TE: own frozen E10/11 encoder; m20, CF5seed731; keys float64 trướcfloat32, complement-only priors và saved unsorted I row order. E17 helper chỉC0, không C1/C2. Fresh I/J và T/V maps; outer worker không nhận V labels.

B3: own E18 OOF/checkpoints/GLM provenance; matched heldJ inner B3, không dùng outerT model để screening J. M18.5 B3 Public .95047 và A1 .94979/R18 .95037/S2 .94681 do người dùng báo, không truy vấn/xác nhận Kaggle độc lập. M18.5 generation-time manifests và submitted CSV giữ nguyên.

API reference: https://xgboost.readthedocs.io/en/stable/python/python_api.html (stable docs3.4.2; installed3.4.1 pinned, local compatibility tests). Early stopping constructor-only trong inner, best_iteration zero-based+1; outer fixedrounds, noevalset. Public solutions E16 chỉ là nghiên cứu ý tưởng lịch sử; không execute notebook công khai hoặc dùng prediction bank ngoài project.
'''
    (out/'source_provenance.md').write_text(source,encoding='utf8')
    handoff20='''# E20 recommendation — chưa triển khai

Joint GLM / GLM-initialized boosting trên one-hot digit/value representations là hướng tiếp theo nếu fixed XGBoost contribution âm hoặc quá nhỏ. Cần protocol riêng, train-only feature fitting và nested held-out validation; không thay E18 in-sample GLM scientific configuration để cứu kết quả.
'''
    handoff21='''# E21 OOF handoff — chưa triển khai

Chỉ dùng complete self-generated aligned OOF, saved splits và checkpoint provenance. Nếu E19 có complementary contribution, bàn giao X1 và hai fixed logit recipes, metrics/gates/diversity/CI với giới hạn development reuse. E19 không fit meta-model, không search thêm weights. Nếu OOF chưa complete, không có X1 member đủ điều kiện.
'''
    (out/'experiment20_handoff.md').write_text(handoff20,encoding='utf8');(out/'experiment21_handoff.md').write_text(handoff21,encoding='utf8')
    recommendation='E21: giữ X1 như complementary OOF member, kiểm tra với protocol stacking riêng.' if result['decision']['status'] in ['xgb_candidate_found','ensemble_candidate_found','exploratory_competition_candidate'] and result['full_cv_complete'] else ('E20: nghiên cứu Joint GLM bằng protocol riêng.' if result['state'].get('experiment_complete') else 'Hoàn tất E19 từ checkpoint trước; E20/E21 chưa có quyết định dựa trên full measurements.')
    sections=[
        ('A. E19 objective','Kiểm tra transfer18Digit-KeyTE sang XGBoost E15 bằng matched learner, rồi đo complementary ranking với B3. Không HPO hoặc dự báo Public từ CV.'),
        ('B. Matched representation effect','X0 có historical matched CV seed42, không có seed2026. X1 giữ hyperparameters, raw54prefix và append18TE; logical42, actual width đo theo vocab.\n\n'+table('screening_results.csv')),
        ('C. Screening','Saved seed42fold1 I/J, reuse X0inner nếu verified. Promote X1−X0>0 OR R19-A−B3>0 cùng convergence/correctness hợp lệ; B3inner đúng scope.\n\n'+table('screening_results.csv')),
        ('D. Full repeated CV',f"Complete seeds={result['completed_seeds']}; full_cv_complete={result['full_cv_complete']}.\n\n"+table('cv_summary.csv')),
        ('E. Comparison with B3','B3 Public incumbent0.95047 do user báo; gap đến0.955 là0.00453. Không có E19 Public score. Paired folds cũng so với A1; X0 chỉseed42.\n\n'+table('paired_deltas.csv')),
        ('F. Ensemble contribution','R19-A=.75B3+.25X1; R19-B=.5B3+.5X1 trong logit space, clip cả hai1e-6. Hai weights cố định.\n\n'+table('ensemble_results.csv')),
        ('G. Diversity','B3/X1 Pearson, Spearman theo fold/pooled/class; 200000 shared positive-negativepairs/fold chunk50000; sampled pair errors không thay exactAUC. Brier/logloss, probability/logitquantiles và ties là diagnostics, không calibrationfit.\n\n'+table('model_diversity.csv')+'\n\n'+table('pair_disagreements.csv')),
        ('H. Statistical reliability','Gate mỗi seed: meanΔ≥.0005,≥2positivefolds,worst≥−.001,valid. Weak fixedensemble policy: meanΔ>0 mỗi seed,≥2positivefolds,worst≥−.001; exploratory only. Tie maximin within1e-4 preferX1/R19-A/R19-B. Bootstrap fixed finalists X1/R19-A,1000 paired fold×target replicates RNG190731; R19-B không chọnCI hậu nghiệm. Repeated seeds dùng cùng dataset, không độc lập; bootstrap không sửa adaptive selection/development reuse.\n\n'+table('selection_gate.csv')+'\n\n'+table('bootstrap_intervals.csv')),
        ('I. Resource efficiency',json.dumps(result['resources'],ensure_ascii=False,indent=2)),
        ('J. Reproducibility',f"Tests: {json.dumps(tests,ensure_ascii=False)}. Protocol SHA256={result['protocol_sha256']}. Sealed component hashes, scope-bound caches, model/design/encoder fresh reload parity và exact ref prefix parity. Completed valid stages được skip trước resource guard. Historical snapshot3603files kiểm tra lại khi seal; không sửa A1/B3/E15/M18.5/seed3407."),
        ('K. Decision',f"Actual state `{status}`; model fits={result['physical_estimator_attempts']}; successful={result['successful_estimator_fits']}; analysis_complete={result['analyses_complete']}. Decision={json.dumps(result['decision'],ensure_ascii=False)}. Nếu pending, không xem unavailable metrics là pass."),
        ('L. Next experiment',recommendation+' Chỉ đề xuất, không tự triển khai. Không full-data training/test inference/submission trong E19.')]
    text='# Experiment19 — '+status+'\n\n'+'\n\n'.join('## '+title+'\n\n'+body for title,body in sections)+'\n\n'+instructions
    (out/'analysis.md').write_text(text,encoding='utf8');(out/'decision_note.md').write_text(sections[10][1]+'\n\n'+recommendation,encoding='utf8')
    plots=figures();notebook=ROOT/'notebooks/19_xgboost_digit_te.ipynb';nb=nbformat.read(notebook,as_version=4) if notebook.exists() else nbformat.v4.new_notebook();previous={c.get('id'):c for c in nb.cells};cells=[]
    def add(key,kind,source):
        c=previous.get(key) or (nbformat.v4.new_code_cell() if kind=='code' else nbformat.v4.new_markdown_cell());c.id=key;c.source=source
        if kind=='code':c.outputs=[];c.execution_count=None
        cells.append(c)
    add('title','markdown',f'# Experiment19 — {status}\n\nRun All chỉ đọc saved artifacts; không gọi learner hoặc training runner.')
    add('setup','code',"from pathlib import Path\nimport sys,json,pandas as pd\nfrom IPython.display import display,Markdown,Image\nROOT=Path.cwd() if (Path.cwd()/'results').exists() else Path.cwd().parent\nOUT=ROOT/'results/evaluations/experiment19_xgboost_digit_te'\nassert Path(sys.executable).resolve()==Path(r'D:\\UIT\\.venvs\\ml-gpu\\Scripts\\python.exe').resolve()\ndef show(name):\n    p=OUT/name\n    if not p.exists():print('Pending:',name);return\n    if name.endswith('.csv'):display(pd.read_csv(p))\n    elif name.endswith('.md'):display(Markdown(p.read_text(encoding='utf8')))\n    else:\n        v=json.loads(p.read_text(encoding='utf8'))\n        if name=='frozen_protocol.json':v={k:v[k] for k in v if k not in ['inputs','sources']}\n        display(v)\nprint('Saved artifacts only; no training/inference')")
    titles=['Research objectives','E15–E18.5 background','Current Public incumbent B3','XGBoost24 E15 baseline','Digit-Key TE representation','X0/X1 matched experiment','Frozen hyperparameters','Nested encoding protocol','Leakage/correctness tests','Preflight','Screening results','TE support diagnostics','Conditional full repeated CV','Fold-wise ROC-AUC','AP comparison','Training/validation gap','X1 vs A1/B3','Prediction diversity','Pairwise ranking errors','R19-A/R19-B ensembles','Bootstrap uncertainty','Resource usage','Scientific limitations','Source provenance','Decision','E20/E21 handoff']
    files=['run_state.json','source_provenance.md','public_results_user_reported.json','reference_verification.json','feature_schema.json','feature_schema.json','xgboost_config.json','frozen_protocol.json','test_results.json','split_verification.json','screening_results.csv','te_diagnostics.csv','cv_summary.csv','fold_results.csv','cv_summary.csv','fold_results.csv','paired_deltas.csv','model_diversity.csv','pair_disagreements.csv','ensemble_results.csv','bootstrap_intervals.csv','resource_usage.json','analysis.md','source_provenance.md','decision_note.md','experiment21_handoff.md']
    for i,(title,file) in enumerate(zip(titles,files),1):add(f'h{i}','markdown',f'## {i}. {title}');add(f'c{i}','code',f'show({file!r})')
    add('figures','code','\n'.join(f'display(Image(filename=str(OUT/{p!r})))' for p in plots) or "print('Pending: no real measurements for plots yet.')")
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
    before=json.loads((out/'input_manifest.json').read_text(encoding='utf8'));changed=[n for n,h in before.items() if not (ROOT/n).exists() or sha256(ROOT/n)!=h];save_json(out/'artifact_integrity.json',dict(passed=not changed,historical_files_checked=len(before),changed=changed));assert not changed,changed
    files=[p for p in out.rglob('*') if p.is_file() and p.name not in ['artifact_manifest.json','runner.lock']]+[notebook]+[ROOT/n for n in SOURCES];save_json(out/'artifact_manifest.json',{str(p.relative_to(ROOT)):sha256(p) for p in files})
    print('Notebook19 executed',count,'code cells; state',status,'historical unchanged',len(before),flush=True)
