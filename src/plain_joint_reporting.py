"""E20 saved-artifact reports and single executed notebook; never calls learners."""
import sys,json,traceback,subprocess
from pathlib import Path
import pandas as pd,nbformat
from jupyter_client import KernelManager
from src.common import ROOT,sha256,save_json
OUT=ROOT/'results/evaluations/experiment20_plain_joint_glm'
SOURCES=['scripts/run_plain_joint_glm.py','src/plain_joint_glm.py','src/plain_joint_reporting.py','tests/test_plain_joint_glm.py']


def table(name):
    p=OUT/name
    return 'Pending: chưa có actual measurements.' if not p.exists() else '```text\n'+pd.read_csv(p).to_string(index=False)+'\n```'


def figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plots=[]
    for file,title in [('screening_results.csv','Matched GLM screening I/J'),('booster_screening.csv','Selected GLM + exact A1 tree features')]:
        if not (OUT/file).exists():continue
        d=pd.read_csv(OUT/file);fig,axes=plt.subplots(1,2,figsize=(10,3.7))
        for ax,metric in zip(axes,['roc_auc','average_precision']):ax.bar(d.arm,d[metric]);ax.set_title(title+'\n'+metric);ax.set_ylim(max(0,d[metric].min()-.005),min(1,d[metric].max()+.002));ax.grid(axis='y',alpha=.2)
        fig.tight_layout();name=file.replace('_results.csv','.png').replace('.csv','.png');fig.savefig(OUT/name,dpi=140);plt.close(fig);plots.append(name)
    if (OUT/'paired_deltas.csv').exists():
        d=pd.read_csv(OUT/'paired_deltas.csv');fig,axes=plt.subplots(1,2,figsize=(10,3.7),sharey=True)
        for ax,seed in zip(axes,[42,2026]):
            for arm in ['G','GB','E20-R']:
                a=d[(d.seed==seed)&(d.candidate==arm)&(d.reference=='B3')];ax.plot(a.fold,a.delta_auc,'o-',label=arm)
            ax.axhline(0,color='black',lw=.7);ax.axhline(.0005,color='grey',ls='--');ax.set_xticks([1,2,3]);ax.set_title(f'Paired AUC vs B3, seed{seed}');ax.legend();ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(OUT/'paired_deltas.png',dpi=140);plt.close(fig);plots.append('paired_deltas.png')
    return plots


def render(result):
    out=OUT;s=result['state'];tests=json.loads((out/'test_results.json').read_text(encoding='utf8')) if (out/'test_results.json').exists() else dict(passed=False,tests_run=0);run=f"& '{sys.executable}' -B -X utf8 '{ROOT/'scripts/run_plain_joint_glm.py'}' --run";report=run.rsplit(' --run',1)[0]+' --report'
    instructions=f'''# Run/resume Experiment20

Một lệnh PowerShell cho toàn bộ frozen protocol; recovery reuse screening/selectedG5/pilot nguyên vẹn và chỉ chạy stages còn thiếu:
```powershell
{run}
```

Chỉ cập nhật báo cáo và execute trực tiếp notebook20 từ saved artifacts, không train/infer learner:
```powershell
{report}
```

Không cần sửa code thủ công. Giữ availableRAM≥3GiB trước worker, hard2GiB khi chạy, combinedRSS≤3GiB, CPU2, tuần tự. Không tự đóng apps. Runner kiểm tra phiên bản/hashes/scope; bỏ qua completed verified fits trước resource guard. Khi bị ngắt, chỉ lần --run mới được retry stage, tối đa2attempt/stage, không automatic retry. Active worker budget10800s gồm interrupted stages/analysis. Không đổi smoothing/C/solver/min_frequency/cap để vượt guard. Nếu memory thấp thì `code_ready_training_pending`, tiếp tục khi đủ RAM.

Notebook: `notebooks/20_plain_joint_glm.ipynb`; tables/checkpoints: `results/evaluations/experiment20_plain_joint_glm/`. Run All chỉ đọc artifacts. Không test inference, không seed3407, không submission/E21 tự động.
''';(out/'resume_instructions.md').write_text(instructions,encoding='utf8')
    provenance='''# Public source audit and local adaptation

Hai public notebooks tại `references/public_s6e11/` đã được đọc/parse, lưu nguyên notebook và SHA256 trong read audits; không execute bất kỳ cell nào. Goodpjw2008 notebook B: cells10/14 (Part1.2/1.4),38/40 (Part3 keys),52/53 (Part4.3 Joint),61/62 (Part5.2 Plain),69 (Part5.7 negatives),73/74 (Part6.2 offset boosting),81 (Part6.5 negatives). Cell74 ghi upstream megayak Apache2.0. Đường train và đường load pretrained/public prediction banks được phân biệt; E20 không tải/dùng các npy/public CSV/banks đó.

Reported source CV .94879/.94991/.95041/.95051 là results của nguồn trên khác folds/feature handling, không local evidence hay dự báo Public. Plain mạnh hơn Joint trong một số source ablations; thêm spline/OHE từng làm giảm AUC. E20 không thêm spline/token/pair/crossed/pooling keys. Đây là reimplementation có đối chứng, không tái tạo nguyên notebook.

Khác biệt có chủ đích: public plain_design/scalers/OHE dùng `full=train+test`; E20 fit riêng trên I/T và không đọc test. Public add_te cell10 dùng ya.mean cho inner complement smoothing/fallback; E20 recompute complement-only prior. Public leading keys dùng floor(x) không epsilon, length*10/100+leading và không xử lý sign âm an toàn; E20 giữ A1 integer epsilon1e-9/E17 tuple(sign,abs-length,prefix), coarse floor(x/10), tenths epsilon1e-6, centsrint. Smoothing20/50 là E20-owned maps; A1 source/maps giữ nguyên. Structural aliases dedup theo source+definition; không gộp độc lập các trường vì tình cờ quan sát cùng identities.

G0/B3 references là own E18 đúng I/J/T/V, A1 own E10/E14 replay. B3 Public0.95047, A1.94979/R18.95037/S2.94681 do user báo. E19 chỉ dùng history/handoff, không retrain. Booster tree input giữ42A1/m20, chỉ đổi baseline GLM; raw correction phải cộng GLM đúng một lần. E20-R luôn .75B3+.25selectedGLM trong logit clip1e-6, không thay member bằng booster.

API verified from installed environment and official documentation:
- https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html
- https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html

G1..G5 dùng sparseCSRfloat64, LBFGS default L2 (sklearn1.9 l1_ratio0), max3000/tol1e-6. G5 min_frequency5 và unknownignore; không dense onehot, không scaling thêm indicators. Native LightGBM4.7 init_score/eval_init_score parity đã kiểm tra bằng E18 synthetic probe.
''';(out/'source_provenance.md').write_text(provenance,encoding='utf8')
    handoff='''# E21 handoff — chưa triển khai

Chỉ bàn giao complete self-generated OOF với aligned IDs/targets/saved fold hashes, complete checkpoint manifests và valid convergence. Nếu E20 dừng ở screening, không có G/GB OOF member mới. Nếu full CV có complementary contribution, lưu selected GLM, GB và fixed E20-R như hypotheses cho nested stacking riêng. Giữ cả negative ablations; không chọn weights trên same evaluation folds rồi gọi confirmatory. B3 vẫn là Public incumbent. E19 X1/R19-A OOF giữ nguyên, không train lại; không dùng borrowed prediction banks. E21 cần protocol mới và authorization riêng, không chạy từ E20.
'''
    handoff+=f"\nActual E20 state: `{s['status']}`. Full OOF complete={result['full_cv_complete']}; analyses complete={result['analyses_complete']}; selected GLM={result['selected_glm']}.\n\nCV summary:\n\n{table('cv_summary.csv')}\n\nPractical gate:\n\n{table('selection_gate.csv')}\n\nBootstrap (conditional on saved predictions; repeated seeds not independent):\n\n{table('bootstrap_intervals.csv')}\n\n"
    if s['status']=='glm_boost_candidate_found':handoff+='Recommendation: separate user-authorized G5-Boost full-data calibration/refit milestone; B3 stays Public incumbent. Preserve G5/GB OOF for E21 diagnostics. Do not execute either step automatically.\n'
    elif result['full_cv_complete']:handoff+='Recommendation: keep B3 incumbent; use complete valid G5/GB OOF in a separately registered E21 if measured contribution/diversity warrants it. No new recipes or submission in E20.\n'
    else:handoff+='Recommendation: finish pending E20 stages before treating G5/GB as complete E21 members.\n'
    (out/'experiment21_handoff.md').write_text(handoff,encoding='utf8')
    text=f'''# Experiment20 — {s['status']}

## 1. Objective and scope

Plain expanded per-value/digit/magnitude TE GLM vs Joint OHE, matched G0–G5. B3 Public incumbent0.95047 do user báo. Không dự báo Public gain từ CV. Reuse E18/A1 references; không retrain E19.

## 2. Registry and contrasts

24 exact original identities +36 six-source digit/magnitude definitions; actual registry count được đọc từ feature_registry.csv, không hardcode matrixwidth. TE CF5seed731, complement-only priors, smoothing20/50 scope-separated. G1raw/m20/C.3; G2raw/m50/C.3; G3log1p3cols/m50/C.3; G4sameG3/C.01; G5sameG4+train-only sparse numerical/key OHEmin5. G5−G4 isolates indicators, G4−G3 isolates regularization. Tree booster chỉ exact42A1/m20.

## 3. G0–G5 screening and negative ablations

{table('screening_results.csv')}

Chỉ converged arms được chọn. Highest AUC, difference<1e-4 ưu tiên simpler G1/G2/G3/G4/G5, rồi memory/time. Không chọn theo AP. Nonconverged fit là inconclusive, không kết luận khoa học âm từ AUC đó. Selected recipe: {result['selected_glm']}. Selection/hash ở selected_glm.json/selected_glm_manifest.json khi screening hoàn tất.

{table('glm_convergence.csv')}

{table('sparse_design_diagnostics.csv')}

## 4. GLM-initialized pilot

{table('booster_screening.csv')}

Eligibility: selected valid GLM>G0. Promote nếu convergedGB>B3 OR fixedE20-R>B3 trên heldJ, không thay E20-R bằng blendedbooster. expit(GLM+rawcorrection), in-sample GLM logits chỉI/T; J/Vheld-out. InnerES200/cap6000; outerfixedmatchingrounds. Giữ nguyên depth2/leaves4/LR.05/CPU2 cùng B3 frozen parameters.

## 5. Conditional repeated CV

Full complete={result['full_cv_complete']}, seeds={result['completed_seeds']}. Nếu thiếu scope, không tạo complete-looking OOF hoặc bịa metrics.

{table('cv_summary.csv')}

{table('paired_deltas.csv')}

## 6. Scientific gate and ensemble

{table('selection_gate.csv')}

{table('ensemble_results.csv')}

Strict mỗi seed meanΔvsB3≥.0005,≥2positivefolds,worst≥−.001,validmethod/convergence. Weak fixedensemble policy meanΔ>0 mỗi seed,≥2positivefolds,worst≥−.001,exploratoryonly. Decision={json.dumps(result['decision'],ensure_ascii=False)}.

## 7. Diversity and uncertainty

{table('model_diversity.csv')}

{table('bootstrap_intervals.csv')}

Pre-registered bootstrap finalistsGB/E20-R,1000paired fold×targetreplicates/seed,RNG200731; same sampledIDweights cho reference/challengers. StandaloneG metrics đầy đủ, không chọn finalist hậu nghiệm theoCI. Repeated seeds dùng cùng labeled dataset, không independentdatasets. Selected-candidate bootstrap không sửa adaptive selection bias; screening dùng lại trong developmentCV. Classconditional score/logit diagnostics và shared200kpositive-negativepairs/fold là diagnostics, AUC vẫn exact sklearn sorting. Không calibration fitting/normalization rescue.

## 8. Resources

```json
{json.dumps(result['resource_usage'],ensure_ascii=False,indent=2)}
```

Pre-fit3GiB/headroom,hard2GiB,combinedRSS3GiB,CPU2,sequential; below-normal workerpriority và independent heartbeat watchdog giữ nguyên conventions. Saved sparse matrix dimensions/nnz/bytes, OHEunique/raregroupcounts và unknown policy trong per-fit preprocessing.json. Không đổi C/minfreq/smoothing vì RAM.

## 9. Reproducibility and actual state

Tests={json.dumps(tests,ensure_ascii=False)}. Actual state={json.dumps(s,ensure_ascii=False)}; physical attempts={result['physical_estimator_attempts']}, successful={result['successful_estimator_fits']}. ProtocolSHA={result['protocol_sha256']}. Preserve all historical files theo input_manifest; no source/model/submission changes E00–E19. Không seed3407, externaldata/banks, Kaggle API hoặc GitHubpush.

## 10. E21 recommendation

Giữ B3 incumbent. Handoff chỉ actual complete valid OOF; nếu screening âm, ghi negative result và chuyển nghiên cứu E21/nguồninformationmới bằng protocol riêng. Nếu positiveweak, giữ exploratorylabel; không tạo submission/fullrefit tự động. Xem experiment21_handoff.md.

{instructions}
'''
    if (out/'memory_recovery_measurements.json').exists():
        text+='\n## Recovery measurements\n\nScientific protocol SHA giữ nguyên; screening/pilot files immutable. Original memory failure và amendment01 được giữ như historical evidence; actual revised full-size probe/stage results ở memory_recovery_measurements.json. Không diễn giải failure cũ là convergence failure. Transient memory là sampled RSS estimate, không exact allocator peak.\n\n'+table('resource_usage_by_stage.csv')+'\n\n'+handoff
        instructions+='\nRecovery measurements: xem `memory_recovery_measurements.json`, `full_matrix_memory_probe.json`, `pending_stage_queue.csv`. Runner đo revised full-size CSR trước stage outer đang pending; không gọi estimator trong probe. Main fit chỉ bắt đầu khi measured headroom và frozen guards cho phép. Không retry tự động sau resource failure.\n'
        (out/'resume_instructions.md').write_text(instructions,encoding='utf8')
    (out/'analysis.md').write_text(text,encoding='utf8');(out/'decision_note.md').write_text(json.dumps(dict(state=s,selected=result['selected_glm'],decision=result['decision'],full_cv_complete=result['full_cv_complete']),ensure_ascii=False,indent=2)+'\n\nB3 incumbent giữ nguyên; chỉ handoff E21, không thực thi.',encoding='utf8')
    plots=figures();notebook=ROOT/'notebooks/20_plain_joint_glm.ipynb';nb=nbformat.read(notebook,as_version=4) if notebook.exists() else nbformat.v4.new_notebook();previous={c.get('id'):c for c in nb.cells};cells=[]
    def add(key,kind,source):
        c=previous.get(key) or (nbformat.v4.new_code_cell() if kind=='code' else nbformat.v4.new_markdown_cell());c.id=key;c.source=source
        if kind=='code':c.outputs=[];c.execution_count=None
        cells.append(c)
    add('title','markdown',f"# Experiment20 — {s['status']}\n\nRun All chỉ đọc saved artifacts, không training/inference.")
    add('setup','code',"from pathlib import Path\nimport sys,json,pandas as pd\nfrom IPython.display import display,Markdown,Image\nROOT=Path.cwd() if (Path.cwd()/'results').exists() else Path.cwd().parent\nOUT=ROOT/'results/evaluations/experiment20_plain_joint_glm'\nassert Path(sys.executable).resolve()==Path(r'D:\\UIT\\.venvs\\ml-gpu\\Scripts\\python.exe').resolve()\ndef show(name):\n    p=OUT/name\n    if not p.exists():print('Pending:',name);return\n    if name.endswith('.csv'):display(pd.read_csv(p))\n    elif name.endswith('.md'):display(Markdown(p.read_text(encoding='utf8')))\n    else:\n        v=json.loads(p.read_text(encoding='utf8'))\n        if name=='frozen_protocol.json':v={k:v[k] for k in v if k not in ['sources','inputs']}\n        display(v)\nprint('Saved artifacts only; no learner calls')")
    titles=['Objectives','Public notebook technical evidence','E17–E19 findings','Current B3 incumbent','Expanded TE registry','Original value encoding','Digit/magnitude keys','G0–G5','Leakage-safe cross-fitting','Sparse GLM design','Convergence policy','Preflight','Screening','Plain GLM comparison','Smoothing ablation','Log1p ablation','Regularization control','Joint one-hot ablation','Selected GLM','GLM-Initialized LightGBM pilot','Full CV if promoted','Fold-wise results','Ensemble contribution','Statistical uncertainty','Resources','Limitations','Decision and E21 handoff']
    files=['run_state.json','source_provenance.md','source_provenance.md','source_provenance.md','feature_registry.csv','feature_registry.csv','feature_registry.csv','glm_arm_registry.csv','frozen_protocol.json','sparse_design_diagnostics.csv','glm_convergence.csv','test_results.json','screening_results.csv','screening_results.csv','screening_results.csv','screening_results.csv','screening_results.csv','screening_results.csv','selected_glm.json','booster_screening.csv','cv_summary.csv','fold_results.csv','ensemble_results.csv','bootstrap_intervals.csv','resource_usage.json','analysis.md','experiment21_handoff.md']
    for i,(title,file) in enumerate(zip(titles,files),1):add(f'h{i}','markdown',f'## {i}. {title}');add(f'c{i}','code',f'show({file!r})')
    add('figures','code','\n'.join(f'display(Image(filename=str(OUT/{p!r})))' for p in plots) or "print('Pending: no measured figures yet.')");nb.cells=cells;nb.metadata.kernelspec=dict(name='python3',display_name='Python (ml-gpu)',language='python');nbformat.validate(nb)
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
    files=[p for p in out.rglob('*') if p.is_file() and p.name not in ['runner.lock','artifact_manifest.json']]+[notebook]+[ROOT/n for n in SOURCES];save_json(out/'artifact_manifest.json',{str(p.relative_to(ROOT)):sha256(p) for p in files});print('Notebook20 executed',count,'code cells; state',s['status'],'historical unchanged',len(before),flush=True)
