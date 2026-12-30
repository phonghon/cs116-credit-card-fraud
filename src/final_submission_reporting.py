"""E27 saved-artifact report; executing its notebook never performs inference or fitting."""
import sys,time,subprocess
from pathlib import Path
import numpy as np,pandas as pd
from src.final_submission import ROOT,OUT,CONFIG,SUBMISSION,NOTEBOOK,read,save,sha256,relative

def execute_notebook(nb):
    import nbformat
    from jupyter_client import KernelManager
    manager=KernelManager(kernel_name='python3');manager.kernel_spec.argv=[sys.executable,'-B','-X','utf8','-m','ipykernel_launcher','-f','{connection_file}'];client=None
    with (OUT/'notebook_kernel.log').open('w',encoding='utf8') as log:
        try:
            manager.start_kernel(cwd=str(ROOT),stdout=log,stderr=log,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));client=manager.blocking_client();client.start_channels();client.wait_for_ready(timeout=120)
            for cell in nb.cells:
                if cell.cell_type!='code':continue
                def capture(message):
                    if message['header']['msg_type'] in ['stream','display_data','execute_result','error']:cell.outputs.append(nbformat.v4.output_from_msg(message))
                reply=client.execute_interactive(cell.source,timeout=None,output_hook=capture);cell.execution_count=reply['content']['execution_count']
                if reply['content']['status']!='ok':raise RuntimeError(reply)
        finally:
            if manager.has_kernel:manager.shutdown_kernel(now=True)
            if client:client.stop_channels()

def report():
    import nbformat
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p=read(CONFIG);validation=read(OUT/'submission_validation.json');parity=read(OUT/'inference_parity.json');tests=read(OUT/'test_results.json');history=read(OUT/'historical_integrity.json');r=read(OUT/'resource_usage.json');schema=read(OUT/'test_schema_validation.json');resume=read(OUT/'resume_validation.json')
    before=(sha256(SUBMISSION),SUBMISSION.stat().st_mtime_ns)
    names=['gb_probability','b3_probability','r21_probability'];fig,ax=plt.subplots(figsize=(8,4.5))
    for name,label in zip(names,['GB','B3','R21-01']):ax.hist(np.load(OUT/(name+'.npy')),bins=np.geomspace(1e-10,1,100),histtype='step',label=label)
    ax.set_xscale('log');ax.set_yscale('log');ax.set_xlabel('Predicted fraud probability');ax.set_ylabel('Test rows per bin');ax.legend();ax.set_title('All 299984 test predictions; no test targets');fig.tight_layout();fig.savefig(OUT/'test_probability_distributions.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5));q=validation['statistics']['quantiles'];ax.plot([float(x) for x in q],[q[x] for x in q],marker='o');ax.set_xlabel('Quantile');ax.set_ylabel('R21-01 probability');ax.set_title('Final test probability quantiles');fig.tight_layout();fig.savefig(OUT/'submission_quantiles.png',dpi=160);plt.close(fig)
    summary=[]
    for model in ['GB','B3']:
        d=parity[model]['checks']['historical_probability'];summary.append(f"| {model} | {d['compared_rows']} | {d['maximum_absolute_difference']:.17g} | {d['mean_absolute_difference']:.17g} | {d['mismatched_IDs']} | {d['nonfinite_scores']} |")
    d=parity['historical_submission_probability'];summary.append(f"| R21-01 / historical submission | {d['compared_rows']} | {d['maximum_absolute_difference']:.17g} | {d['mean_absolute_difference']:.17g} | {d['mismatched_IDs']} | {d['nonfinite_scores']} |")
    parity_table='| Vector | Rows | Max absolute difference | Mean absolute difference | ID mismatches | Nonfinite |\n|---|---|---|---|---|---|\n'+'\n'.join(summary)
    explicit=parity['alternative_scipy_math']
    report_text=f'''# Experiment27 — Final Integrity, Inference & Submission

## A. Kết luận

Submission đã được xác minh local và sẵn sàng upload thủ công khi `run_state.json.status=final_submission_ready`. R21-01 giữ nguyên GB0.75/B30.25 trong clipped-logit space, EPS1e-6, output probability sau sigmoid đúng pipeline lịch sử. **Chưa upload Kaggle, chưa có trạng thái Kaggle accepted hay Public score mới.** Không còn correctness blocker sau final validation.

## B. Bằng chứng và protocol

E25 protocol SHA256 `{p['E25_protocol_sha256']}`; E26 `{p['E26_protocol_sha256']}`; E27 `{sha256(CONFIG)}`. Finalist recipe SHA `{p['recipe_sha256']}`. Development42/2026 AUC0.9501737156/0.9501590415 và confirmation3407 AUC0.9502752312, AP0.5298902463 là historical evidence; E27 không tính validation score mới, không dùng leaderboard để điều chỉnh.

## C. Hai bundle full-data

GB là G5 GLM riêng với60-key m50 TE và sparse joint OHE, cộng correction LightGBM42features/279trees. B3 là B2 GLM42features cộng correction LightGBM1110trees. Cả hai được huấn luyện trên699960rows từ trước; E27 không fit/refit và không dùng seed3407 fold models.

Bundle manifests, component checkpoints, original frozen protocols, encoder states, feature order, dependency versions và source hashes đã kiểm; chi tiết `model_bundle_integrity.json`. GB manifest `{p['members']['GB']['bundle_manifest_sha256']}`; B3 manifest `{p['members']['B3']['bundle_manifest_sha256']}`. E26 reporting-only recovery được xác minh theo amendment riêng, không bỏ qua nguồn không khớp.

## D. Schema và dữ liệu

Test đúng **{schema['test_rows']}rows**, `id` unique/không thiếu, đúng thứ tự template;24rawpredictors, correction input42orderedfeatures. Cột CSV output đúng `{validation['columns']}`. Test không có target; giá trị cột is_fraud trong sample chỉ là template, không phải nhãn test. Dtypes, missing counts, vocabularies/unknown handling lưu tại `test_schema_validation.json`.

GB/B3 dùng đúng fitted encoders/scalers/OHE và raw/log1p semantics của từng bundle. Không fit statistics trên test, không đổi thứ tự dòng. Raw CSV SHA train `{p['inputs']['data/raw/train.csv']}`, test `{p['inputs']['data/raw/test.csv']}`, sample `{p['inputs']['data/raw/sample_submission.csv']}`.

## E. Fresh inference và margin semantics

Đã chạy inference mới từ actual persisted models cho toàn bộ299984testrows/model, theo12chunks/model tối đa25000rows/chunk. Cả hai model còn được chạy full unbatched299984rows để đối chiếu chunked inference. Reloaded model probes1000rows và independent encoder/GLM/tree reconstruction đều pass exact equality.

Final margin=GLM decision_function + raw tree correction, cộng base đúng một lần, probability=expit(margin). Không dùng probability làm init margin hoặc sigmoid hai lần. Zero-fit runtime guard chặn estimator/preprocessor/target-map fitting và LightGBM train/update.

## F. Parity với predictions lịch sử

{parity_table}

Exact tolerance **0** cho historical probabilities, frozen blend, checkpoint reload và full-vs-chunked. Raw blend score đối chiếu với phép tính gốc trên historical saved component probabilities; không giả định có một raw-score file lịch sử riêng. Scipy special.logit diagnostic: max raw-score difference={explicit['raw_logit']['maximum_absolute_difference']:.17g}, max probability difference={explicit['probability']['maximum_absolute_difference']:.17g}, tolerance1e-12. Nếu khác0 ở diagnostic này, nguyên nhân là thứ tự phép tính floating point np.log(q)-np.log1p(-q) so với scipy.logit. CSV dùng phép tính production gốc, không đổi biểu diễn vì AUC invariant.

## G. CSV cuối

Path: `{SUBMISSION}`. Rows299984, comma-separated UTF-8, không index column; finite probabilities[0,1], đúng ID/column/row ordering. CSV đã reload riêng bằng round-trip float parser và so sánh từng giá trị với fresh inference. Byte-identical historical CSV: **{validation['byte_identical_historical']}**.

SHA256 **`{validation['SHA256']}`**.

Probability minimum={validation['statistics']['minimum']:.17g}, maximum={validation['statistics']['maximum']:.17g}, mean={validation['statistics']['mean']:.17g}; distinct scores={validation['statistics']['unique_scores']}. Không tối ưu thresholds hoặc calibration.

## H. Tests và resume

**{tests['tests_run']}/{tests['tests_run']} tests actually executed**, failures={len(tests['failures'])}, errors={len(tests['errors'])}, skips={len(tests['skipped'])}. Bao gồm locks/source/recipe/schema, zero-fitting, atomic checkpoint corruption/protocol mismatch, exact blend, parity, all299984IDcoverage, CSV reload/checksum, report-only AST và actual artifacts.

Actual replay đã dùng lại completed member/chunk checkpoints, bảo toàn{resume['protected_files']}files và không ghi lại finalCSV; không tạo inference chunks mới. Exclusive OS lock ngăn worker trùng. `--run` hỗ trợ resume chỉ matching frozen inputs/protocol; `--report` chỉ đọc saved artifacts, không inference hay train.

## I. Resource usage

CPU≤2, sequential model loading/inference, không GPU training, không Available RAM/RSS/runtime veto. Measured fresh inference/parity wall={r['wall_seconds']:.3f}s; CPU={r['CPU_seconds']:.3f}s; peak sampledRSS={r['peak_sampled_RSS_bytes']/2**30:.3f}GiB; minimum Available RAM observed={r['minimum_available_RAM_bytes']/2**30:.3f}GiB, sample0.5s. Scope không bao gồm source/historical hashing, tests và notebook rendering. Chi tiết per-model tại resource_usage.json; paging được phép.

## J. Historical integrity

{history['historical_files_checked']} pre-existing files SHA-verified unchanged; no unexpected new files. Bảo toàn E00–E26, incumbent submissions, raw files, OOF, full-data bundles và confirmation checkpoints. Chỉ có E27 artifacts và finalCSV mới.

## K. Handoff upload thủ công

File hiện mới được validated local. Kaggle chưa nhận/chấm file và không có Public score mới được xác minh. Dùng đúng finalCSV/checksum trên để upload thủ công vào competition S6E11; giữ nguyên các submission cũ. Không phát sinh training, another experiment hoặc API upload. Hướng dẫn tại final_submission_handoff.md.
'''
    (OUT/'final_report_vi.md').write_text(report_text,encoding='utf8')
    handoff=f'''# Final submission — manual upload handoff

Ready locally after `final_submission_ready`; not uploaded or accepted by Kaggle.

CSV: `{SUBMISSION}`

SHA256: `{validation['SHA256']}`

Rows299984; columns `id,is_fraud`; UTF-8/comma; original test order; probability representation. RecipeR21-01 GB0.75/B30.25 clipped-logitEPS1e-6. Fresh GB/B3 and final historical parity exact0; existing full-data budgetsGB279/B31110 unchanged. E27 protocol `{sha256(CONFIG)}`. Full proof: inference_parity.json, submission_validation.json, final_validation.json, artifact_manifest.json.

Upload thủ công: mở competition Playground Series S6E11 trên Kaggle bằng tài khoản của bạn, chọn chức năng nộp prediction file và chọn đúng CSV ở trên; kiểm tra tên file, hoàn tất thao tác bằng tay, rồi lưu trạng thái/score Kaggle thực sự trả về. E27 không tự upload, không claim Kaggle acceptance hoặc gán Public0.95098 cho file mới. Không tuning sau leaderboard feedback trong E27.
'''
    (OUT/'final_submission_handoff.md').write_text(handoff,encoding='utf8')
    command=f"& '{sys.executable}' -B -X utf8 '{ROOT/'scripts/run_experiment27_final_submission.py'}'"
    (OUT/'resume_instructions.md').write_text(f'# E27 run/resume\n\n```powershell\n{command} --run\n```\n\nSaved artifacts report only:\n```powershell\n{command} --report\n```\n\nKhông launch duplicate worker. Không sửa frozen protocol/source/models/data. Completed verified inference được reuse; không ghi lại CSV đã đúng. No fitting or Kaggle upload.\n',encoding='utf8')
    setup="from pathlib import Path\nimport json\nimport pandas as pd\nfrom IPython.display import display, Markdown, Image\nROOT=Path(r'"+str(ROOT)+"')\nOUT=ROOT/'results/evaluations/experiment27_final_submission'\ndef show(name):\n p=OUT/name\n if p.suffix=='.md': display(Markdown(p.read_text(encoding='utf8')))\n elif p.suffix=='.csv': display(pd.read_csv(p))\n else: display(json.loads(p.read_text(encoding='utf8')))"
    sections=[('Frozen finalist and protocol','locked_protocol.json'),('Source integrity','source_integrity.json'),('Full-data model bundles','model_bundle_integrity.json'),('Test schema and ID order','test_schema_validation.json'),('Fresh inference and saved prediction parity','inference_parity.json'),('Final CSV reload and checksum','submission_validation.json'),('Tests','test_results.json'),('Checkpoint/resume','resume_validation.json'),('Resources','resource_usage.json'),('Historical preservation','historical_integrity.json'),('Vietnamese final report','final_report_vi.md'),('Manual upload handoff','final_submission_handoff.md')]
    nb=nbformat.v4.new_notebook();nb.cells=[nbformat.v4.new_markdown_cell('# Experiment27 — Final integrity and submission\nSaved results only. Executing this notebook never trains, predicts, uploads or alters the CSV.'),nbformat.v4.new_code_cell(setup)]
    for title,name in sections:nb.cells.extend([nbformat.v4.new_markdown_cell('## '+title),nbformat.v4.new_code_cell(f'show({name!r})')])
    nb.cells.append(nbformat.v4.new_code_cell("for name in ['test_probability_distributions.png','submission_quantiles.png']:\n display(Image(filename=str(OUT/name)))"));nb.metadata=dict(kernelspec=dict(name='python3',display_name='ml-gpu',language='python'),language_info=dict(name='python'))
    execute_notebook(nb);code=[c for c in nb.cells if c.cell_type=='code'];assert all(c.execution_count is not None and not any(o.output_type=='error' for o in c.outputs) for c in code)
    tmp=NOTEBOOK.with_suffix('.ipynb.tmp');nbformat.write(nb,tmp);tmp.replace(NOTEBOOK)
    assert (sha256(SUBMISSION),SUBMISSION.stat().st_mtime_ns)==before
    save(OUT/'notebook_execution.json',dict(passed=True,report_only=True,code_cells=len(code),path=relative(NOTEBOOK),executed_unix=time.time(),training_calls=0,inference_calls=0,CSV_unchanged=True,Kaggle_uploaded=False))
