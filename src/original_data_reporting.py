"""E24 truthful saved-artifact reports and report-only notebook."""
import json,sys,subprocess,time
from pathlib import Path
import pandas as pd
from src.common import ROOT,sha256
from src.original_data_audit import OUT,read,save,csv_save

SECTIONS=[('Research motivation','research_motivation.md'),('Current incumbent','incumbent_recipe_verification.json'),('E22/E23 conclusions','prior_conclusions.json'),('Source discovery','search_observations.json'),('Competition Rules','official_rules_audit.md'),('Provenance evidence','provenance_evidence.md'),('License verification','license_audit.md'),('Candidate source table','source_candidates.csv'),('Source schema comparison','source_competition_mapping.json'),('Exact duplicate audit','duplicate_analysis.csv'),('Label conflicts','label_conflicts.csv'),('Raw numerical quantization','quantization_report.csv'),('Train/test shift','train_test_shift.csv'),('Adversarial validation','adversarial_validation.json'),('Source overlap assessment','conditional_stage_status.json'),('Leakage prevention','leakage_risk_assessment.md'),('Audit GO/NO-GO','audit_decision.json'),('Conditional feature hypothesis','conditional_stage_status.json'),('Feature specification eligibility','conditional_stage_status.json'),('Matched GB baseline and parity','existing_GB_prediction_parity.json'),('Conditional screening','conditional_stage_status.json'),('Conditional repeated CV','conditional_stage_status.json'),('R24 ensembles','conditional_stage_status.json'),('Bootstrap uncertainty','conditional_stage_status.json'),('Runtime/RAM/disk','resource_usage.json'),('Reproducibility and tests','reproducibility.json'),('Final decision and A–N report','final_report_vi.md'),('E25 handoff','experiment25_handoff.md')]

def notebook():
    import nbformat
    setup="from pathlib import Path\nimport json,pandas as pd\nfrom IPython.display import display,Markdown,Image\nROOT=Path.cwd() if (Path.cwd()/'results').exists() else Path.cwd().parent\nOUT=ROOT/'results/evaluations/experiment24_original_data'\ndef show(name):\n p=OUT/name\n if not p.exists():\n  display(Markdown('Not applicable or not executed; no result fabricated: '+name));return\n if p.suffix=='.csv':display(pd.read_csv(p))\n elif p.suffix=='.md':display(Markdown(p.read_text(encoding='utf8')))\n else:display(json.loads(p.read_text(encoding='utf8')))"
    nb=nbformat.v4.new_notebook();nb.cells=[nbformat.v4.new_markdown_cell('# Experiment24 — Original-data provenance and structural audit\n\nSaved artifacts only. Run All performs no training, network access, acquisition or E25 execution.'),nbformat.v4.new_code_cell(setup)]
    for i,(title,name) in enumerate(SECTIONS,1):nb.cells.extend([nbformat.v4.new_markdown_cell(f'## {i}. {title}'),nbformat.v4.new_code_cell(f'show({name!r})')])
    nb.cells.append(nbformat.v4.new_code_cell("for name in ['quantization_grid.png','train_test_shift.png','domain_validation.png']:\n p=OUT/name\n if p.exists():display(Image(filename=str(p)))"))
    nb.metadata.kernelspec=dict(name='python3',display_name='ml-gpu',language='python');return nb

def execute_notebook(nb):
    import nbformat
    from jupyter_client import KernelManager
    km=KernelManager(kernel_name='python3');km.kernel_spec.argv=[sys.executable,'-B','-X','utf8','-m','ipykernel_launcher','-f','{connection_file}'];client=None;count=0
    with (OUT/'notebook_kernel.log').open('w',encoding='utf8') as log:
        try:
            km.start_kernel(cwd=str(ROOT),stdout=log,stderr=log,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));client=km.blocking_client();client.start_channels();client.wait_for_ready(timeout=120)
            for cell in nb.cells:
                if cell.cell_type!='code':continue
                def capture(msg):
                    if msg['header']['msg_type'] in ('stream','display_data','execute_result','error'):cell.outputs.append(nbformat.v4.output_from_msg(msg))
                reply=client.execute_interactive(cell.source,timeout=120,output_hook=capture);cell.execution_count=reply['content']['execution_count'];count+=1
                if reply['content']['status']!='ok':raise RuntimeError(reply)
        finally:
            if km.has_kernel:km.shutdown_kernel(now=True)
            if client:client.stop_channels()
    assert count==30
    path=ROOT/'notebooks/24_original_data_provenance.ipynb';tmp=path.with_suffix('.ipynb.tmp');nbformat.write(nb,tmp);tmp.replace(path)
    save(OUT/'notebook_execution.json',dict(passed=True,code_cells=count,training_fits=0,report_only=True,notebook=str(path.relative_to(ROOT))))

def markdown_table(frame):
    if frame.empty:return 'Không có nhóm thỏa điều kiện; đây không phải bảng training đã hoàn tất.'
    return '| '+' | '.join(frame.columns)+' |\n|'+'|'.join(['---']*len(frame.columns))+'|\n'+'\n'.join('| '+' | '.join(str(v).replace('|','/') for v in row)+' |' for row in frame.itertuples(index=False,name=None))

def figures():
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    q=pd.read_csv(OUT/'quantization_report.csv');fig,axes=plt.subplots(1,2,figsize=(11,6),sharey=True)
    for ax,domain in zip(axes,['train','test']):
        data=q[q.domain==domain];image=ax.imshow(data[['integer_fraction','tenths_grid_fraction','cents_grid_fraction']],vmin=0,vmax=1,aspect='auto',cmap='viridis');ax.set_yticks(range(len(data)),data.feature);ax.set_xticks(range(3),['Integer','Tenths','Cents']);ax.set_title(domain)
    fig.colorbar(image,ax=axes.tolist(),label='Fraction on exact decimal grid');fig.subplots_adjust(left=.25,right=.9,wspace=.15);fig.savefig(OUT/'quantization_grid.png');plt.close(fig)
    shift=pd.read_csv(OUT/'train_test_shift.csv');fig,axes=plt.subplots(1,2,figsize=(12,7));shift.sort_values('Jensen_Shannon_bits').plot.barh(x='feature',y='Jensen_Shannon_bits',ax=axes[0],legend=False);shift.dropna(subset=['KS_statistic']).sort_values('KS_statistic').plot.barh(x='feature',y='KS_statistic',ax=axes[1],legend=False);axes[0].set_title('Marginal Jensen-Shannon, bits');axes[1].set_title('Numerical KS statistic');fig.tight_layout();fig.savefig(OUT/'train_test_shift.png');plt.close(fig)
    bank=__import__('numpy').load(OUT/'domain_validation_predictions.npz');fpr,tpr,_=roc_curve(bank['domain'],bank['prediction']);imp=pd.read_csv(OUT/'domain_feature_importance.csv').nlargest(12,'gain').sort_values('gain');fig,axes=plt.subplots(1,2,figsize=(12,5));axes[0].plot(fpr,tpr,label=f"Held-out domain AUC {read(OUT/'adversarial_validation.json')['domain_AUC']:.6f}");axes[0].plot([0,1],[0,1],'--');axes[0].set_xlabel('False positive rate');axes[0].set_ylabel('True positive rate');axes[0].legend();imp.plot.barh(x='feature',y='gain',legend=False,ax=axes[1]);axes[1].set_title('Domain classifier gain; not fraud importance');fig.tight_layout();fig.savefig(OUT/'domain_validation.png');plt.close(fig);bank.close()

def generate():
    decision=read(OUT/'audit_decision.json');source=read(OUT/'source_verification.json');domain=read(OUT/'adversarial_validation.json');tests=read(OUT/'test_results.json')
    assert decision['GO'] is False and domain['passed'] and tests['passed']
    duplicate=pd.read_csv(OUT/'duplicate_analysis.csv');conflicts=pd.read_csv(OUT/'label_conflicts.csv');q=pd.read_csv(OUT/'quantization_report.csv');shift=pd.read_csv(OUT/'train_test_shift.csv');inventory=pd.read_csv(OUT/'oof_inventory_verified.csv')
    stages=[read(p) for p in sorted((OUT/'resources').glob('*.json'))]
    import shutil
    resource=dict(scope='Actual structural scan, domain fit and OOF handoff stages; excludes implementation/web-search time and final notebook/hash/report overhead',measured_stage_seconds=sum(r['seconds'] for r in stages),peak_RSS_bytes=max(r['peak_RSS'] for r in stages),minimum_available_RAM_bytes=min(r['minimum_available_RAM'] for r in stages),CPU_seconds=sum(r['CPU_seconds'] for r in stages),CPU_compute_threads=2,GPU_training=False,VRAM_allocated_by_E24=0,minimum_free_RAM_guard=None,paging_allowed=True,sequential=True,domain_training_fits=1,fraud_training_fits=0,disk_free_after_audit=shutil.disk_usage(ROOT).free,owned_artifact_bytes_before_report=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()),stages=[{k:v for k,v in r.items() if k!='samples'} for r in stages])
    save(OUT/'resource_usage.json',resource)
    save(OUT/'prior_conclusions.json',dict(E22=read(ROOT/'results/evaluations/experiment22_shared_digit_cnn/run_state.json'),E23=read(ROOT/'results/evaluations/experiment23_target_first_gpt2/terminal_summary.json'),GPT_complete_outer_OOF_available=False,CNN_complete_outer_OOF_available=True))
    (OUT/'research_motivation.md').write_text('# E24 motivation\n\nH1 source provenance; H2 generator-induced structure; H3 nonredundant source representation; H4 complementarity; H5 leakage/selection. Establish evidence before a source-specific fraud model. Competition-only structure is descriptive and does not prove an external generator or incremental ROC-AUC. Do not force modeling after a negative provenance audit.\n',encoding='utf8')
    save(OUT/'conditional_stage_status.json',dict(status='not_applicable',reason=decision['decision'],source_mapping_and_overlap='Not measured; no verified source acquired, not a claim of zero overlap',feature_specification=None,GB_B24_C24_training='Not run',screening='Not run',full_repeated_CV='Not run',GPT_CNN_retraining=False,R24_A_B='Not evaluated',paired_bootstrap='Not run',source_feature_OOF_available=False))
    save(OUT/'reproducibility.json',dict(audit_protocol_sha256=sha256(OUT/'audit_protocol.json'),tests=tests,GB_prediction_parity=read(OUT/'existing_GB_prediction_parity.json'),split_verification=read(OUT/'split_verification.json'),resume='SQLite transaction checkpoints every25000rows plus memmap flush; stage output checksums skip completed work; domain booster checkpoints every20trees',historical_preservation='historical_input_manifest.json, checked after report; any mismatch fails completion',no_new_packages=True,seed3407_used=False))
    conflicts_count=int(conflicts.contradictory_labels.sum()) if not conflicts.empty else 0
    candidates=pd.read_csv(OUT/'source_candidates.csv')[['kind','owner','title','url','verification_status']]
    numeric=q[q.domain=='train'];schema=read(OUT/'competition_schema.json');missing=sum(r['missing'] for r in schema['column_summary'])
    report=f'''# Experiment24 — báo cáo cuối A–N

**A. Status.** `{decision['final_state']}`. Hoàn tất project/source/rules/license audit, audit toàn bộ699.960 train +299.984 test rows, adversarial validation, kiểm tra OOF và E25 handoff. Không đủ provenance để tải source CSV hoặc chạy source-based fraud model. Fraud fits=0; domain classifier fit=1. Đây là kết quả audit âm hợp lệ, không phải kết luận rằng original dataset không tồn tại.

**B. Source candidates.** Một external dataset candidate xác định được; tổng{len(candidates)} relevant source URLs được deduplicate, dưới budget12. Metadata/documents/public code là nguồn bằng chứng, không phải các original datasets độc lập.

{markdown_table(candidates)}

**C. Provenance.** **Tier {source['tier']}**. Bản Data Description supplied từ [official Data](https://www.kaggle.com/competitions/playground-series-s6e11/data) xác nhận inspiration ở mức title. Chưa có official hyperlink/owner/version hoặc tài liệu generator độc lập nối exact asset với S6E11. Public notebook link candidate không được nâng thành organizer confirmation. Live official Data/Discussion trả JS shell; bounded search và local authorized-access check không bổ sung được exact-source lineage. Không dùng kết quả của competition khác.

**D. Rules/license.** [Candidate metadata API](https://www.kaggle.com/api/v1/datasets/view/uditjain13/credit-card-fraud-detection-2026) xác nhận asset `uditjain13/credit-card-fraud-detection-2026`, id11219727/version5, CC0, cập nhật16/07/2026. Metadata author mô tả20.000 transactions/26columns/339frauds, synthetic NumPy; chưa đọc raw CSV/gen.py để independently verify. [S6E11 Rules](https://www.kaggle.com/competitions/playground-series-s6e11/rules) được đọc từ bản supplied copy cached: external data/models được phép có điều kiện access/cost/license/sharing/reproducibility; không xác minh current official revision. CC0 không chứng minh generator lineage. Không sử dụng external supervised labels/predictions/weights.

**E. Competition-only structural audit.** Dùng đủ24 predictors, bỏ id/target khỏi key và domain model. Numeric equality dùng Decimal canonical, không round float; hash matches được đối chiếu full signature để tránh collision. Raw lexical precision được phân tích riêng, kể cả category None. Tổng missing feature cells train+test={missing}.

{markdown_table(duplicate)}

Có **{conflicts_count} contradictory-label duplicate groups**; toàn bộ duplicate train groups, sizes, fraud counts/rates lưu `label_conflicts.csv`. Những nhãn này chỉ dùng diagnostic, không tạo supervised lookup. Quantization report có{len(q)} rows (13numerical×2domains), raw/canonical support, decimal precision, integer/tenths/cents fractions và frequency concentration. E10–E20 đã khai thác digit/exact/multiscale/joint TE; đây không được báo cáo như feature mới.

Train/test shift: maximum numeric KS **{shift.KS_statistic.max():.8f}**; maximum marginal JS **{shift.Jensen_Shannon_bits.max():.8f} bits**. Histogram numeric dùng train-derived deciles; categorical dùng support đầy đủ. Xem `train_test_shift.csv` để biết ranges, out-of-range/novel categories, missingness và effect sizes.

Adversarial validation ROC-AUC **{domain['domain_AUC']:.8f}**, domain0=train features, domain1=test features; **{domain['training_rows']:,} training / {domain['validation_rows']:,} held-out** rows, không downsampling. Fixed LightGBM100trees/depth3/leaves7/CPU2, no tuning/early stopping. Categorical support fit riêng trên domain-training indices. Không dùng fraud labels, id hoặc test targets. Domain AUC không chứng minh target/concept shift; AUC gần0.5 cũng không chứng minh hai joint distributions giống hệt.

**F. Original-data relationship.** Candidate metadata xác nhận nội dung self-description/version/license, không xác nhận nguồn sinh S6E11. Source mapping, exact/near overlap, source correlations/domain separability chưa đo vì acquisition không qua provenance gate. Không báo overlap=0 hoặc giả equivalence của units/category encodings. `source_competition_mapping.json` ghi rõ not performed. Version4 từng sửa auth_method None thành No Authentication, nên không tự normalize để tạo match.

**G. Leakage prevention.** Không tải source labels, exact-label lookup, near-label transfer hoặc external prediction banks. Domain feature builder chỉ nhận24 features; validation-only category trở thành unknown, không fit lại vocabulary. Fraud labels trong conflict diagnostics không vào feature generation. Giữ nguyên saved nested splits và các historical models. Nếu nguồn được xác minh sau này, cần train-only source-compatibility/cross-fitting trước bất kỳ J/V fraud scoring nào; E24 hiện không thực hiện bước đó.

**H. GO/NO-GO.** `{decision['decision']}`, **NO-GO** cho source-specific fraud experiment. TierA/B exact-asset/version requirement chưa đạt; không chọn arbitrary related fraud data để né kết quả âm. `audit_decision.json` được ghi trước mọi conditional supervised fraud fit; thực tế không có fit nào được cấp phép.

**I. Conditional experiment.** Không thực hiện B24/C24, source-derived feature, J screening hoặc full repeated CV. Không có Δfraud AUC/AP mới và không có E24 OOF. Existing GB/B3 OOF được đối chiếu saved fold checkpoint predictions (parity≤1e−12), không refit và không dùng outer-trained GB để làm J baseline. Frozen G5 initialization và historical GB correction không thay đổi.

**J. Ensemble.** Không đánh giá R24-A/B; không có complete C24 OOF để blend. R21-01 giữ nguyên75%GB+25%B3 clipped logits EPS1e−6. Không dùng Public leaderboard để chọn feature/weights. E25 registry có **{len(inventory)} complete seed-specific source OOF banks** đã verify SHA/IDs/targets/folds/finite scores; R21 là deterministic recipe từ GB/B3, không phải một GPT hoặc E24 bank mới.

**K. Uncertainty.** Không có paired bootstrap hoặc CI của source-derived gain. Unit tests kiểm fixed blend formula và fold×target resampling, không được trình bày như bootstrap kết quả thật. E21/E22 saved uncertainty/selection caveats còn hiệu lực; repeated seeds dùng cùng dataset và conditional CI không sửa adaptive selection.

**L. Resources.** Tổng measured structural/domain/OOF stages **{resource['measured_stage_seconds']:.3f}s**, CPU time **{resource['CPU_seconds']:.3f}s**. Scope không gồm code/research/web và final reporting/hash overhead. Peak RSS **{resource['peak_RSS_bytes']/2**30:.3f}GiB**, minimum Available RAM **{resource['minimum_available_RAM_bytes']/2**30:.3f}GiB**; không phải stop thresholds. CPU2, sequential, noGPU/noVRAM training. Disk free sau audit **{resource['disk_free_after_audit']/2**30:.3f}GiB**; owned bytes trước report **{resource['owned_artifact_bytes_before_report']/2**20:.3f}MiB**. Có memmap và SQLite transactional checkpoints; không đổi chất lượng, rows, applications hoặc pagefile để tránh RAM.

**M. Integrity/reproducibility.** **{tests['tests_run']}/{tests['tests_run']} executed E24 tests pass**, 0 failures/errors; actual domain validation và full saved GB/B3 parity là các kiểm tra thật riêng. Unit/synthetic resume checks có simulated interruption sau committed checkpoint, completed-stage skip và booster continuation parity. Raw hashes/splits/packages/code được pin trong `audit_protocol.json` trước domain AUC. Historical manifests được kiểm sau reporting; bất kỳ mismatch nào khiến completion fail. Notebook hiện hữu E24 (một file duy nhất) execute report-only,30codecells; không execute notebooks cũ. Seed3407 untouched, không sửa E00–E23, incumbent models/submissions, không package install, Kaggle submission hoặc GitHub push.

**N. E25 handoff.** `experiment25_handoff.md` và `oof_inventory_verified.csv` liệt kê exact16bank paths: A1/B3/CAT/TAB/X1/G5/GB và E22CNN cho seeds42/2026. R21 incumbent tiếp tục eligible; E22 complete OOF available với cap/small-gain limitations; E23 GPT full OOF unavailable; E24 candidate unavailable. Frozen E21/E22 recipes có thể replay khi nguồn đầy đủ, nhưng không mặc định scientifically promoted. Existing GB/B3/A1 full-data bundles có sẵn; recipe mới dùng CAT/TAB/X1/CNN cần full-data calibration/refit/inference plan riêng. Không tự thực hiện E25.
'''
    (OUT/'final_report_vi.md').write_text(report,encoding='utf8')
    figures();execute_notebook(notebook())
    python=r'D:\UIT\.venvs\ml-gpu\Scripts\python.exe';runner=ROOT/'scripts/run_original_data_audit.py'
    (OUT/'resume_instructions.md').write_text(f"# E24\n\nAudit is complete on the negative provenance branch. Run/resume validates frozen protocol and reuses completed stages; it does not authorize source fraud modeling. No minimum free-RAM threshold, CPU2, sequential.\n\n```powershell\n& '{python}' -B -X utf8 '{runner}' --run\n```\n\nSaved artifacts only, no training/network acquisition:\n```powershell\n& '{python}' -B -X utf8 '{runner}' --report\n```\n\nNotebook: `notebooks/24_original_data_provenance.ipynb`; report and OOF inventory in this directory. Preserve all historical files. E25 not run.\n",encoding='utf8')
    return ['final_report_vi.md','resource_usage.json','notebook_execution.json','conditional_stage_status.json','reproducibility.json','prior_conclusions.json','research_motivation.md','quantization_grid.png','train_test_shift.png','domain_validation.png','resume_instructions.md',str(ROOT/'notebooks/24_original_data_provenance.ipynb')]

def finalize_integrity():
    baseline=read(OUT/'historical_input_manifest.json');changed=[p for p,h in baseline.items() if not (ROOT/p).exists() or sha256(ROOT/p)!=h]
    save(OUT/'artifact_integrity.json',dict(passed=not changed,historical_files_checked=len(baseline),changed=changed,seed3407_used=False));assert not changed,changed
    protocol=read(OUT/'audit_protocol.json');assert sha256(OUT/'audit_protocol.json')==read(OUT/'audit_protocol_manifest.json')['sha256']
    for p,h in protocol['source_sha256'].items():assert sha256(ROOT/p)==h,p
    paths=[p for p in OUT.rglob('*') if p.is_file() and p.name not in ('artifact_manifest.json','runner.lock') and not p.name.endswith(('.tmp','-wal','-shm'))]+[ROOT/p for p in protocol['source_sha256']]+[ROOT/'notebooks/24_original_data_provenance.ipynb']
    manifest={str(p.relative_to(ROOT)):sha256(p) for p in paths};save(OUT/'artifact_manifest.json',manifest)
    assert all(sha256(ROOT/p)==h for p,h in manifest.items())
    print('E24 historical integrity PASS:',len(baseline),'own manifest files:',len(manifest),flush=True)
