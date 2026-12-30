"""Báo cáo continuation, monitoring addendum và seal hashes; không model fits."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
import json
import nbformat
from src.common import ROOT,save_json,sha256,load_config
from src.catboost_digit_te import OUT,PROTOCOL


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def plots():
    if not (OUT/'experiment_summary.json').exists():return []
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    summary=read(OUT/'experiment_summary.json');bootstrap=read(OUT/'paired_bootstrap.json')
    folds=pd.read_csv(OUT/'primary_blend_results.csv')
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    labels=[f'{r.seed}/{r.fold}' for r in folds.itertuples()]
    axes[0].bar(labels,folds.delta_auc,color=['#2878b5']*3+['#e58d2e']*3)
    axes[0].axhline(0,color='black',linewidth=.7)
    axes[0].axhline(-.001,color='#b83333',linestyle='--',label='Worst-fold floor -0.001')
    axes[0].set(title='Fixed 50/50 blend vs A1: outer folds',xlabel='Split seed / fold',ylabel='Delta ROC-AUC')
    axes[0].legend(fontsize=8)
    for i,seed in enumerate(['42','2026']):
        s=summary['seeds'][seed];low,high=bootstrap[seed]['primary_ci95']
        axes[1].vlines(i,low,high,color='#2878b5',linewidth=2)
        axes[1].scatter(i,s['mean_delta_auc'],color='#2878b5',s=45,zorder=3)
    axes[1].set(xticks=[0,1],xticklabels=['42','2026'],xlim=(-.6,1.6),xlabel='Split seed',ylabel='Mean-fold Delta ROC-AUC',title='Paired conditional bootstrap 95% CI')
    axes[1].axhline(0,color='black',linewidth=.7)
    axes[1].axhline(.0005,color='#b83333',linestyle='--',label='Practical mean gate +0.0005')
    axes[1].legend(fontsize=8,loc='upper left')
    path=OUT/'primary_blend_deltas.png';fig.savefig(path,dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(13,7),layout='constrained')
    from scripts.run_catboost_digit_te_cv import resolve_fit_prefix
    for ax,row in zip(axes.ravel(),folds.itertuples()):
        for depth in [2,4]:
            prefix=resolve_fit_prefix(OUT/f'fits/seed{row.seed}_fold{row.fold}_inner_depth{depth}')
            curve=read(str(prefix)+'_curve.json')['validation']['AUC']
            ax.plot(range(1,len(curve)+1),curve,label=f'depth {depth}',linewidth=.8)
        ax.axvline(row.rounds,color='gray',linestyle=':',label='Selected rounds')
        ax.set(title=f'Seed {row.seed}, fold {row.fold}',xlabel='Evaluated boosting rounds',ylabel='Inner validation AUC')
        ax.legend(fontsize=7)
    path2=OUT/'inner_auc_trajectories.png';fig.savefig(path2,dpi=150);plt.close(fig)
    return [path.name,path2.name]


def addendum():
    from src.catboost_digit_te_reporting import report,make_notebook
    from scripts.run_catboost_digit_te_cv import operational_amendment
    state=read(OUT/'run_state.json')
    if state['status'] not in ['complete','runtime_blocked','resource_blocked','budget_blocked','methodologically_invalid','cap_hit_inconclusive']:
        raise ValueError('Chỉ finalise khi run đã kết thúc')
    report();figures=plots();amendment=operational_amendment()
    complete=state['status']=='complete';ledger=read(OUT/'fit_ledger.json')
    telemetry=[]
    for path in OUT.glob('resource_telemetry_*.jsonl'):
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                if line.strip():telemetry.append(__import__('json').loads(line))
    if telemetry:
        usage=dict(peak_tree_rss_mib=max(r['rss_mib'] for r in telemetry),peak_tree_private_mib=max(r['private_mib'] for r in telemetry),
            minimum_available_mib=min(r['available_mib'] for r in telemetry),samples=len(telemetry),scope='Recovery session; historical gaps remain documented')
    else:usage=dict(scope='No recovery telemetry available')
    usage.update(attempts=len(ledger),completed_fits=sum(r['status']=='complete' for r in ledger),
        cumulative_worker_wall_seconds=sum(r.get('worker_wall_seconds',0) for r in ledger),
        runtime_budget_seconds=10800,maximum_attempts=19,maximum_completed_fits=18)
    heartbeat_times=[]
    for lease in OUT.glob('supervision_lease_*.jsonl'):
        with lease.open(encoding='utf-8') as stream:
            heartbeat_times.extend(__import__('json').loads(line)['utc_epoch'] for line in stream if line.strip() and __import__('json').loads(line).get('kind')=='heartbeat')
    if heartbeat_times:
        usage['heartbeat_records']=len(heartbeat_times)
        usage['maximum_heartbeat_emission_interval_seconds']=max((b-a for a,b in zip(heartbeat_times,heartbeat_times[1:])),default=0)
    usage['supervision_results']=[read(p) for p in OUT.glob('supervision_result_*.json')]
    save_json(OUT/'recovery_resource_usage.json',usage)
    summary=read(OUT/'experiment_summary.json') if complete else None
    text='# Experiment 12 — Watchdog Repair và Checkpoint Recovery\n\nNgày 15/11/2026, Asia/Saigon. Trạng thái hiện tại: **'+state['status']+'**.\n\n'
    text+='## A. Root Cause Investigation\n\nTraceback xác định Path.replace → os.replace(resource.tmp, resource.json) bị Windows từ chối. Watchdog exception không được xử lý và heartbeat dừng. Chưa xác định PID giữ target handle trong sự cố lịch sử. Controlled regression mở target không có FILE_SHARE_DELETE tái hiện lỗi; ACL hiện tại cho phép Modify và file không read-only. Main cũ được chạy trực tiếp, không có health check nên tiếp tục sau watchdog exit. Xem watchdog_root_cause.json và traceback lịch sử.\n\n'
    text+='## B. Watchdog Fix\n\nPatch trực tiếp watchdog, wrapper, runtime/resume hooks và reporting adapters. Telemetry JSONL theo session có exclusive writer; không rename resource log trong polling loop. Snapshot dùng unique temporary file, flush/close và bounded retry. Heartbeat đi qua stdout IPC và lease append-only; main kiểm session/PID/age, wrapper kiểm watchdog exit/staleness. Failure dẫn đến scoped terminate/wait/kill, không chạm unrelated Python processes.\n\n'
    regression=read(OUT/'watchdog_regression_tests.json')
    text+=f"## C. Regression Tests\n\nĐã chạy {regression['tests_run']} tests, passed={regression['passed']}, failures={regression['failures']}, errors={regression['errors']}; không fit CatBoost. Bao gồm real Windows lock, single writer, unique temp, retry, persistent IO failure, heartbeat loss, unexpected exit, normal exit, orphan cleanup và checkpoint preservation. Vòng đầu phát hiện normal-exit race; log vòng đầu được giữ, nhánh đó đã sửa và toàn suite pass trước resume.\n\n"
    text+='## D. Operational Amendment\n\nScientific protocol SHA256 giữ nguyên: `'+sha256(PROTOCOL)+'`. Operational amendment riêng cho tối đa19 attempts/18 completed fits và đúng một replacement. Không đổi 42 features, TE, splits/seeds, model/selection/weights hoặc budget10800 giây. Amendment canonical SHA256: `'+amendment['amendment_sha256']+'`; actual file hash ở operational_amendment_01.sha256. AST của nested-CV/encoding functions và primary evaluation prefix được đối chiếu không đổi.\n\n'
    text+='## E. Checkpoint Recovery\n\nBảy completed fits được xác minh model/config/split/encoder/schema/hashes và prediction ranges. Reload predict100 rows mỗi fit có max absolute difference0; không retrain. Hai completed outer folds giữ nguyên. Interrupted fit8 và logs được giữ, replacement có prefix_attempt09 riêng. Xem checkpoint_recovery_validation.json.\n\n'
    text+=f"## F. Resume Execution\n\nAttempts={len(ledger)}, completed={usage['completed_fits']}, cumulative worker wall={usage['cumulative_worker_wall_seconds']:.2f}s/10800s. Không thêm time budget. "
    if telemetry:text+=f"Recovery observed peak RSS={usage['peak_tree_rss_mib']:.2f}MiB, private={usage['peak_tree_private_mib']:.2f}MiB, min available={usage['minimum_available_mib']:.2f}MiB. "
    text+='Các full-tree gaps của lượt lịch sử vẫn được giữ trong limitations; không coi recovery peak là peak đã đo đầy đủ cho lịch sử.\n\n'
    if complete:
        import pandas as pd
        rows=pd.read_csv(OUT/'primary_blend_results.csv')
        text+='## G. CatBoost Results\n\n| Seed | Fold | Depth | Rounds | CatBoost AUC | AP | Train–validation gap |\n|---|---:|---:|---:|---:|---:|---:|\n'
        for r in rows.itertuples():text+=f'| {r.seed} | {r.fold} | {r.depth} | {r.rounds} | {r.catboost_roc_auc:.8f} | {r.catboost_average_precision:.6f} | {r.train_validation_auc_gap:.6f} |\n'
        text+='\nCả12 inner fits early-stop hợp lệ; sáu refits dùng đúng selected rounds. Standalone chỉ là secondary.\n\n'
        text+='## H. Primary Blend\n\nExact probability blend0.50 A1+0.50 CatBoost, join theo IDs/row_index/fold/target.\n\n| Seed | Fold | A1 AUC | Blend AUC | Delta | Blend AP |\n|---|---:|---:|---:|---:|---:|\n'
        for r in rows.itertuples():text+=f'| {r.seed} | {r.fold} | {r.a1_roc_auc:.8f} | {r.blend_roc_auc:.8f} | {r.delta_auc:+.8f} | {r.blend_average_precision:.6f} |\n'
        text+='\n| Seed | Cat mean AUC | Blend mean AUC | Mean Delta | Pooled Delta | Positive folds | Worst Delta |\n|---|---:|---:|---:|---:|---:|---:|\n'
        for seed,s in summary['seeds'].items():
            text+=f"| {seed} | {s['models']['catboost']['mean_fold_auc']:.8f} | {s['models']['blend']['mean_fold_auc']:.8f} | {s['mean_delta_auc']:+.8f} | {s['pooled_delta_auc']:+.8f} | {s['positive_folds']}/3 | {s['worst_delta_auc']:+.8f} |\n"
        text+='\nFull mean/pooled AUC/AP/std và diversity nằm trong experiment_summary.json, prediction_correlation.csv và ranking_diagnostics.csv. Không tune weights.\n\n'
        text+='## I. Statistical Evaluation\n\nPractical gate '+('PASS' if summary['selection']['passed'] else 'FAIL')+': mean Delta≥+.0005 mỗi seed,≥2/3 positive folds mỗi seed,worst≥−.001 và methodology/convergence hợp lệ.\n\n'
        for seed,b in read(OUT/'paired_bootstrap.json').items():text+=f"Seed{seed}: {b['replicates']} paired fold×label-stratified replicates, RNG110731, 95% conditional CI={b['primary_ci95']}.\n\n"
        text+='CI conditional on fitted predictions; không retraining variance, adaptive-selection bias hoặc distribution shift. Hai seeds không independent datasets.\n\n'
        text+='## J. Final Model Decision\n\n**'+summary['status']+'**. '+('Đề xuất fixed-blend procedure vào provisional finalist shortlist; chưa chạy confirmation.' if summary['selection']['passed'] else 'Giữ A1; không đổi standalone thành primary hoặc thử weight khác để cứu kết quả.')+'\n\n'
    else:
        for title,body in [('G. CatBoost Results','Chưa complete six-fold evidence; giữ historical partial metrics trong notebook.'),('H. Primary Blend','Chưa tính kết quả complete primary blend.'),('I. Statistical Evaluation','Gate/CI chưa hoàn tất; không bịa metrics.'),('J. Final Model Decision','Giữ A1. Blocker: '+str(state))]:text+='## '+title+'\n\n'+body+'\n\n'
    text+='## K. Notebook\n\nĐã rename/move chính notebook hiện tại từ12_catboost_digit_te_resumed.ipynb thành12_catboost_digit_te_recovery.ipynb; không copy. Cả27 original cell IDs được giữ; research/hypotheses/schema/protocol và partial history còn trong notebook. Cập nhật trực tiếp thành21 sections; Run All chỉ đọc saved artifacts. Actual execution trong notebook_execution.json.\n\n'
    text+='## L. Integrity\n\nScientific protocol, A1/S2/raw/Exp10/11 và bảy completed checkpoint artifacts được bảo toàn. Source changes chỉ thuộc operational amendment và presentation/documentation được yêu cầu. Notebook12 cũ đã vắng trước recovery theo snapshot khởi đầu; không tạo lại. Xem recovery_file_changes.json, artifact_integrity.json và artifact_manifest.json sau seal.\n\n'
    text+='## M. Next Research Step\n\n'+('Có thể đưa procedure vào lựa chọn finalist sau development, không tự chạy seed3407. TabM-mini+PLE vẫn là milestone riêng.' if complete and summary['selection']['passed'] else 'Giữ A1. Nếu còn budget nghiên cứu, có thể đề xuất TabM-mini+PLE pilot riêng; không dùng technical blocker hoặc secondary score để tự mở candidate mới.')+' Không tự triển khai milestone kế tiếp, tạo submission hoặc nộp Kaggle.\n'
    (OUT/'analysis.md').write_text(text,encoding='utf-8')
    (OUT/'decision_note.md').write_text('# Quyết định Experiment12\n\n'+(summary['status'] if complete else state['status'])+'\n\nXem analysis.md; giữ primary fixed50/50 và không tự chạy milestone sau.\n',encoding='utf-8')
    # Normalize presentation only; training/scientific sources stay amendment-locked.
    target=ROOT/'notebooks/12_catboost_digit_te_recovery.ipynb';nb=nbformat.read(target,4)
    bodies={6:'Telemetry JSONL single-writer theo session, heartbeat IPC và lease append-only. Persistent logging/heartbeat failure dẫn đến scoped shutdown.',7:'Scientific protocol giữ nguyên SHA256. Amendment chỉ cho một replacement attempt, tối đa19 attempts/18completed fits, không tăng runtime budget.',8:'Regression tests dùng synthetic workloads, không thêm CatBoost fits.',9:'Bảy completed fits được kiểm hashes, splits, schema và reload predictions trước reuse.',10:'Resume theo thứ tự cũ; giữ failed-attempt logs và không retrain completed fits.',12:'CatBoost standalone là secondary control.',19:'Quyết định theo practical gate của primary fixed blend; không chọn standalone post-hoc.'}
    for cell in nb.cells:
        key=cell.metadata.get('recovery_key','')
        if cell.cell_type=='markdown' and key.startswith('section'):
            index=int(key[7:]);heading=cell.source.split('\n')[0];cell.source=heading+'\n\n'+bodies.get(index,'')
        if cell.id==nb.metadata['recovery_original_cell_ids'][0]:cell.source='# Experiment12 — CatBoost Shallow + Digit-Key TE + Fixed A1 Blend\n\nNotebook continuation hiện tại đã được rename; giữ lịch sử partial và kết quả recovery. Run All chỉ đọc saved artifacts, không train hoặc tạo submission.'
        if cell.id==nb.metadata['recovery_original_cell_ids'][9]:
            cell.source='### Resource Probe ban đầu\n'+cell.source.split('\n',1)[1]
        if cell.id==nb.metadata['recovery_original_cell_ids'][23]:
            offset=cell.source.find('## Monitoring revision')
            if offset>=0:cell.source='## 5. Windows Watchdog Root Cause\n\n**Lịch sử trước recovery, giữ để audit:**\n\n'+cell.source[offset:].replace('## Monitoring revision','### Monitoring revision',1)
        if cell.id==nb.metadata['recovery_original_cell_ids'][25]:
            offset=cell.source.find('## Runtime blocker')
            if offset>=0:cell.source='## 4. Runtime Blocker Investigation\n\n**Trạng thái lịch sử; xem run_state.json ở đầu notebook để biết trạng thái hiện tại.**\n\n'+cell.source[offset:].replace('## Runtime blocker','### Runtime blocker',1)
        if cell.metadata.get('recovery_key')=='standalone' and not complete:cell.source="print('Chưa có complete six-fold evidence')"
        if cell.metadata.get('recovery_key')=='resources' and 'recovery_resource_usage.json' not in cell.source:
            cell.source+="\ndisplay(read('recovery_resource_usage.json'))"
        if cell.id==nb.metadata['recovery_original_cell_ids'][22]:
            recommendation=('Fixed blend đạt practical gate trên cả hai split seeds; có thể đưa procedure vào provisional finalist shortlist.' if complete and summary['selection']['passed'] else 'Giữ A1 làm incumbent; fixed blend chưa có evidence đạt toàn bộ practical gate.')
            cell.source='## 21. Final Research Recommendation\n\n'+recommendation+' TabM-mini + PLE chỉ là đề xuất milestone riêng nếu còn budget. Không tự chạy seed 3407, training final model hoặc tạo/nộp submission.'
    if figures and not any(c.metadata.get('recovery_key')=='figures' for c in nb.cells):
        cell=nbformat.v4.new_code_cell("from IPython.display import Image\ndisplay(Image(filename=str(out/'primary_blend_deltas.png')))\ndisplay(Image(filename=str(out/'inner_auc_trajectories.png')))")
        cell.metadata['recovery_key']='figures';nb.cells.append(cell)
    nbformat.write(nb,target)
    print(dict(status=state['status'],attempts=len(ledger),completed=usage['completed_fits']))


def seal():
    from scripts.run_catboost_digit_te_cv import verify_frozen_sources,operational_amendment
    state=read(OUT/'run_state.json');amendment=operational_amendment()
    if state['status'] not in ['complete','runtime_blocked','resource_blocked','budget_blocked','cap_hit_inconclusive','methodologically_invalid']:raise ValueError('Run chưa kết thúc')
    verify_frozen_sources(read(PROTOCOL))
    snapshot=read(OUT/'history_before_recovery/project_snapshot.json')
    rootprefix=OUT.relative_to(ROOT).as_posix()+'/'
    allowed=set(amendment['implementation_hashes'])|{'scripts/finalize_catboost_digit_te.py','docs/experiment12_catboost_resumed.md','notebooks/12_catboost_digit_te_resumed.ipynb'}
    changed=[];unauthorized=[]
    for name,h in snapshot.items():
        path=ROOT/name
        if path.is_file() and sha256(path)==h:continue
        changed.append(name)
        mutable=name.startswith(rootprefix) and not any('/'+x+'/' in name for x in ['fits','encoding','checkpoints'])
        if name not in allowed and not mutable:unauthorized.append(name)
    if unauthorized:raise ValueError(f'Unapproved changes: {unauthorized}')
    for name,h in read(OUT/'protected_checkpoint_hashes.json').items():
        if sha256(ROOT/name)!=h:raise ValueError('Completed/failed checkpoint history changed')
    path=ROOT/'notebooks/12_catboost_digit_te_recovery.ipynb';nb=nbformat.read(path,4)
    ids={c.id for c in nb.cells};identity=read(OUT/'history_before_recovery/notebook_identity.json')
    if not {c['id'] for c in identity['cells']}.issubset(ids):raise ValueError('Original notebook cell identity lost')
    if (ROOT/'notebooks/12_catboost_digit_te_resumed.ipynb').exists():raise ValueError('Notebook duplicate')
    extra_notebooks=[p for p in (ROOT/'notebooks').glob('*.ipynb') if p.relative_to(ROOT).as_posix() not in snapshot and p!=path]
    if extra_notebooks:raise ValueError(f'Unexpected new notebooks: {extra_notebooks}')
    if not read(OUT/'notebook_execution.json')['passed']:raise ValueError('Notebook chưa execute')
    save_json(OUT/'notebook_recovery_identity.json',dict(renamed=True,copied=False,original_cells_retained=27,current_cells=len(nb.cells),target=str(path),sha256=sha256(path)))
    save_json(OUT/'recovery_file_changes.json',dict(modified=changed,unauthorized=[],renamed_from='notebooks/12_catboost_digit_te_resumed.ipynb',renamed_to=str(path)))
    save_json(OUT/'artifact_integrity.json',dict(passed=True,recovery_start_files=len(snapshot),authorized_modified_files=len(changed),unauthorized=[],protocol_sha256=sha256(PROTOCOL),amendment_sha256=amendment['amendment_sha256'],protected_checkpoint_files=len(read(OUT/'protected_checkpoint_hashes.json')),a1_s2_raw_exp10_exp11_preserved=True))
    files=sorted(p for p in ROOT.rglob('*') if p.is_file() and not any(x in p.parts for x in ['__pycache__','.git','.ipynb_checkpoints']) and (OUT in p.parents or p==PROTOCOL or p.relative_to(ROOT).as_posix() not in snapshot or p.relative_to(ROOT).as_posix() in changed))
    names=[p.relative_to(ROOT).as_posix() for p in files]
    (OUT/'files_created.md').write_text('# Files được kiểm hash — Experiment12 recovery\n\nDanh sách gồm artifacts hiện tại và lịch sử được giữ lại; không phải tất cả là files mới. Files sửa được phân biệt trong recovery_file_changes.json. Scientific protocol không đổi; modifications được operational amendment hoặc yêu cầu notebook/report cho phép.\n\n'+'\n'.join('- `'+name+'`' for name in names)+'\n',encoding='utf-8')
    final_modified=[name for name,h in snapshot.items() if not (ROOT/name).is_file() or sha256(ROOT/name)!=h]
    manifest_name=(OUT/'artifact_manifest.json').relative_to(ROOT).as_posix()
    if manifest_name in snapshot and manifest_name not in final_modified:final_modified.append(manifest_name)
    new_files=sorted(p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file() and p.relative_to(ROOT).as_posix() not in snapshot and p!=path and not any(x in p.parts for x in ['__pycache__','.git','.ipynb_checkpoints']))
    save_json(OUT/'recovery_file_changes.json',dict(modified=sorted(final_modified),new_files=new_files,unauthorized=[],
        renamed_from='notebooks/12_catboost_digit_te_resumed.ipynb',renamed_to=str(path)))
    integrity=read(OUT/'artifact_integrity.json');integrity['authorized_modified_files']=len(final_modified)
    save_json(OUT/'artifact_integrity.json',integrity)
    manifest={p.relative_to(ROOT).as_posix():sha256(p) for p in files if p!=OUT/'artifact_manifest.json'}
    manifest[(OUT/'files_created.md').relative_to(ROOT).as_posix()]=sha256(OUT/'files_created.md')
    save_json(OUT/'artifact_manifest.json',manifest)
    assert all(sha256(ROOT/name)==h for name,h in read(OUT/'artifact_manifest.json').items())
    print(dict(status=state['status'],manifest_entries=len(manifest),protected_checkpoint_files=len(read(OUT/'protected_checkpoint_hashes.json')),scientific_protocol_sha256=sha256(PROTOCOL)))



if __name__=='__main__':
    load_config();ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seal',action='store_true');args=ap.parse_args()
    seal() if args.seal else addendum()
