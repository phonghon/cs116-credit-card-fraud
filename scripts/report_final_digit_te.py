"""Report/notebook cho Experiment11 đã chạy; không model fitting hoặc confirmation."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
import nbformat as nbf
from src.common import ROOT,load_config,save_json
from scripts import run_cv as cv

OUT=ROOT/'results/evaluations/experiment11'


def build():
    load_config();state=cv.read_json(OUT/'run_state.json')
    if state.get('status')!='complete' or not state.get('submission_ready'):raise ValueError('Candidate chưa complete/ready')
    tests=cv.read_json(OUT/'test_results.json')
    if not tests['passed']:raise ValueError('Tests chưa đạt')
    p=cv.read_json(ROOT/'configs/experiment11_final_digit_te.json');rounds=cv.read_json(OUT/'final_rounds_selection.json')
    metrics=cv.read_json(OUT/'final_training_metrics.json');mapping=cv.read_json(OUT/'inference_mapping_diagnostics.json')
    prediction=cv.read_json(OUT/'prediction_diagnostics.json');reload=cv.read_json(OUT/'model_reload_validation.json');sub=cv.read_json(OUT/'submission_validation.json')
    rows=[cv.read_json(OUT/f'calibration_fold{i}.json') for i in range(1,6)]
    usage=cv.read_json(OUT/'resource_usage.json')
    usage.update(calibration_fitting_seconds=sum(r['training_seconds'] for r in rows),full_model_fitting_seconds=metrics['training_seconds'],model_fits=6,
                 maximum_sampled_rss_mib=max([r['approx_peak_rss_mib'] for r in rows]+[metrics['approx_peak_rss_mib'],mapping['approx_peak_rss_mib']]),
                 maximum_sampled_private_mib=max([r['approx_peak_private_mib'] for r in rows]+[metrics['approx_peak_private_mib'],mapping['approx_peak_private_mib']]),
                 minimum_available_mib=min([r['minimum_available_mib'] for r in rows]+[metrics['minimum_available_mib'],mapping['minimum_available_mib']]),confirmation_model_fits=0)
    save_json(OUT/'resource_usage.json',usage)
    importance=pd.read_csv(OUT/'feature_importance.csv');groups=importance.groupby('group').gain.agg(['sum','mean','count']);groups['fraction_total_gain']=groups['sum']/groups['sum'].sum()
    groups.to_csv(OUT/'feature_group_importance.csv')
    # One saved scientific figure; calibration AUC không dùng selection/winner claims.
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,3.5));ax.bar([r['fold'] for r in rows],[r['best_iteration'] for r in rows],color='#2563eb')
    ax.axhline(rounds['final_rounds'],color='#dc2626',linestyle='--',label=f"Median={rounds['final_rounds']}")
    ax.set(xlabel='Calibration fold',ylabel='Best iteration',xticks=[1,2,3,4,5]);ax.legend();fig.tight_layout();fig.savefig(OUT/'calibration_rounds.png',dpi=140);plt.close(fig)
    text='# Experiment11 — Full-data Digit-TE candidate\n\n**Candidate đã tạo và verified reload/inference; chưa submit Kaggle, chưa chạy confirmation.**\n\n'
    text+='## A. Preflight\n\nExp10 improvement_candidate có OOF/schema/parameters hợp lệ. Encoder và phase preprocessing reuse nguyên implementation/hash. S2 model/submission và Stage1–Exp10/research artifacts được kiểm preservation.\n\n'
    text+='## B. Locked protocol\n\n42features=24originals+18TE,sixsource columns và exact rules củaExp10 không đổi. Keysint64,TEfloat64,m20,CF Stratified5Fold seed731,complement-only count/sum/prior; unseen=fit prior. S2 parameters vàlearnerseed42 giữ nguyên. Calibration5Fold seed42 cap6000/patience200; finalrounds=median5 bestiterations không scaling. Reload rtol/atol1e-12 khóa trước. CPU2,sequential,guards1536/1024MiB,RSS2GiB vàactivebudget45min.\n\n'
    text+='## C. Calibration — không independent evaluation\n\n| Fold | AUC | AP | Best iteration | Cap limited | Fit seconds |\n|---|---:|---:|---:|---|---:|\n'
    for r in rows:text+=f"| {r['fold']} | {r['roc_auc']:.8f} | {r['average_precision']:.8f} | {r['best_iteration']} | {r['cap_limited']} | {r['training_seconds']:.2f} |\n"
    text+=f"\nChọn median **{rounds['final_rounds']} rounds** từ{rounds['best_iterations']}; không dùng2249 củaS2 hoặc nhân tỷ lệ data. Cả5 folds early-stop trước cap. Các scores được dùng để chọn rounds, không bằng chứng mới A1 generalize tốt hơnS2; Exp10 paired OOF vẫn là development evidence.\n\n"
    text+=f"## D. Final model\n\nFit{metrics['rows']} rows×{metrics['features']} features,{metrics['final_rounds']} trees,CPU2. Fitting{metrics['training_seconds']:.2f}s; sampled pipeline RSS{metrics['approx_peak_rss_mib']:.2f}MiB,private{metrics['approx_peak_private_mib']:.2f}MiB,minavailable{metrics['minimum_available_mib']:.2f}MiB trong full-encoding/model phase. Parameters đầy đủ ởfinal_training_config.json.\n\n"
    text+=f"## E. Inference mapping và shift\n\nFull labelled prior={mapping['full_training_prior']:.15f}. Final training rows dùng5-way CF,complements559968 rows; inference map699960 rows,25% lớn hơn. Helper có transient full-map inference probe, không dùng probe để train. Persistent RiskMapping fit sau model training và serialize riêng cùngschema/metadata; original/TE order không đổi. Không train model trên full-map training encodings. Counts/shrinkage có thể khác giữaCFtraining vàtest inference, không dùng diagnostic để sửa method.\n\n| Source/key | Test unseen rows | Ratio | TE mean | TE std |\n|---|---:|---:|---:|---:|\n"
    for d in mapping['test_features']:text+=f"| {d['source_column']} / {d['key_type']} | {d['unseen_encoded_rows']} | {d['unseen_encoded_ratio']:.5%} | {d['te_mean']:.8f} | {d['te_std']:.8f} |\n"
    text+='\nUnknown categorical test counts: '+str(mapping['unknown_test_categories'])+'.\n\n'
    for group,r in groups.iterrows():text+=f"Group {group}: gain sum{r['sum']:.3f},mean-per-feature{r['mean']:.3f},fraction{r['fraction_total_gain']:.3%}.\n\n"
    text+='## F. Candidate\n\nPath: `'+sub['path']+'`; rows'+str(sub['rows'])+'; all schema/ID/order/range/finite/nonconstant checks passed; SHA256 `'+sub['sha256']+'`. Không overwrite S2 submission, không upload.\n\n'
    text+='### Prediction distributions (diagnostic only)\n\n| Population | Mean | Median | Std | Min | p99 | Max |\n|---|---:|---:|---:|---:|---:|---:|\n'
    for name,d in [('A1 test',prediction['test'])]+[(f'Exp10 OOF seed{seed}',v) for seed,v in prediction['Experiment10_oof'].items()]:
        text+=f"| {name} | {d['mean']:.8f} | {d['median']:.8f} | {d['std']:.8f} | {d['quantiles']['min']:.8g} | {d['quantiles']['p99']:.8f} | {d['quantiles']['max']:.8f} |\n"
    text+='\nKhông suy từ distributions ra PublicScore hoặc tự chỉnh model/threshold.\n\n'
    text+=f"## G. Reproducibility\n\nModel/encoder được serialize riêng, xóa fitted objects trước reload, reconstruct42 test features vàpredict first1000 rows. Max absolute difference={reload['maximum_absolute_difference']:.3g}, tolerance{reload['tolerance']}. Model/schema/encoder/candidate checksums được kiểm. {tests['tests_run']} tests passed,{tests['skipped']} skipped.\n\n"
    text+='PowerShell từproject root:\n\n```powershell\n& \'D:\\UIT\\.venvs\\ml-gpu\\Scripts\\python.exe\' scripts/train_final_digit_te.py --validate-only\n```\n\n'
    text+='## H. Confirmation preparation\n\nDraft JSON/Markdown đã tạo. Proposedseed3407,3fold,innerrounds selection,phase-localCF,pairedstratified bootstrap2000replicates vàpractical gate. Draft chưa freeze/execute, không indices/train/metrics3407. New seed trên same rows là robustness confirmation, không independent test; candidate không phải final winner.\n\n'
    text+=f"## I. Resources/integrity\n\n6model fits=5calibration+1full; activewall{usage['active_wall_consumed_seconds']:.2f}s,calibrationfit{usage['calibration_fitting_seconds']:.2f}s,fullfit{usage['full_model_fitting_seconds']:.2f}s. Peak sampledRSS{usage['maximum_sampled_rss_mib']:.2f}MiB/private{usage['maximum_sampled_private_mib']:.2f}MiB,minavailable{usage['minimum_available_mib']:.2f}MiB. Không parallelmodels,package changes,external assets hoặcmodelvariants. Preservation/files_created/artifact_manifest ghi hashes cuối.\n\n"
    text+='## J. Next recommendation\n\nĐề xuất **freeze A1 method làm finalist và hoàn thiện/khóa confirmation protocol** trước khi cân nhắc chạy robustness confirmation ởmilestone riêng. Exp10 đã đạt gate cả2seeds; fullcandidate/reload thành công nên ưu tiên hạn chế adaptive search hơn mở challenger mới. Giữ S2 làm reference/fallback. Chưa chạy confirmation,challenger hoặcsubmit.\n'
    (OUT/'analysis.md').write_text(text,encoding='utf-8')
    cells=[]
    def md(t):cells.append(nbf.v4.new_markdown_cell(t))
    def code(t):cells.append(nbf.v4.new_code_cell(t))
    md('# Experiment11 — Full-Data Digit-TE Candidate\n\nCandidate riêng từA1 improvement_candidate củaExp10. Calibration chọn rounds, không independent evaluation. Notebook chỉ đọc artifacts; không retrain hoặc chạy confirmation.')
    code("from pathlib import Path\nimport sys,json\nimport pandas as pd\nfrom IPython.display import display,Markdown,Image\nroot=Path.cwd() if (Path.cwd()/'configs/baseline.json').exists() else Path.cwd().parent\nsys.path.insert(0,str(root))\nfrom src.common import load_config,sha256\nload_config()\nout=root/'results/evaluations/experiment11'\nread=lambda n:json.loads((out/n).read_text(encoding='utf-8'))\nprotocol=json.loads((root/'configs/experiment11_final_digit_te.json').read_text(encoding='utf-8'))\nassert sha256(root/'configs/experiment11_final_digit_te.json')==read('experiment_config.json')['protocol_sha256']\ndisplay(read('preflight.json'))")
    md('## Exp10 evidence và final-training hypothesis\n\nExp10 paired OOF tăng cả 6 folds và đạt practical gate, nhưng chưa phải independent-test verified winner. Experiment11 chỉ calibrate rounds cho 42 features và tạo inference candidate. Không dùng Public Score để chọn rounds hoặc sửa encoding; giữ nguyên S2 final artifacts.')
    md('## Locked configuration và cross-fitting\n\nReuse đúng sáu columns và integer/tenths/cents rules, int64 keys, float64 TE, m=20, K=5, encoder seed731; giữ 24 originals. Training chunks chỉ lấy complement labels/prior/count/sum; validation/test nhận mapping từ labelled training population tương ứng. Native vocabulary fit đúng training. S2 CPU2, cap6000, patience200; median5 folds không scaling.')
    code("display(protocol)\ndisplay(read('final_training_config.json'))")
    md('## Calibration results\n\nStratified5Fold seed42; T nhận cross-fitted TE, V dùng mapping fit trên T. V labels chỉ dùng early stopping AUC. Scores chọn rounds không thay thế Exp10 paired OOF evidence.')
    code("display(pd.read_csv(out/'calibration_folds.csv'))\ndisplay(read('final_rounds_selection.json'))\ndisplay(Image(filename=str(out/'calibration_rounds.png')))")
    md('Nhận xét biểu đồ: best iterations thực tế là '+str(rounds['best_iterations'])+', median='+str(rounds['final_rounds'])+'. Tất cả 5 folds early-stop trước cap. Median là rule đã khóa, không chọn fold AUC cao nhất hoặc nhân 1,25.')
    md('## Full-data training và inference mapping\n\n699.960 training rows nhận CF features từ 559.968-row complements. Inference mapping dùng toàn 699.960 labelled rows, không dùng test statistics; mapping này không dùng để encode lại training rồi train. Population/support tăng 25% có thể đổi shrinkage, unseen rate và distribution. Model, mapping, schema và metadata được lưu riêng.')
    code("display(read('final_training_metrics.json'))\nmapping=read('inference_mapping_diagnostics.json')\ndisplay({k:v for k,v in mapping.items() if k!='test_features'})\ndisplay(pd.DataFrame(mapping['test_features']))\ndisplay(pd.read_csv(out/'feature_group_importance.csv'))")
    md('## Prediction distribution\n\nBảng test và Exp10 OOF chỉ phục vụ diagnostic, không tune model/threshold hoặc suy ra Public Score.')
    code("pred=read('prediction_diagnostics.json')\nrows=[]\nfor name,d in [('A1 test',pred['test'])]+[(f'Exp10 OOF seed{s}',v) for s,v in pred['Experiment10_oof'].items()]:\n    rows.append(dict(population=name,mean=d['mean'],median=d['median'],std=d['std'],**d['quantiles']))\ndisplay(pd.DataFrame(rows))")
    md('## Model reload và candidate validation\n\nFitted objects được giải phóng, rồi reload để reconstruct 42 features và predict first1000 test rows. Tolerance rtol/atol1e-12 đã khóa. Kiểm tra original categorical handling, key arithmetic, unseen prior, feature order và CSV readback. Submission chỉ ready khi reload/parity đạt.')
    code("display(read('model_reload_validation.json'))\ndisplay(read('submission_validation.json'))\ndisplay(read('test_results.json'))")
    md('## Confirmation draft, limitations và next milestone\n\nDraft seed3407 chỉ là robustness trên cùng labelled rows, không independent test. Chưa có indices, training, predictions hoặc metrics của seed này. Paired bootstrap và gate đã mô tả trong draft; cần freeze finalist/protocol ở milestone riêng trước execution. Calibration không phải HPO hoặc independent evaluation; distributions không chứng minh LB improvement.\n\nĐề xuất freeze A1 method và hoàn thiện confirmation protocol, giữ S2 làm reference/fallback. Chưa submit Kaggle hoặc chạy challenger/confirmation.')
    code("display(json.loads((root/'configs/experiment11_confirmation_draft.json').read_text(encoding='utf-8')))\ndisplay(read('resource_usage.json'))\ndisplay(read('preservation.json'))")
    nb=nbf.v4.new_notebook(cells=cells,metadata=dict(kernelspec=dict(display_name='Python (ml-gpu)',language='python',name='python3'),language_info=dict(name='python',version='3.14.3')))
    nbf.validate(nb);nbf.write(nb,ROOT/'notebooks/11_final_digit_te_candidate.ipynb')


if __name__=='__main__':build()
