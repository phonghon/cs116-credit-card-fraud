"""Tạo analysis và notebook từ kết quả Stage4B đã hoàn tất; không train model."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
import nbformat as nbf
from src.common import ROOT,load_config,save_json
from scripts import run_cv as cv

OUT=ROOT/'results/evaluations/stage4b'


def build():
    load_config()
    state=cv.read_json(OUT/'run_state.json')
    if state['status']!='complete':raise ValueError('Chỉ tạo kết luận khi cả hai seeds hoàn tất')
    p=cv.read_json(ROOT/'configs/stage4b_protocol.json');s=cv.read_json(OUT/'experiment_summary.json')
    tests=cv.read_json(OUT/'test_results.json')
    if not tests['passed']:raise ValueError('Tests chưa đạt')
    f=pd.read_csv(OUT/'fold_results.csv');d=pd.read_csv(OUT/'encoding_diagnostics.csv')
    c=pd.read_csv(OUT/'convergence_diagnostics.csv');importance=pd.read_csv(OUT/'feature_importance.csv')
    resource=cv.read_json(OUT/'resource_audit.json')
    resource.update(after=state['after'],training_seconds=float(f.training_seconds.sum()),
                    fold_wall_seconds=float(sum(v['A1']['wall_seconds'] for v in s['seeds'].values())),
                    peak_sampled_rss_mib=float(c.approx_peak_rss_mib.max()),minimum_available_mib=float(c.minimum_available_mib.min()),
                    completed_outer_evaluations=len(f),new_inner_and_refit_fits=2*len(f),failed_training_experiments=0)
    save_json(OUT/'resource_audit.json',resource)
    selected=s['selection']['selected']
    decision='Giữ A0 — S2 original 24 features' if selected=='A0' else 'A1 là improvement candidate; cần bước đánh giá tiếp theo được phê duyệt'
    text='# Stage 4B — Exact-value diagnostics và frequency ablation\n\n**'+decision+'**\n\n'
    text+='## A. Preflight\n\nReference S2 OOF hai seeds hợp lệ, params/schema/splits khớp. Không train lại A0 hoặc dùng hai interactions Stage4A2. Kiểm tra snapshot/artifact manifests read-only. Final S2 model/submission được bảo toàn.\n\n'
    text+='## B. Unsupervised audit\n\nAudit chỉ đọc feature columns, không ID/target. Chi tiết trong exact_value_audit.csv/.md. Có13 numeric non-binary features đạt eligibility. Rule khóa trước audit: repeated-row ratio≥10%, loại binary/identifier/native categorical; xếp hạng repeated ratio giảm dần, unique count giảm dần rồi tên tăng dần. Chọn customer_age(64 unique), card_age_months(49), time_of_day_hour(24), repeated-row ratio đều100%. Train/test overlap không quyết định selection.\n\nRaw CSV tokens được audit bằng exact Decimal, không rounding; exact unique/repeated counts khớp numeric parser. Không phát hiện missing/Inf/collision. Những cột được chọn là discrete numeric nên repetition có thể phản ánh miền giá trị hữu hạn; không chứng minh nguồn synthetic. Không feature nào được chọn theo target association.\n\n'
    text+='## C. Locked experiment\n\nProtocol khóa tại '+p['locked_at_utc']+'. A1 gồm24 originals+3 float64 frequency features. Training=(count(v)−1)/(N−1); validation=count(v)/N, unseen=0. Encoder/vocabulary fit riêng trên inner training rồi fit mới trên outer training. Không fit toàn train trước CV, không train+test mapping. Original S2 params/outer-inner splits, cap6000/patience200/CPU2 không đổi; không dùng rounds2249. Một A1, tối đa6 outer evaluations, không thay danh sách/method sau scores.\n\n'
    text+='## D. Encoding distributions\n\n| Phase | Feature | Training zero rows (range/fold) | Validation unseen rows (range/fold) | Training mean (range) | Validation mean (range) |\n|---|---|---|---|---|---|\n'
    for (phase,feature),g in d.groupby(['phase','feature']):
        text+=f'| {phase} | {feature} | {g.zero_training_rows.min()}–{g.zero_training_rows.max()} | {g.unseen_validation_rows.min()}–{g.unseen_validation_rows.max()} | {g.training_mean.min():.8f}–{g.training_mean.max():.8f} | {g.validation_mean.min():.8f}–{g.validation_mean.max():.8f} |\n'
    text+='\nSingleton training rows nhận0; singleton đã thấy trong training vẫn cho validation frequency1/N. Điều này tạo khác biệt LOO train/validation theo công thức; mean khác nhau còn do sampling distribution. Không đổi encoding để khắc phục sau khi xem scores. Counts/ranges/quantiles và SHA256 indices của mỗi phase nằm trong encoding_diagnostics.csv và checkpoints.\n\n'
    text+='## E–F. Paired results\n\n'+(OUT/'model_comparison.md').read_text(encoding='utf-8')+'\n'
    for seed,v in s['seeds'].items():
        text+=f"\nSeed{seed}: std AUC {v['A0']['std_cv_auc']:.8f}→{v['A1']['std_cv_auc']:.8f}; pooled AUC {v['A0']['pooled_oof_auc']:.8f}→{v['A1']['pooled_oof_auc']:.8f}; mean AP {v['A0']['mean_ap']:.8f}→{v['A1']['mean_ap']:.8f}.\n"
    text+=f"\nBest iterations {f.best_iteration.tolist()}, range{f.best_iteration.min()}–{f.best_iteration.max()}; early-stop-before-cap={int(c.early_stopping_triggered.sum())}/6, cap-limited={int(c.cap_limited.sum())}/6.\n"
    text+='\n### Gain importance\n\n'
    for feature,g in importance[importance.feature.isin(p['new_features'])].groupby('feature'):
        text+=f'- `{feature}`: mean gain fraction {g.gain_fraction.mean():.4%}.\n'
    text+='\nModel usage không chứng minh OOF improvement; ba features chỉ được đánh giá như một nhóm, không suy luận contribution nhân quả từng feature.\n\n'
    text+='## G. Decision và giới hạn\n\n'+decision+'. Mỗi seed phải có mean delta≥+0.0005, ≥2/3 positive folds, worst delta≥−0.001, convergence/method hợp lệ. Quyết định theo practical rules, không statistical significance test. Hai seeds không độc lập và outer folds đã quan sát trong các stages trước. Kết quả chỉ áp dụng nhóm discrete features đã chọn, chưa đánh giá mọi continuous exact-value encoding. Không dùng Public Leaderboard để chọn features hoặc điều chỉnh experiment.\n\n'
    text+=f"## H. Resources/tests\n\nCPU2 threads, folds tuần tự. Fit+refit {resource['training_seconds']:.2f}s, fold wall {resource['fold_wall_seconds']:.2f}s; peak sampled RSS {resource['peak_sampled_rss_mib']:.2f}MiB, min available {resource['minimum_available_mib']:.2f}MiB. Hoàn tất6/6 outer evaluations,12 fits/refits, không training failure. {tests['tests_run']} tests passed, {tests['skipped']} skipped; kiểm tra target independence, exact tokens/parser collision, singleton/unseen, phase isolation, original features, splits/schema, OOF/metrics, protocol và artifacts cũ.\n\n"
    text+='## I. Artifacts\n\nNotebook08 chỉ đọc artifacts, không tự train. Danh sách đầy đủ và SHA256 ở files_created.md/artifact_manifest.json. Không tạo model full-data hoặc submission mới; không nâng package.\n\n'
    text+='## J. Next milestone\n\nĐề xuất **External-data provenance investigation**: xác minh nguồn gốc và schema của dữ liệu synthetic từ tài liệu chính thức trước khi quyết định có external feature lookup phù hợp hay không. Chỉ là đề xuất; chưa tìm nguồn ngoài, chưa lookup/join, chưa huấn luyện thêm.\n'
    (OUT/'analysis.md').write_text(text,encoding='utf-8')

    cells=[]
    md=lambda t:cells.append(nbf.v4.new_markdown_cell(t))
    code=lambda t:cells.append(nbf.v4.new_code_cell(t))
    md('# Stage 4B — Exact-Value Diagnostics và Frequency Encoding\n\nKiểm định một nhóm train-only LOO normalized frequency features so với Shallow LightGBM S2 original. Notebook đọc artifacts đã chạy, không train lại CV.\n\n**Kết luận: '+decision+'.**')
    code("from pathlib import Path\nimport sys, json\nimport pandas as pd\nfrom IPython.display import display, Markdown, Image\nroot=Path.cwd() if (Path.cwd()/'configs/baseline.json').exists() else Path.cwd().parent\nsys.path.insert(0,str(root))\nfrom src.common import load_config,sha256\nload_config()\nout=root/'results/evaluations/stage4b'\nread=lambda name:json.loads((out/name).read_text(encoding='utf-8'))\nprotocol=json.loads((root/'configs/stage4b_protocol.json').read_text(encoding='utf-8'))\nsummary=read('experiment_summary.json')\nassert sha256(root/'configs/stage4b_protocol.json')==read('experiment_config.json')['protocol_sha256']\ndisplay(read('preflight.json'))")
    md('## Research hypothesis và exact-value audit\n\nMarginal frequency của repeated exact values có thể bổ sung một biến đổi phi tuyến mà S2 depth2 chưa khai thác hiệu quả. Audit không đọc target/ID. Decimal audit đối chiếu raw CSV tokens, không rounding.\n\nRule cố định: repeated-row ratio≥10%, loại binary/native categorical/identifier; tối đa3 theo repeated ratio giảm dần, n_unique giảm dần, tên tăng dần. Train/test overlap chỉ mô tả. Ba cột chọn có100% repeated rows và là discrete numeric; không suy luận đây là bằng chứng về synthetic generator.')
    code("audit=pd.read_csv(out/'exact_value_audit.csv')\ndisplay(audit[['feature','dtype','kind','n_unique','unique_ratio','repeated_row_ratio','singleton_ratio','test_row_overlap','numeric_parser_collisions','eligible']])\ndisplay(read('selected_columns.json'))\nhistogram=pd.read_csv(out/'exact_value_frequency_distribution.csv')\ndisplay(histogram.loc[histogram.feature.isin(protocol['selected_columns'])])")
    md('## Encoding formulation và leakage safeguards\n\nTraining: `(count_training(v)−1)/(N_training−1)`, N>1. Validation: `count_training(v)/N_training`, unseen=0. Không target; không rounding. Giữ24 originals, thêm3 float64 features, finite và trong[0,1].\n\nFit mapping/vocabulary riêng trong inner training; chọn best iteration bằng inner validation. Fit mapping/vocabulary mới trong outer training để refit; outer validation chỉ predict/score. Không fit encoding trước CV trên toàn train hoặc train+test. Không dùng final rounds2249.\n\nA0 OOF tái sử dụng Stage4A1. A1 giữ nguyên parameters/cap6000/patience200/CPU2 và splits seeds42/2026. Một nhóm features,6 outer evaluations; không biến thể tiếp theo sau scores.')
    code("display({k:protocol[k] for k in ['locked_at_utc','selected_columns','parameters','selection','budget','resource_limits']})")
    md('## Train–validation distribution diagnostics\n\nLOO có thể tạo distribution shift: singleton training nhận0, nhưng validation value xuất hiện một lần trong training nhận1/N. Mean khác nhau cũng phản ánh sampling. Bảng lưu counts và quantiles riêng mỗi phase; SHA256 chỉ rõ encoder fit indices. Counts giữa folds/seeds có thể trùng samples, không cộng thành sample size độc lập.')
    code("diagnostics=pd.read_csv(out/'encoding_diagnostics.csv')\ndisplay(diagnostics[['seed','fold','phase','feature','training_rows','validation_rows','zero_training_rows','unseen_validation_rows','training_mean','validation_mean','training_q99','validation_q99']])")
    md('## Fold-level results và paired comparison\n\nDelta=A1−A0, cùng row/fold alignment. Bảng gồm ROC-AUC/AP, best iterations và training gap; OOF mỗi seed có699.960 rows.')
    code("folds=pd.read_csv(out/'fold_results.csv')\ndisplay(folds)\nrows=[]\nfor seed,r in summary['seeds'].items():\n    rows.append(dict(seed=seed,mean_auc_A0=r['A0']['mean_cv_auc'],mean_auc_A1=r['A1']['mean_cv_auc'],std_A1=r['A1']['std_cv_auc'],pooled_auc_A1=r['A1']['pooled_oof_auc'],mean_delta=r['comparison']['delta_mean_cv_auc'],pooled_delta=r['comparison']['delta_pooled_oof_auc'],positive_folds=r['comparison']['folds_improved'],mean_AP_A1=r['A1']['mean_ap'],delta_AP=r['comparison']['mean_ap_difference'],gap_A0=r['A0']['mean_train_validation_auc_gap'],gap_A1=r['A1']['mean_train_validation_auc_gap']))\ndisplay(pd.DataFrame(rows))\ndisplay(Image(filename=str(out/'paired_delta_auc.png')))")
    remarks='; '.join(f"seed{seed}: mean delta {v['comparison']['delta_mean_cv_auc']:+.6f}, tăng {v['comparison']['folds_improved']}/3 folds" for seed,v in s['seeds'].items())
    md('Nhận xét biểu đồ: '+remarks+'. Đường+0,0005 là ngưỡng mean delta mỗi seed, không phải ngưỡng bắt buộc cho từng fold. Quyết định còn cần consistency, worst-fold và convergence theo protocol.')
    md('## Convergence, overfitting và feature importance\n\nĐối chiếu gap với A0 cho từng seed; không coi gap thay đổi nhỏ là bằng chứng causal. Gain importance mô tả model usage và không thay thế paired OOF. Không đánh giá riêng từng encoding feature để chọn lại nhóm sau scores.')
    code("display(pd.read_csv(out/'convergence_diagnostics.csv'))\nimportance=pd.read_csv(out/'feature_importance.csv')\ndisplay(importance.loc[importance.feature.isin(protocol['new_features'])].groupby('feature')[['gain','gain_fraction']].mean())")
    md('## Model selection, limitations và next milestone\n\n**'+decision+'.** Practical criteria yêu cầu trên từng seed: mean delta≥+0,0005, ≥2/3 folds tăng, worst delta≥−0,001, convergence/method hợp lệ.\n\nHai seeds/folds không độc lập, outer samples đã được quan sát, chưa có uncertainty test. Kết quả chỉ áp dụng danh sách discrete numeric đã khóa. Public Leaderboard không tham gia lựa chọn. Không tạo full-data candidate hoặc submission mới.\n\nĐề xuất một milestone: **External-data provenance investigation**, xác minh nguồn/schema bằng tài liệu chính thức trước khi cân nhắc external lookup. Chưa thực hiện bước này.')
    code("display(summary['selection'])\ndisplay(read('resource_audit.json'))\ndisplay(read('test_results.json'))\ndisplay(read('preservation.json'))")
    nb=nbf.v4.new_notebook(cells=cells,metadata=dict(kernelspec=dict(display_name='Python (ml-gpu)',language='python',name='python3'),language_info=dict(name='python',version='3.14.3')))
    nbf.validate(nb);nbf.write(nb,ROOT/'notebooks/08_frequency_encoding.ipynb')


if __name__=='__main__':build()
