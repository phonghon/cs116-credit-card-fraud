"""Experiment10 analysis/notebook từ saved artifacts; không fit models."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import nbformat as nbf
from src.common import ROOT,load_config,save_json
from scripts import run_cv as cv

OUT=ROOT/'results/evaluations/experiment10_digit_te'


def build():
    load_config();state=cv.read_json(OUT/'run_state.json')
    if state['status']!='complete':raise ValueError('Chưa đủ hai seeds; không viết completed conclusion')
    p=cv.read_json(ROOT/'configs/experiment10_digit_te_protocol.json');s=cv.read_json(OUT/'experiment_summary.json')
    tests=cv.read_json(OUT/'test_results.json')
    if not tests['passed']:raise ValueError('Tests chưa đạt')
    f=pd.read_csv(OUT/'fold_results.csv');c=pd.read_csv(OUT/'convergence_diagnostics.csv');d=pd.read_csv(OUT/'encoding_diagnostics.csv');imp=pd.read_csv(OUT/'feature_importance.csv')
    usage=cv.read_json(OUT/'resource_usage.json')
    usage.update(training_seconds=float(f.training_seconds.sum()),fold_wall_seconds=float(f.wall_seconds.sum()),
                 peak_sampled_rss_mib=float(c.approx_peak_rss_mib.max()),minimum_available_mib=float(c.minimum_available_mib.min()),
                 completed_outer_evaluations=len(f),main_lightgbm_fits=2*len(f),toy_leakage_test_fits=2,failed_main_fits=0)
    save_json(OUT/'resource_usage.json',usage)
    passed=s['selection']['selected']=='A1'
    decision='A1 đạt improvement_candidate; final S2 model/submission vẫn giữ nguyên' if passed else 'Giữ A0 S2 original; A1 không đạt toàn bộ practical criteria'
    next_step='Finalist confirmation preparation' if passed else 'S1 Additive Convergence Check'
    text='# Experiment10 — Kết luận thực nghiệm\n\n**'+decision+'.**\n\n'
    text+='## A. Preflight\n\nS2 original24 parameters/schema/OOF/splits khớp; A0 không train lại. Source scriptVersion369071572 Cell39 đã đủ6 columns và3 exact key rules; raw CSV Decimal audit hợp lệ. Audit là compact adaptation, không sao chép full pipeline/score.\n\n'
    text+='## B. Locked representation\n\nColumns: '+', '.join(p['source_columns'])+'.\n\nInteger=floor(x+1e-9),tenths=floor(10x+1e-6),cents=rint(100x)%100; float64 arithmetic,int64 keys,TEfloat64. Mathematical floor cho negative; rint ties-to-even và Euclidean modulo100. Không missing/Inf/overflow; originals không thay đổi. Protocol khóa trước main training tại '+p['locked_at_utc']+'. Exactly18 TE/42 total features,m20,Stratified5Fold shuffle seed731. S2 params/cap6000/patience200 và outer seeds42/2026 giữ nguyên; không dùng2249rounds hoặc external data.\n\n'
    text+='## C. Representation diagnostics\n\nCác support statistics lấy từ encoder fit complement hoặc full phase training, không validation labels. Bảng dưới là range qua6 outer validation mappings; không coi6 folds là samples độc lập. Gần prior được định nghĩa abs(TE−fit_prior)≤1e-5; nearly constant khi std<1e-8, không dùng để drop feature.\n\n| Source | Key | Unique keys range | Median support range | Rare keys<5 range | Unseen validation rows range | TE std range | Near-prior fraction range |\n|---|---|---|---|---|---|---|---|\n'
    outer=d.query("phase=='outer' and role=='validation'")
    for (source,key),g in outer.groupby(['source_column','key_type'],sort=False):
        text+=f'| {source} | {key} | {g.unique_training_keys.min()}–{g.unique_training_keys.max()} | {g.median_group_count.min():.0f}–{g.median_group_count.max():.0f} | {g.rare_key_ratio_lt5.min():.3%}–{g.rare_key_ratio_lt5.max():.3%} | {g.unseen_encoded_rows.min()}–{g.unseen_encoded_rows.max()} | {g.te_std.min():.5f}–{g.te_std.max():.5f} | {g.fraction_near_prior.min():.3%}–{g.fraction_near_prior.max():.3%} |\n'
    text+='\nRare groups chịu shrinkage mạnh vì data weight=count/(count+20); unseen nhận prior. Cross-fitted training TE dùng80% phase-training population mỗi chunk, validation dùng full phase-training mapping, nên support/shrinkage/distribution có thể khác nhau ngay cả khi không leakage. Mean/std/min/max và singleton/rare sample ratios theo từng encoding-fold nằm trong encoding_diagnostics.csv. Không diễn giải singleton/unseen counts cộng dồn như số samples unique của dataset.\n\n'
    integrity=cv.read_json(OUT/'crossfit_integrity.json')
    text+=f"## D. Leakage validation\n\n{integrity['phase_count']} phase populations và{integrity['encoder_maps_checked']} complement maps đã kiểm: each training row encode exactly once, fit/holdout disjoint, validation labels không nhận bởi encoder. Global-index hashes và encoding assignments được kiểm lại từ saved splits, priors khớp complement labels. Outer-validation perturbation toy test gồm2 tiny fits16 rounds xác nhận features/model hash/probabilities không đổi. Inner validation labels vẫn có thể ảnh hưởng early stopping theo thiết kế, không tuyên bố immune với perturbation ở inner ES.\n\n"
    text+='## E–F. Paired OOF results\n\n'+(OUT/'model_comparison.md').read_text(encoding='utf-8')+'\n'
    text+=f"\nBest iterations: {f.best_iteration.tolist()}; range{f.best_iteration.min()}–{f.best_iteration.max()}; early-stop-before-cap {int(c.early_stopping_triggered.sum())}/6, cap-limited {int(c.cap_limited.sum())}/6.\n"
    text+='\n### Feature importance\n\n'
    encoded=imp[imp.feature.isin(p['new_features'])]
    group_fraction=encoded.groupby(['seed','fold']).gain_fraction.sum()
    text+=f'Mean gain fraction của group18TE qua6 outer refits: {group_fraction.mean():.3%}.\n\n'
    top=encoded.groupby('feature').gain_fraction.mean().sort_values(ascending=False)
    for name,gain in top.head(5).items():text+=f'- `{name}`: {gain:.3%}.\n'
    text+='\nKhông dùng importance để prune hoặc chứng minh standalone gain; chỉ group18 features được đánh giá. Không quy kết mechanism của generator từ kết quả này.\n\n'
    text+='## G. Decision và giới hạn\n\n'+decision+'. Gate: mean delta≥+0.0005,≥2/3 positive folds,worst delta≥−0.001 trên từng seed, convergence và phương pháp hợp lệ. Hai seeds/folds không độc lập, outer labels đã quan sát qua stages trước. Không uncertainty/significance test; không dùng Public LB. Không tách riêng tác dụng mỗi key/cột hoặc so smoothing khác.\n\n'
    text+=f"## H. Resources/tests\n\nMain experiment12 LightGBM fits/refits +2 tiny toy leakage fits; main fit+refit {usage['training_seconds']:.2f}s, fold wall {usage['fold_wall_seconds']:.2f}s, active main-run wall {usage['active_wall_consumed_seconds']:.2f}s. Peak sampled RSS {usage['peak_sampled_rss_mib']:.2f}MiB; min available {usage['minimum_available_mib']:.2f}MiB. CPU2,tuần tự; không main failure hoặc code revision sau khi xem scores. {tests['tests_run']} tests passed, {tests['skipped']} skipped; notebook execution status lưu riêng.\n\n"
    text+='## I. Preservation\n\nS2 final model/submission và Stage1–4B/research artifacts được kiểm SHA256; xem preservation.json. Không tạo full-data candidate/submission, không chạy seed3407, không cài package. Notebook chỉ đọc saved artifacts, không auto retrain. Files_created.md và artifact_manifest.json là inventory/hashes cuối.\n\n'
    text+='## J. Next research decision\n\nĐề xuất **'+next_step+'** ở milestone riêng. '+('Chuẩn bị khóa một finalist và protocol confirmation trước khi cân nhắc seed3407; seed đó không independent test set. Chưa tạo splits, train, predict hoặc score seed3407.' if passed else 'S1 vẫn cap-limited5/6 folds ở Stage4A1; một convergence check có protocol riêng là câu hỏi còn mở, không thay m/keys hoặc chạy ablation nữa trong Experiment10.')+' Chưa triển khai bước tiếp theo.\n'
    (OUT/'analysis.md').write_text(text,encoding='utf-8')
    (OUT/'decision_note.md').write_text('# Experiment10 — Decision\n\n**'+decision+'.**\n\n'+str(s['selection'])+'\n\nNext milestone đề xuất: **'+next_step+'**; chưa chạy. Không thay final S2 hoặc tự tạo submission/confirmation. Gate và18features giữ nguyên.\n',encoding='utf-8')

    cells=[]
    def md(t):cells.append(nbf.v4.new_markdown_cell(t))
    def code(t):cells.append(nbf.v4.new_code_cell(t))
    md('# Experiment10 — Compact Digit-Key Cross-Fitted Target Encoding\n\n**'+decision+'.**\n\nNotebook đọc artifacts đã chạy; không train lại CV. Mục tiêu kiểm conditional-risk representation, không FE search/HPO.')
    code("from pathlib import Path\nimport sys,json\nimport pandas as pd\nfrom IPython.display import display,Markdown,Image\nroot=Path.cwd() if (Path.cwd()/'configs/baseline.json').exists() else Path.cwd().parent\nsys.path.insert(0,str(root))\nfrom src.common import load_config,sha256\nload_config()\nout=root/'results/evaluations/experiment10_digit_te'\nread=lambda n:json.loads((out/n).read_text(encoding='utf-8'))\nprotocol=json.loads((root/'configs/experiment10_digit_te_protocol.json').read_text(encoding='utf-8'))\nsummary=read('experiment_summary.json')\nassert sha256(root/'configs/experiment10_digit_te_protocol.json')==read('experiment_config.json')['protocol_sha256']\ndisplay(read('preflight.json'))")
    md('## Motivation và public evidence\n\nPublic source scriptVersion369071572 Cell39 có digit-key TE; full pipeline còn nhiều models/external banks nên score không thuộc riêng TE. Experiment này là compact adaptation competition-only. Stage4B chỉ thử unsupervised marginal frequency trên3 discrete features; ở đây18 supervised risk features theo6 float columns, labels được kiểm soát theo training population. Không suy generator mechanism hoặc expected Public AUC.')
    md('## Exact keys và locked protocol\n\nInteger=floor(x+1e-9); tenths=floor(10x+1e-6), không modulo10; cents=rint(100x)%100, ties-to-even. Negative dùng floor, Euclidean modulo; missing/Inf/overflow dừng. Keysint64,TEfloat64; originals giữ nguyên. CSV Decimal reference audit và unit boundaries đã kiểm. m20; K5; shuffle seed731. Không thêm pair crosses/raw cents hoặc lựa chọn subset sau scores.')
    code("display(pd.DataFrame(read('key_definition_audit.json')))\ndisplay({k:protocol[k] for k in ['source_columns','new_features','key_rules','encoding','parameters','selection','resource_limits']})")
    md('## Cross-fitting và leakage tests\n\nTE=(positive_sum+20*fit_prior)/(count+20), unseen=fit_prior. Mỗi training chunk chỉ nhận complement counts/sums/prior; validation mapping fit trên toàn permitted training subset. Làm riêng inner training và outer training, không reuse population khác hoặc encode toàn train trước outer split. Native vocab cũng chỉ fit training.\n\nOuter validation labels chỉ score; inner validation labels chỉ early stopping. Toy perturbation test fixed16 trees kiểm outer scope: features/model hash/predictions không đổi khi đảo outer labels; không yêu cầu inner early stopping bất biến với inner labels.')
    code("proof=read('crossfit_integrity.json')\ndisplay({k:v for k,v in proof.items() if k!='proofs'})\ndisplay(read('test_results.json'))")
    md('## Representation diagnostics\n\nSupport statistics tính trên fit population; TE summaries trên các chunks được encode bằng mappings hợp lệ, không đọc validation labels. Training CF dùng complement80% trong phase; validation dùng full phase mapping nên shrinkage/distribution có thể khác. Near-prior tolerance1e-5 và constant threshold1e-8 đã khóa, không drop features theo diagnostics.')
    code("diagnostics=pd.read_csv(out/'encoding_diagnostics.csv')\nouter=diagnostics.query(\"phase=='outer' and role=='validation'\")\ndisplay(outer.groupby(['source_column','key_type'],sort=False)[['unique_training_keys','median_group_count','singleton_training_row_ratio','rare_key_ratio_lt5','rare_training_sample_ratio_lt5','unseen_encoded_ratio','te_mean','te_std','fraction_near_prior','mean_data_weight']].agg(['min','max']))\ndisplay(diagnostics.groupby(['phase','role'])[['te_mean','te_std','unseen_encoded_ratio','fraction_near_prior']].agg(['min','max']))")
    md('## Fold results và paired AUC/AP\n\nMỗi seed có699.960 OOF rows. Delta=A1−A0, cùng ID/outer folds. Không coi6 folds là independent samples.')
    code("folds=pd.read_csv(out/'fold_results.csv')\ndisplay(folds)\nrows=[]\nfor seed,s in summary['seeds'].items():\n    rows.append(dict(seed=seed,mean_auc_A0=s['A0']['mean_cv_auc'],mean_auc_A1=s['A1']['mean_cv_auc'],std_auc_A1=s['A1']['std_cv_auc'],pooled_auc_A1=s['A1']['pooled_oof_auc'],mean_AP=s['A1']['mean_ap'],pooled_AP=s['A1']['pooled_oof_ap'],mean_delta=s['comparison']['delta_mean_cv_auc'],pooled_delta=s['comparison']['delta_pooled_oof_auc'],positive_folds=s['comparison']['folds_improved'],worst_delta=s['comparison']['worst_fold_delta_auc'],delta_AP=s['comparison']['mean_ap_difference'],gap_A0=s['A0']['mean_train_validation_auc_gap'],gap_A1=s['A1']['mean_train_validation_auc_gap']))\ndisplay(pd.DataFrame(rows))\ndisplay(Image(filename=str(out/'paired_delta_auc.png')))")
    remark='; '.join(f"seed{seed}: mean delta {v['comparison']['delta_mean_cv_auc']:+.6f}, {v['comparison']['folds_improved']}/3 folds tăng" for seed,v in s['seeds'].items())
    md('Nhận xét biểu đồ: '+remark+'. Selection dựa gate từng seed, worst fold và convergence; không chọn riêng fold tốt nhất.')
    md('## Overfitting, convergence và importance\n\nSo gap với A0 theo từng seed; kiểm best iteration/cap. Gain importance chỉ mô tả model usage, không chứng minh standalone improvement hoặc cơ chế nhân quả của từng digit key.')
    code("display(pd.read_csv(out/'convergence_diagnostics.csv'))\nimportance=pd.read_csv(out/'feature_importance.csv')\ndisplay(importance.loc[importance.feature.isin(protocol['new_features'])].groupby('feature')[['gain','gain_fraction']].mean().sort_values('gain_fraction',ascending=False))")
    md('## Model selection, limitations và next recommendation\n\n**'+decision+'.** Practical gate mean delta≥+0.0005,≥2/3 positive folds,worst delta≥−0.001 trên từng seed; convergence/method hợp lệ. Hai seeds không độc lập, outer labels đã được xem qua stages trước; không significance test hoặc Public LB tuning. Không thử smoothing/key subset khác.\n\nNext milestone đề xuất: **'+next_step+'**, chưa triển khai. Seed3407 chưa dùng; không coi nó là independent test. Không thay final S2 model hoặc tạo submission.')
    code("display(summary['selection'])\ndisplay(read('resource_usage.json'))\ndisplay(read('preservation.json'))")
    nb=nbf.v4.new_notebook(cells=cells,metadata=dict(kernelspec=dict(display_name='Python (ml-gpu)',language='python',name='python3'),language_info=dict(name='python',version='3.14.3')))
    nbf.validate(nb);nbf.write(nb,ROOT/'notebooks/10_digit_key_target_encoding.ipynb')


if __name__=='__main__':build()
