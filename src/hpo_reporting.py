"""Báo cáo HPO từ artifacts thực tế, không huấn luyện."""
from src.common import ROOT,save_json
from scripts.run_cv import read_json
from src.cv_analysis import summarize,comparison_metrics
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def report(out):
    summary={'seeds':{},'limits':'Inner validation vừa early stopping vừa chọn trial nên inner objective có selection bias. Outer folds đã được xem ở Stage 2/3A, không phải test set hoàn toàn mới. Hai seeds không tạo sáu phép đo độc lập. Không có significance test hoặc bootstrap trong milestone này.'}
    allrows=[];selected={}
    for seed in [42,2026]:
        path=out/f'fold_results_seed{seed}.json'
        if not path.exists():continue
        folder=ROOT/'results/evaluations'/('stage2' if seed==42 else 'stage3a')
        suffix='lightgbm' if seed==42 else 'lightgbm_seed2026'
        base_rows=read_json(folder/f'fold_results_{suffix}.json');base_oof=pd.read_csv(folder/f'oof_{suffix}.csv')
        rows=read_json(path);oof=pd.read_csv(out/f'oof_lightgbm_hpo_seed{seed}.csv')
        base,tuned=summarize(base_rows,base_oof),summarize(rows,oof)
        cmp=comparison_metrics(base_oof,oof,base_rows,rows)
        cmp['mean_ap_difference']=tuned['mean_ap']-base['mean_ap']
        promising=cmp['delta_mean_cv_auc']>0 and cmp['delta_pooled_oof_auc']>0 and cmp['folds_improved']>=2
        summary['seeds'][str(seed)]=dict(baseline=base,tuned=tuned,comparison=cmp,promising=promising)
        for r,b in zip(rows,base_rows):
            allrows.append(dict(seed=seed,fold=r['fold'],baseline_auc=b['roc_auc'],tuned_auc=r['roc_auc'],delta_auc=r['roc_auc']-b['roc_auc'],baseline_ap=b['average_precision'],tuned_ap=r['average_precision'],inner_auc=r['inner_auc'],best_iteration=r['best_iteration'],selected_trial=r['selected_trial'],training_seconds=r['training_seconds'],refit_seconds=r['outer_refit_seconds'],train_validation_gap=r['outer_training_auc']-r['roc_auc'],peak_rss_mib=r['approx_peak_rss_mib'],minimum_available_mib=r['minimum_available_mib']))
            selected[f'{seed}_{r["fold"]}']=dict(parameters=r['parameters'],best_iteration=r['best_iteration'],inner_auc=r['inner_auc'])
    trials=[read_json(p) for p in sorted((out/'trials').glob('*.json'))]
    if trials:
        flat=[dict(**{k:v for k,v in t.items() if k!='parameters'},**t['parameters']) for t in trials]
        pd.DataFrame(flat).to_csv(out/'trial_history.csv',index=False)
    if allrows:pd.DataFrame(allrows).to_csv(out/'fold_results.csv',index=False)
    save_json(out/'best_params_by_fold.json',selected);save_json(out/'experiment_summary.json',summary)
    text='# Stage 3B — Nested LightGBM HPO\n\n'
    for seed,item in summary['seeds'].items():
        text+='| Model | Seed | Mean CV AUC | Std AUC | Pooled OOF AUC | Mean AP |\n|---|---:|---:|---:|---:|---:|\n'
        for label in ['baseline','tuned']:
            s=item[label];text+=f"| {label} | {seed} | {s['mean_cv_auc']:.8f} | {s['std_cv_auc']:.8f} | {s['pooled_oof_auc']:.8f} | {s['mean_ap']:.8f} |\n"
        c=item['comparison']
        text+=f"\nSeed {seed}: mean delta={c['delta_mean_cv_auc']:+.8f}, pooled delta={c['delta_pooled_oof_auc']:+.8f}, AP delta={c['mean_ap_difference']:+.8f}, cải thiện {c['folds_improved']}/3 folds. Mean train−validation gap: baseline {item['baseline']['mean_train_validation_auc_gap']:.6f}, tuned {item['tuned']['mean_train_validation_auc_gap']:.6f}.\n\n"
    text+='\n## Giới hạn\n\n'+summary['limits']+'\n\nSearch space/budget được khóa trước khi chấm outer scores; không thêm trials để làm đẹp kết quả. Chỉ dùng inner AUC chọn trial. Không chọn global final hyperparameters bằng outer scores. Không tạo submission mới.\n'
    (out/'model_comparison.md').write_text(text,encoding='utf-8')
    if trials:
        frame=pd.DataFrame(trials);fig,ax=plt.subplots(figsize=(9,4))
        for (seed,fold),group in frame.loc[frame.status=='complete'].groupby(['seed','fold']):
            ax.plot(group.trial_id,group.inner_auc,marker='.',label=f'{seed}/fold{fold}')
        ax.set(xlabel='Trial ID (random search, không theo thời gian tích lũy)',ylabel='Inner validation ROC-AUC');ax.legend(fontsize=7);fig.tight_layout();fig.savefig(out/'trial_history.png',dpi=140);plt.close(fig)
    if allrows:
        frame=pd.DataFrame(allrows);fig,axes=plt.subplots(1,len(summary['seeds']),figsize=(6*len(summary['seeds']),4),squeeze=False)
        for ax,(seed,group) in zip(axes.flat,frame.groupby('seed')):
            ax.plot(group.fold,group.baseline_auc,marker='o',label='Baseline');ax.plot(group.fold,group.tuned_auc,marker='o',label='Tuned');ax.set(title=f'Seed {seed}',xticks=[1,2,3],xlabel='Outer fold',ylabel='ROC-AUC');ax.legend()
        fig.tight_layout();fig.savefig(out/'fold_comparison.png',dpi=140);plt.close(fig)
    return summary
