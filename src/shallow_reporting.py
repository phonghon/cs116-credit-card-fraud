"""So sánh shallow theo luật đã khóa; chỉ đọc OOF và checkpoint."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata,spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.common import ROOT,save_json
from scripts.run_cv import read_json,validate_oof
from scripts.run_hpo import reference
from src.cv_analysis import summarize


def ranking_diagnostics(a,b):
    n=len(a);ra=rankdata(a);rb=rankdata(b);k=max(1,int(np.ceil(.01*n)))
    topa=np.argsort(a,kind='stable')[-k:];topb=np.argsort(b,kind='stable')[-k:]
    return dict(spearman=float(spearmanr(a,b).statistic),pearson=float(np.corrcoef(a,b)[0,1]),
                mean_absolute_percentile_rank_difference=float(np.mean(np.abs(ra-rb))/max(1,n-1)),
                top_1pct_overlap=float(len(np.intersect1d(topa,topb))/k))


def select_configuration(stats,records,protocol):
    if set(stats)!={'42','2026'}:return dict(status='blocked_or_failed',reason='Chưa hoàn tất cả hai seeds; chưa chọn finalist')
    if any(r['convergence_status']=='unknown_stop' for r in records):return dict(status='blocked_or_failed',reason='Thiếu bằng chứng early stopping/stop reason')
    affected=[f"{r['seed']}/{r['fold']}" for r in records if r['cap_limited']]
    if affected:return dict(status='inconclusive_due_to_cap',affected_folds=affected,reason='Chạm boosting budget; không quy kết kém do capacity, không tự nâng cap')
    if not all(r['early_stopping_triggered'] for r in records):return dict(status='blocked_or_failed',reason='Convergence chưa xác minh')
    rules=protocol['selection']['improvement']
    improved=all(s['delta_mean_auc_vs_tuned']>=rules['mean_delta_auc_each_seed_min'] and s['positive_folds_vs_tuned']>=rules['positive_folds_each_seed_min'] and s['minimum_fold_delta_auc_vs_tuned']>=rules['minimum_fold_delta_auc'] for s in stats.values())
    if improved:return dict(status='improvement_candidate',reason='Đạt toàn bộ practical criteria trên từng seed; không phải significance test')
    diverse=all(s['delta_mean_auc_vs_tuned']>=protocol['selection']['diversity']['mean_delta_auc_each_seed_min'] and s['mean_fold_rank_difference']>0 for s in stats.values())
    return dict(status='diversity_candidate' if diverse else 'not_selected',reason='Gần reference và ranking có khác biệt; chưa blend, correlation không dự đoán chắc chắn ensemble gain' if diverse else 'Không đạt improvement/diversity criteria đã khóa')


def report(out,protocol):
    experiments={};allrecords=[];paired=[];correlations=[];convergence_rows=[]
    truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud'])
    refs={}
    for seed in protocol['outer_seeds']:
        splits,base_rows,base=reference(seed)
        tuned=pd.read_csv(ROOT/f'results/evaluations/stage3b/oof_lightgbm_hpo_seed{seed}.csv')
        tuned_rows=read_json(ROOT/f'results/evaluations/stage3b/fold_results_seed{seed}.json')
        refs[str(seed)]=dict(baseline=summarize(base_rows,base),tuned=summarize(tuned_rows,tuned))
        for config_id,grid in protocol['grid'].items():
            name=f"shallow_{grid['num_leaves']}_seed{seed}"
            path=out/f'oof_{name}.csv';record_path=out/f'fold_results_{name}.json'
            if not path.exists() or not record_path.exists():continue
            oof=pd.read_csv(path);rows=read_json(record_path)
            validate_oof(oof,truth.is_fraud.to_numpy(),splits,rows)
            if not np.array_equal(oof.id,truth.id) or not np.array_equal(oof[['row_index','fold','y_true','id']],tuned[['row_index','fold','y_true','id']]):raise ValueError('OOF/reference alignment khác')
            s=summarize(rows,oof);deltas=[];rankings=[]
            for r,b,t in zip(rows,base_rows,tuned_rows):
                fold=r['fold'];idx=splits[f'outer_valid_{fold}']
                rank=ranking_diagnostics(oof.prediction.to_numpy()[idx],tuned.prediction.to_numpy()[idx]);rankings.append(rank)
                correlations.append(dict(config_id=config_id,seed=seed,fold=fold,**rank))
                delta=r['roc_auc']-t['roc_auc'];deltas.append(delta)
                paired.append(dict(config_id=config_id,num_leaves=grid['num_leaves'],seed=seed,fold=fold,baseline_auc=b['roc_auc'],tuned_auc=t['roc_auc'],shallow_auc=r['roc_auc'],delta_auc_vs_tuned=delta,delta_auc_vs_baseline=r['roc_auc']-b['roc_auc'],baseline_ap=b['average_precision'],tuned_ap=t['average_precision'],shallow_ap=r['average_precision'],delta_ap_vs_tuned=r['average_precision']-t['average_precision'],train_validation_gap=r['outer_training_auc']-r['roc_auc'],best_iteration=r['best_iteration'],training_seconds=r['training_seconds']))
                convergence_rows.append(dict(config_id=config_id,seed=seed,fold=fold,**{k:r[k] for k in ['best_iteration','max_rounds','evaluated_rounds','round_ratio','early_stopping_triggered','stop_at_iteration','cap_limited','near_cap_warning','convergence_status','inner_best_auc','inner_training_auc','outer_training_auc','inner_training_seconds','outer_refit_seconds','training_seconds','approx_peak_rss_mib','minimum_available_mib']},**{f'outer_{k}':v for k,v in r['outer_model'].items()},**{f'inner_{k}':v for k,v in r['inner_model'].items()}))
                convergence_rows[-1].update(near_cap_only=.9<=r['round_ratio']<1,best_iteration_at_cap=r['round_ratio']>=1)
            s.update(config_id=config_id,seed=seed,num_leaves=grid['num_leaves'],max_depth=grid['max_depth'],
                     delta_mean_auc_vs_tuned=float(np.mean(deltas)),delta_pooled_auc_vs_tuned=s['pooled_oof_auc']-refs[str(seed)]['tuned']['pooled_oof_auc'],
                     delta_mean_ap_vs_tuned=s['mean_ap']-refs[str(seed)]['tuned']['mean_ap'],
                     positive_folds_vs_tuned=int(np.sum(np.array(deltas)>0)),minimum_fold_delta_auc_vs_tuned=float(np.min(deltas)),
                     best_iteration_mean=float(np.mean([r['best_iteration'] for r in rows])),best_iteration_median=float(np.median([r['best_iteration'] for r in rows])),
                     best_iteration_min=min(r['best_iteration'] for r in rows),best_iteration_max=max(r['best_iteration'] for r in rows),
                     cap_limited_folds=sum(r['cap_limited'] for r in rows),near_cap_folds=sum(r['near_cap_warning'] for r in rows),
                     near_cap_only_folds=sum(.9<=r['round_ratio']<1 for r in rows),best_iteration_at_cap_folds=sum(r['round_ratio']>=1 for r in rows),
                     mean_fold_spearman=float(np.mean([r['spearman'] for r in rankings])),mean_fold_pearson=float(np.mean([r['pearson'] for r in rankings])),
                     mean_fold_rank_difference=float(np.mean([r['mean_absolute_percentile_rank_difference'] for r in rankings])))
            experiments[name]=s;allrecords+=rows
    selection={}
    for config_id in protocol['grid']:
        matching={str(s['seed']):s for s in experiments.values() if s['config_id']==config_id}
        if matching:selection[config_id]=select_configuration(matching,[r for r in allrecords if r['config_id']==config_id],protocol)
    summary=dict(experiments=experiments,references=refs,selection=selection,completed_outer_experiments=len(allrecords),expected_outer_experiments=24,
                 interpretation='Budget/patience khác references nên comparison giữa training configurations. Cap-limited không phải bằng chứng kém do capacity. Các seeds/folds không độc lập, outer samples đã xem trước. Không thử seed thứ ba hoặc blend.')
    save_json(out/'experiment_summary.json',summary)
    if not experiments:return summary
    pd.DataFrame(experiments.values()).to_csv(out/'experiment_results.csv',index=False)
    pd.DataFrame(paired).to_csv(out/'fold_results.csv',index=False)
    pd.DataFrame(convergence_rows).to_csv(out/'convergence_diagnostics.csv',index=False)
    pd.DataFrame(correlations).to_csv(out/'prediction_correlation.csv',index=False)
    text='# Stage 4A1 — Shallow LightGBM\n\n| Config | Seed | Mean AUC | Std AUC | Pooled OOF AUC | Mean AP | Delta mean vs tuned | Mean rounds | Cap folds |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n'
    for s in experiments.values():text+=f"| {s['config_id']} | {s['seed']} | {s['mean_cv_auc']:.8f} | {s['std_cv_auc']:.8f} | {s['pooled_oof_auc']:.8f} | {s['mean_ap']:.8f} | {s['delta_mean_auc_vs_tuned']:+.8f} | {s['best_iteration_mean']:.1f} | {s['cap_limited_folds']} |\n"
    text+='\n## Paired outer comparisons\n\n| Config | Seed | Fold | Baseline AUC | Tuned AUC | Shallow AUC | Delta AUC tuned | Delta AP tuned |\n|---|---:|---:|---:|---:|---:|---:|---:|\n'
    for r in paired:text+=f"| {r['config_id']} | {r['seed']} | {r['fold']} | {r['baseline_auc']:.8f} | {r['tuned_auc']:.8f} | {r['shallow_auc']:.8f} | {r['delta_auc_vs_tuned']:+.8f} | {r['delta_ap_vs_tuned']:+.8f} |\n"
    text+='\n## Selection theo protocol\n\n'+'\n'.join(f"- {k}: **{v['status']}** — {v['reason']}" for k,v in selection.items())
    text+='\n\n'+summary['interpretation']+'\n\nKhông kết luận statistical significance từ số folds. Near-cap warning hoặc no-cap-warning không chứng minh tối ưu toàn cục.\n'
    (out/'model_comparison.md').write_text(text,encoding='utf-8')
    analysis='# Near-additive và diversity diagnostics\n\n'
    for seed in protocol['outer_seeds']:
        analysis+=f'## Seed {seed}\n\n'
        for s in sorted((s for s in experiments.values() if s['seed']==seed),key=lambda s:s['num_leaves']):
            analysis+=f"{s['config_id']} ({s['num_leaves']} leaves): delta mean AUC vs tuned {s['delta_mean_auc_vs_tuned']:+.8f}, train−validation gap {s['mean_train_validation_auc_gap']:.6f}, mean rounds {s['best_iteration_mean']:.1f}, cap-limited {s['cap_limited_folds']}/3, mean fold Spearman {s['mean_fold_spearman']:.6f}, percentile-rank difference {s['mean_fold_rank_difference']:.6f}.\n\n"
    analysis+='Leaf-wise growth có max_depth giới hạn, không ép balanced trees. Nếu stumps/shallow gần reference và convergence hợp lệ thì gợi ý additive approximation/low-order interactions, không xác nhận cấu trúc sinh dữ liệu. Nếu bị cap, không quy kết chênh lệch cho capacity. Correlation thấp không đảm bảo ensemble tăng AUC. Top 1% overlap dùng sorting stable theo row order khi ties; chỉ là diagnostic, không phải threshold vận hành.\n'
    (out/'near_additive_analysis.md').write_text(analysis,encoding='utf-8')
    frame=pd.DataFrame(experiments.values());fig,axes=plt.subplots(2,2,figsize=(12,8))
    for seed,g in frame.groupby('seed'):
        g=g.sort_values('num_leaves');label=f'Seed {seed}'
        axes[0,0].plot(g.num_leaves,g.mean_cv_auc,marker='o',label=label)
        axes[0,0].axhline(refs[str(seed)]['tuned']['mean_cv_auc'],linestyle='--',alpha=.5,label=f'Tuned {seed}')
        axes[0,1].plot(g.num_leaves,g.best_iteration_mean,marker='o',label=label)
        axes[1,0].plot(g.num_leaves,g.mean_train_validation_auc_gap,marker='o',label=label)
        axes[1,1].plot(g.num_leaves,g.delta_mean_auc_vs_tuned,marker='o',label=label)
    axes[0,1].axhline(6000,linestyle='--',color='gray',label='Cap')
    axes[1,1].axhline(.0005,linestyle='--',color='gray',label='Practical mean delta threshold')
    for ax,title in zip(axes.flat,['Mean outer ROC-AUC','Mean selected rounds','Mean train−validation AUC gap','Mean delta AUC vs tuned']):
        ax.set(xlabel='num_leaves (depth cũng thay đổi theo grid)',ylabel=title,xticks=[2,4,8,15]);ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/'shallow_diagnostics.png',dpi=140);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    for seed,g in frame.groupby('seed'):
        g=g.sort_values('num_leaves');ax.plot(g.num_leaves,g.mean_fold_spearman,marker='o',label=f'Seed {seed}')
    ax.set(xlabel='num_leaves',ylabel='Mean fold Spearman vs tuned',xticks=[2,4,8,15]);ax.legend();fig.tight_layout();fig.savefig(out/'prediction_diversity.png',dpi=140);plt.close(fig)
    return summary
