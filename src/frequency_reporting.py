"""Báo cáo paired OOF Stage4B; không chạy training hoặc tìm thêm variants."""
import pandas as pd
from src.common import ROOT,save_json
from src.cv_analysis import summarize,comparison_metrics
from scripts.run_stage4a2 import reference_s2,decide
from scripts import run_cv as cv

OUT=ROOT/'results/evaluations/stage4b'


def report(protocol):
    results={};flat=[];allrows=[];convs=[];importance=[];diagnostics=[]
    for seed in [42,2026]:
        path=OUT/f'fold_results_frequency_seed{seed}.json'
        if not path.exists():continue
        rows=cv.read_json(path);oof=pd.read_csv(OUT/f'oof_frequency_seed{seed}.csv')
        splits,base_rows,base=reference_s2(seed)
        cv.validate_oof(oof,base.y_true.to_numpy(),splits,rows)
        cmp=comparison_metrics(base,oof,base_rows,rows)
        a0,a1=summarize(base_rows,base),summarize(rows,oof)
        cmp['mean_ap_difference']=a1['mean_ap']-a0['mean_ap']
        results[str(seed)]=dict(A0=a0,A1=a1,comparison=cmp);allrows+=rows
        for r,b in zip(rows,base_rows):
            if r['fold']!=b['fold']:raise ValueError('Fold alignment khác')
            flat.append(dict(seed=seed,fold=r['fold'],S2_auc=b['roc_auc'],frequency_auc=r['roc_auc'],delta_auc=r['roc_auc']-b['roc_auc'],
                             S2_ap=b['average_precision'],frequency_ap=r['average_precision'],delta_ap=r['average_precision']-b['average_precision'],
                             best_iteration=r['best_iteration'],reference_best_iteration=b['best_iteration'],training_seconds=r['training_seconds'],
                             train_validation_gap=r['outer_training_auc']-r['roc_auc']))
            convs.append(dict(seed=seed,fold=r['fold'],**{k:r[k] for k in ['best_iteration','evaluated_rounds','round_ratio','early_stopping_triggered','cap_limited','convergence_status','approx_peak_rss_mib','minimum_available_mib']}))
            for d in r['encoding_diagnostics']:diagnostics.append(dict(seed=seed,fold=r['fold'],**d))
            gains=r['outer_model']['feature_importance_gain'];total=sum(gains.values())
            for f,gain in gains.items():importance.append(dict(seed=seed,fold=r['fold'],feature=f,gain=gain,gain_fraction=gain/total if total else 0))
    summary=dict(seeds=results,selected_columns=protocol['selected_columns'],selection=decide(results,allrows,protocol),
                 limitations='Hai seeds không độc lập, outer folds đã được quan sát. Practical criteria không phải statistical significance test. Gain importance không chứng minh OOF benefit.')
    save_json(OUT/'experiment_summary.json',summary)
    if not flat:return summary
    pd.DataFrame(flat).to_csv(OUT/'fold_results.csv',index=False)
    pd.DataFrame(convs).to_csv(OUT/'convergence_diagnostics.csv',index=False)
    pd.DataFrame(importance).to_csv(OUT/'feature_importance.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/'encoding_diagnostics.csv',index=False)
    text='# A0 S2 original vs A1 train-only LOO frequency\n\n| Seed | Fold | A0 AUC | A1 AUC | Delta AUC | A0 AP | A1 AP | Delta AP |\n|---|---:|---:|---:|---:|---:|---:|---:|\n'
    for r in flat:text+=f"| {r['seed']} | {r['fold']} | {r['S2_auc']:.8f} | {r['frequency_auc']:.8f} | {r['delta_auc']:+.8f} | {r['S2_ap']:.8f} | {r['frequency_ap']:.8f} | {r['delta_ap']:+.8f} |\n"
    for seed,s in results.items():
        text+=f"\nSeed {seed}: mean AUC A0/A1={s['A0']['mean_cv_auc']:.8f}/{s['A1']['mean_cv_auc']:.8f}; mean delta={s['comparison']['delta_mean_cv_auc']:+.8f}; pooled delta={s['comparison']['delta_pooled_oof_auc']:+.8f}; mean AP delta={s['comparison']['mean_ap_difference']:+.8f}; tăng {s['comparison']['folds_improved']}/3 folds. Gap A0/A1={s['A0']['mean_train_validation_auc_gap']:.6f}/{s['A1']['mean_train_validation_auc_gap']:.6f}.\n"
    text+='\nSelection: '+str(summary['selection'])+'\n\n'+summary['limitations']+'\n'
    (OUT/'model_comparison.md').write_text(text,encoding='utf-8')
    import matplotlib.pyplot as plt
    data=pd.DataFrame(flat);fig,axes=plt.subplots(1,len(results),figsize=(6*len(results),4),squeeze=False)
    for ax,(seed,g) in zip(axes.flat,data.groupby('seed')):
        ax.bar(g.fold,g.delta_auc,color=['#2563eb' if v>0 else '#dc2626' for v in g.delta_auc]);ax.axhline(0,color='gray',linewidth=1)
        ax.axhline(.0005,color='green',linestyle=':',label='Ngưỡng mean delta mỗi seed')
        ax.set(title=f'Seed {seed}',xticks=[1,2,3],xlabel='Outer fold',ylabel='Delta ROC-AUC (A1−A0)');ax.legend()
    fig.tight_layout();fig.savefig(OUT/'paired_delta_auc.png',dpi=140);plt.close(fig)
    return summary
