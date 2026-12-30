"""Paired OOF reporting Experiment10; không thay protocol hoặc train thêm."""
import pandas as pd
from src.common import ROOT,save_json,sha256
from src.cv_analysis import summarize,comparison_metrics
from scripts.run_stage4a2 import reference_s2,decide
from scripts import run_cv as cv

OUT=ROOT/'results/evaluations/experiment10_digit_te'


def verify_integrity_record(row):
    for f in row['digit_integrity_files']:
        if sha256(f['path'])!=f['sha256']:raise ValueError('Phase integrity checksum khác')
        p=cv.read_json(f['path'])
        if sha256(p['encoding_fold_assignment_path'])!=p['encoding_fold_assignment_sha256']:raise ValueError('Encoder assignment checksum khác')
        if not p['encoded_once'] or not p['self_label_excluded']:raise ValueError('Cross-fitting không hợp lệ')


def report(protocol):
    results={};flat=[];rows_all=[];importance=[];conv=[]
    for seed in [42,2026]:
        path=OUT/f'fold_results_digit_te_seed{seed}.json'
        if not path.exists():continue
        rows=cv.read_json(path);oof=pd.read_csv(OUT/f'oof_digit_te_seed{seed}.csv')
        splits,brows,base=reference_s2(seed);cv.validate_oof(oof,base.y_true.to_numpy(),splits,rows)
        cmp=comparison_metrics(base,oof,brows,rows);a0,a1=summarize(brows,base),summarize(rows,oof)
        cmp['mean_ap_difference']=a1['mean_ap']-a0['mean_ap'];cmp['worst_fold_delta_auc']=min(cmp['fold_auc_differences'])
        results[str(seed)]=dict(A0=a0,A1=a1,comparison=cmp);rows_all+=rows
        for r,b in zip(rows,brows):
            verify_integrity_record(r)
            if r['fold']!=b['fold']:raise ValueError('Paired fold khác')
            flat.append(dict(seed=seed,fold=r['fold'],S2_auc=b['roc_auc'],digit_te_auc=r['roc_auc'],delta_auc=r['roc_auc']-b['roc_auc'],S2_ap=b['average_precision'],digit_te_ap=r['average_precision'],delta_ap=r['average_precision']-b['average_precision'],
                             best_iteration=r['best_iteration'],reference_best_iteration=b['best_iteration'],train_validation_gap=r['outer_training_auc']-r['roc_auc'],training_seconds=r['training_seconds'],wall_seconds=r['wall_seconds']))
            conv.append(dict(seed=seed,fold=r['fold'],**{k:r[k] for k in ['best_iteration','evaluated_rounds','early_stopping_triggered','cap_limited','convergence_status','approx_peak_rss_mib','minimum_available_mib']}))
            gains=r['outer_model']['feature_importance_gain'];total=sum(gains.values())
            importance.extend(dict(seed=seed,fold=r['fold'],feature=f,gain=g,gain_fraction=g/total if total else 0) for f,g in gains.items())
    decision=decide(results,rows_all,protocol)
    if decision['selected']=='A1':decision['reason']='Đạt practical gate trên từng seed; chỉ improvement_candidate, chưa promote final model'
    summary=dict(seeds=results,selection=decision,features=42,encoded_features=18,protocol_revision=protocol['revision'],
                 limits='Hai seeds không độc lập; outer folds đã được quan sát. Practical gate không significance test. Feature importance không chứng minh standalone gain; không causal attribution từng key.')
    save_json(OUT/'experiment_summary.json',summary)
    if not flat:return summary
    pd.DataFrame(flat).to_csv(OUT/'fold_results.csv',index=False);pd.DataFrame(conv).to_csv(OUT/'convergence_diagnostics.csv',index=False);pd.DataFrame(importance).to_csv(OUT/'feature_importance.csv',index=False)
    text='# S2 original vs S2 +18 Digit-key TE\n\n| Seed | Fold | S2 AUC | A1 AUC | Delta AUC | S2 AP | A1 AP | Delta AP |\n|---|---:|---:|---:|---:|---:|---:|---:|\n'
    for r in flat:text+=f"| {r['seed']} | {r['fold']} | {r['S2_auc']:.8f} | {r['digit_te_auc']:.8f} | {r['delta_auc']:+.8f} | {r['S2_ap']:.8f} | {r['digit_te_ap']:.8f} | {r['delta_ap']:+.8f} |\n"
    for seed,s in results.items():
        text+=f"\nSeed{seed}: mean AUC A0/A1 {s['A0']['mean_cv_auc']:.8f}/{s['A1']['mean_cv_auc']:.8f}, std A1 {s['A1']['std_cv_auc']:.8f}, pooled A1 {s['A1']['pooled_oof_auc']:.8f}; mean delta {s['comparison']['delta_mean_cv_auc']:+.8f}, pooled delta {s['comparison']['delta_pooled_oof_auc']:+.8f}, positive folds {s['comparison']['folds_improved']}/3, worst delta {s['comparison']['worst_fold_delta_auc']:+.8f}. Mean AP {s['A1']['mean_ap']:.8f}, pooled AP {s['A1']['pooled_oof_ap']:.8f}, delta mean AP {s['comparison']['mean_ap_difference']:+.8f}. Gap A0/A1 {s['A0']['mean_train_validation_auc_gap']:.6f}/{s['A1']['mean_train_validation_auc_gap']:.6f}.\n"
    text+='\nDecision: '+str(decision)+'\n\n'+summary['limits']+'\n'
    (OUT/'model_comparison.md').write_text(text,encoding='utf-8')
    import matplotlib.pyplot as plt
    data=pd.DataFrame(flat);fig,axes=plt.subplots(1,len(results),figsize=(6*len(results),4),squeeze=False,sharey=True)
    for ax,(seed,g) in zip(axes.flat,data.groupby('seed')):
        ax.bar(g.fold,g.delta_auc,color=['#2563eb' if v>0 else '#dc2626' for v in g.delta_auc]);ax.axhline(0,color='gray');ax.set(title=f'Seed {seed}',xticks=[1,2,3],xlabel='Outer fold',ylabel='Delta ROC-AUC (A1−A0)')
    fig.tight_layout();fig.savefig(OUT/'paired_delta_auc.png',dpi=140);plt.close(fig)
    return summary
