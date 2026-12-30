"""Stage 4A2: một A1 cố định, tái sử dụng S2 CV training không sửa artifacts cũ."""
import argparse
import gc
import logging
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import ROOT,load_config,load_data,save_json,sha256
from src.risk_interactions import add_interactions,NEW_FEATURES,REQUIRED
from src import shallow_training
from scripts import run_cv as cv
from scripts.run_hpo import reference
from src.cv_analysis import summarize,comparison_metrics
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

OUT=ROOT/'results/evaluations/stage4a2'
PROTOCOL=ROOT/'configs/stage4a2_protocol.json'
ORIGINAL_INSPECT=shallow_training.inspect_model


def preserve():
    before=cv.read_json(OUT/'prior_stages_snapshot.json')
    changed=[p for p,h in before.items() if not (ROOT/p).exists() or sha256(ROOT/p)!=h]
    save_json(OUT/'preservation.json',dict(files_checked=len(before),unchanged=not changed,changed=changed))
    if changed:raise ValueError(f'Artifacts cũ thay đổi: {changed}')


def reference_s2(seed):
    splits,_,_=reference(seed)
    folder=ROOT/'results/evaluations/stage4a'
    return splits,cv.read_json(folder/f'fold_results_shallow_4_seed{seed}.json'),pd.read_csv(folder/f'oof_shallow_4_seed{seed}.csv')


def preflight(protocol):
    load_config();preserve()
    from scripts.run_stage4a import parameters
    if protocol['parameters']!=parameters(cv.read_json(ROOT/'configs/stage4_protocol.json'),'S2'):raise ValueError('S2 parameters khác')
    truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud'])
    verified={}
    for seed in [42,2026]:
        splits,rows,oof=reference_s2(seed);cv.validate_splits(splits,truth.is_fraud.to_numpy())
        expected=cv.make_splits(truth.is_fraud.to_numpy(),dict(cv.read_json(ROOT/'configs/cv.json'),seed=seed))
        if set(expected)!=set(splits) or any(not np.array_equal(expected[k],splits[k]) for k in splits):raise ValueError('Splits không khớp')
        cv.validate_oof(oof,truth.is_fraud.to_numpy(),splits,rows);np.testing.assert_array_equal(oof.id,truth.id)
        for r in rows:
            if r['parameters']!=protocol['parameters'] or r['inner_schema']['features']!=protocol['original_features'] or r['outer_schema']['features']!=protocol['original_features']:raise ValueError('Reference schema/params khác')
        verified[str(seed)]=summarize(rows,oof)
    import nbformat
    notebooks={}
    for name in ['05_shallow_lightgbm.ipynb','06_final_s2_submission.ipynb']:
        nb=nbformat.read(ROOT/'notebooks'/name,as_version=4);nbformat.validate(nb)
        notebooks[name]=dict(code_cells=sum(c.cell_type=='code' for c in nb.cells),error_outputs=sum(o.output_type=='error' for c in nb.cells if c.cell_type=='code' for o in c.outputs))
    save_json(OUT/'preflight.json',dict(valid=True,verified=verified,notebooks=notebooks,versions={p:cv.metadata.version(p) for p in ['lightgbm','pandas','numpy','scikit-learn']},methodology='Vocabulary chỉ fit inner training rồi outer training, outer labels chỉ chấm sau predict. F1/F2 deterministic row-wise không học statistics; không dùng final rounds 2249 hoặc Public LB.'))


def feature_diagnostics(frame,y,ids):
    diagnostic={c:dict(dtype=str(frame[c].dtype),minimum=float(frame[c].min()),maximum=float(frame[c].max()),missing=int(frame[c].isna().sum()),finite=bool(np.isfinite(frame[c].to_numpy(dtype=float)).all())) for c in REQUIRED+NEW_FEATURES}
    save_json(OUT/'feature_ranges.json',diagnostic)
    groups=pd.DataFrame({'cvv_retry':frame.cvv_retry_count,'new_merchant':frame.is_new_merchant,
                         'velocity_band':pd.cut(frame.velocity_score,[-np.inf,10,20,30,50,np.inf]),
                         'count_band':pd.cut(frame.txn_count_last_24h,[-np.inf,1,3,5,np.inf]),'y':y})
    rows=[]
    for seed in [42,2026]:
        _,_,oof=reference_s2(seed);np.testing.assert_array_equal(oof.id,ids)
        for kind,cols in [('cvv_merchant',['cvv_retry','new_merchant']),('velocity_count',['velocity_band','count_band'])]:
            for key,idx in groups.groupby(cols,observed=True).groups.items():
                idx=np.asarray(idx);truth=y[idx];positive=int(truth.sum());negative=len(idx)-positive
                auc=float(roc_auc_score(truth,oof.prediction.to_numpy()[idx])) if positive>=20 and negative>=20 else None
                rows.append(dict(seed=seed,group_type=kind,group=str(key),samples=len(idx),positive=positive,fraud_ratio=float(truth.mean()),reference_subgroup_auc=auc))
    pd.DataFrame(rows).to_csv(OUT/'oof_subgroup_diagnostics.csv',index=False)
    text='# Feature và OOF diagnostics trước training\n\n'
    for c,s in diagnostic.items():text+=f"- `{c}`: {s['dtype']}, range [{s['minimum']}, {s['maximum']}], missing={s['missing']}, finite={s['finite']}.\n"
    text+='\n## Subgroups S2 OOF\n\n| Seed | Group type | Group | N | Fraud | Fraud rate | Subgroup AUC |\n|---|---|---|---:|---:|---:|---:|\n'
    for r in rows:text+=f"| {r['seed']} | {r['group_type']} | {r['group']} | {r['samples']} | {r['positive']} | {r['fraud_ratio']:.6f} | {r['reference_subgroup_auc'] if r['reference_subgroup_auc'] is not None else 'Không đủ 20 mẫu mỗi lớp'} |\n"
    text+='\nBins cố định chỉ dùng mô tả, không đưa vào training. Subgroup AUC cần cả hai lớp; không so nhóm nhỏ hoặc coi subgroup AUC là global AUC. Diagnostics không được dùng chọn thêm feature, sửa ngưỡng hay search.\n'
    (OUT/'feature_diagnostics.md').write_text(text,encoding='utf-8')


def inspect_with_importance(model):
    info=ORIGINAL_INSPECT(model)
    info['feature_importance_gain']=dict(zip(model.booster_.feature_name(),model.booster_.feature_importance('gain').tolist()))
    return info


def decide(seed_results,rows,protocol):
    if set(seed_results)!={'42','2026'}:return dict(selected='A0',status='partial',reason='Chưa hoàn tất hai seeds')
    rule=protocol['selection']
    valid=all(not r['cap_limited'] and r['early_stopping_triggered'] for r in rows)
    passed=valid and all(s['comparison']['delta_mean_cv_auc']>=rule['mean_delta_auc_min_each_seed'] and s['comparison']['folds_improved']>=rule['positive_folds_min_each_seed'] and min(s['comparison']['fold_auc_differences'])>=rule['minimum_fold_delta_auc'] for s in seed_results.values())
    return dict(selected='A1' if passed else 'A0',status='improvement_candidate' if passed else 'keep_reference',convergence_valid=valid,reason='Đạt toàn bộ practical criteria' if passed else 'Không đạt toàn bộ practical criteria trên từng seed; giữ S2 nguyên bản')


def report(protocol):
    results={};flat=[];allrows=[];convs=[];importance=[]
    for seed in [42,2026]:
        path=OUT/f'fold_results_interactions_seed{seed}.json'
        if not path.exists():continue
        rows=cv.read_json(path);oof=pd.read_csv(OUT/f'oof_interactions_seed{seed}.csv');splits,base_rows,base=reference_s2(seed)
        cv.validate_oof(oof,base.y_true.to_numpy(),splits,rows)
        cmp=comparison_metrics(base,oof,base_rows,rows);a0,a1=summarize(base_rows,base),summarize(rows,oof)
        cmp['mean_ap_difference']=a1['mean_ap']-a0['mean_ap'];results[str(seed)]=dict(A0=a0,A1=a1,comparison=cmp);allrows+=rows
        for r,b in zip(rows,base_rows):
            if r['fold']!=b['fold']:raise ValueError('Fold alignment khác')
            flat.append(dict(seed=seed,fold=r['fold'],S2_auc=b['roc_auc'],FE_auc=r['roc_auc'],delta_auc=r['roc_auc']-b['roc_auc'],S2_ap=b['average_precision'],FE_ap=r['average_precision'],delta_ap=r['average_precision']-b['average_precision'],best_iteration=r['best_iteration'],reference_best_iteration=b['best_iteration'],training_seconds=r['training_seconds'],train_validation_gap=r['outer_training_auc']-r['roc_auc']))
            convs.append(dict(seed=seed,fold=r['fold'],**{k:r[k] for k in ['best_iteration','evaluated_rounds','round_ratio','early_stopping_triggered','cap_limited','convergence_status','approx_peak_rss_mib','minimum_available_mib']}))
            gains=r['outer_model']['feature_importance_gain'];total=sum(gains.values())
            for f,gain in gains.items():importance.append(dict(seed=seed,fold=r['fold'],feature=f,gain=gain,gain_fraction=gain/total if total else 0))
    summary=dict(seeds=results,selection=decide(results,allrows,protocol),limits='Hai seeds/folds không độc lập; outer samples đã được quan sát từ trước. Không significance test. F1/F2 đánh giá như một nhóm, không tách contribution nhân quả từng feature; gain importance không quyết định selection.')
    save_json(OUT/'experiment_summary.json',summary)
    if flat:
        pd.DataFrame(flat).to_csv(OUT/'fold_results.csv',index=False);pd.DataFrame(convs).to_csv(OUT/'convergence_diagnostics.csv',index=False);pd.DataFrame(importance).to_csv(OUT/'feature_importance.csv',index=False)
        text='# A0 S2 vs A1 risk interactions\n\n| Seed | Fold | S2 AUC | S2+FE AUC | Delta AUC | Delta AP |\n|---|---:|---:|---:|---:|---:|\n'
        for r in flat:text+=f"| {r['seed']} | {r['fold']} | {r['S2_auc']:.8f} | {r['FE_auc']:.8f} | {r['delta_auc']:+.8f} | {r['delta_ap']:+.8f} |\n"
        for seed,s in results.items():text+=f"\nSeed {seed}: mean AUC A0/A1={s['A0']['mean_cv_auc']:.8f}/{s['A1']['mean_cv_auc']:.8f}; mean delta={s['comparison']['delta_mean_cv_auc']:+.8f}; pooled delta={s['comparison']['delta_pooled_oof_auc']:+.8f}; mean AP delta={s['comparison']['mean_ap_difference']:+.8f}; cải thiện {s['comparison']['folds_improved']}/3 folds. Gap A0/A1={s['A0']['mean_train_validation_auc_gap']:.6f}/{s['A1']['mean_train_validation_auc_gap']:.6f}.\n"
        text+='\nSelection: '+str(summary['selection'])+'\n\n'+summary['limits']+'\n'
        (OUT/'model_comparison.md').write_text(text,encoding='utf-8')
        import matplotlib.pyplot as plt
        data=pd.DataFrame(flat);fig,axes=plt.subplots(1,len(results),figsize=(6*len(results),4),squeeze=False)
        for ax,(seed,g) in zip(axes.flat,data.groupby('seed')):
            ax.bar(g.fold,g.delta_auc,color=['#2563eb' if v>0 else '#dc2626' for v in g.delta_auc]);ax.axhline(0,color='gray',linewidth=1)
            ax.set(title=f'Seed {seed}',xticks=[1,2,3],xlabel='Outer fold',ylabel='Delta ROC-AUC (A1−A0)')
        fig.tight_layout();fig.savefig(OUT/'paired_delta_auc.png',dpi=140);plt.close(fig)
    return summary


def run(args):
    protocol=cv.read_json(PROTOCOL);preflight(protocol)
    config=dict(protocol=protocol,protocol_sha256=sha256(PROTOCOL),raw_sha256=sha256(ROOT/'data/raw/train.csv'),versions=cv.read_json(OUT/'preflight.json')['versions'],source_sha256={p:sha256(ROOT/p) for p in ['src/risk_interactions.py','src/shallow_training.py','src/common.py','scripts/run_cv.py']})
    path=OUT/'experiment_config.json'
    if path.exists() and cv.read_json(path)!=config:raise ValueError('Config/source/data khác checkpoint')
    save_json(path,config);save_json(OUT/'resource_audit.json',dict(before=cv.resources(),limits=protocol['resource_limits']))
    cv.require_memory('Stage4A2 trước load',protocol['resource_limits']['minimum_start_available_mib'])
    train,test,sample=load_data();del test,sample;gc.collect()
    original=train[protocol['original_features']];y=train.is_fraud.astype('uint8').to_numpy();ids=train.id.to_numpy();frame=add_interactions(original)
    if len(frame.columns)!=26 or not frame[protocol['original_features']].equals(original):raise ValueError('Không đúng feature set')
    if not (OUT/'feature_diagnostics.md').exists():feature_diagnostics(frame,y,ids)
    del train,original;gc.collect()
    old_out,old_fold,old_inspect=cv.OUT,cv.run_fold,shallow_training.inspect_model
    try:
        cv.OUT,cv.run_fold,shallow_training.inspect_model=OUT,shallow_training.run_fold,inspect_with_importance
        for seed in ([42,2026] if args.seed=='both' else [int(args.seed)]):
            cv.require_memory(f'A1 seed {seed}',protocol['resource_limits']['minimum_start_available_mib'])
            splits,_,_=reference_s2(seed);name=f'interactions_seed{seed}'
            cfg=dict(cv.read_json(ROOT/'configs/cv.json'),seed=seed,config_id='A1',experiment_name=name,output_dir=str(OUT),early_stopping_rounds=200)
            cv.run_experiment(name,'lightgbm',frame,y,ids,splits,protocol['parameters'],cfg);report(protocol);preserve();gc.collect()
    finally:cv.OUT,cv.run_fold,shallow_training.inspect_model=old_out,old_fold,old_inspect
    summary=report(protocol);preserve();save_json(OUT/'run_state.json',dict(status='complete' if len(summary['seeds'])==2 else 'partial_requested_subset',completed_seeds=list(summary['seeds']),after=cv.resources()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--seed',choices=['both','42','2026'],default='both');args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',handlers=[logging.FileHandler(OUT/'run_log.txt',encoding='utf-8'),logging.StreamHandler()],force=True)
    try:run(args)
    except Exception as exc:
        state=cv.read_json(OUT/'run_state.json') if (OUT/'run_state.json').exists() else dict(phase='preflight')
        state.update(status='blocked_memory' if isinstance(exc,MemoryError) else 'failed',error=f'{type(exc).__name__}: {exc}',resources=cv.resources());save_json(OUT/'run_state.json',state);logging.exception('Stage4A2 dừng, giữ checkpoints');sys.exit(2 if isinstance(exc,MemoryError) else 1)
