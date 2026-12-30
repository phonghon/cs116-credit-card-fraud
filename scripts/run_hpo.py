"""Stage 3B: nested deterministic random search; không dùng outer labels chọn trial."""
import argparse
import gc
import json
import logging
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import ROOT,load_config,load_data,fit_schema,transform,save_json,sha256
from scripts import run_cv as cv
from src.cv_analysis import summarize,comparison_metrics
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score

OUT=ROOT/'results/evaluations/stage3b'
SPACE={'num_leaves':[15,63],'max_depth':[-1,5,6,7,8,9,10],'min_child_samples':[30,200],
       'learning_rate':[.02,.08],'colsample_bytree':[.75,1.0],'reg_lambda':[.01,20.]}
SAMPLER_SEED=731


def prepare_output(path):
    path=path.resolve()
    for protected in [ROOT/'data',ROOT/'results/models',ROOT/'results/submissions',ROOT/'results/evaluations/stage2',ROOT/'results/evaluations/stage3a']:
        if path==protected or protected in path.parents:raise ValueError('Output directory thuộc Stage cũ/dữ liệu gốc')
    default=ROOT/'results/evaluations/stage3b'
    if path!=default and path.exists() and any(path.iterdir()) and not (path/'prior_stages_snapshot.json').exists():
        raise ValueError('Output directory không rỗng và không có snapshot HPO; chọn thư mục mới')
    path.mkdir(parents=True,exist_ok=True)
    if not (path/'prior_stages_snapshot.json').exists():
        source=default/'prior_stages_snapshot.json'
        if source.exists():snapshot=cv.read_json(source)
        else:snapshot={p.relative_to(ROOT).as_posix():sha256(p) for p in ROOT.rglob('*') if p.is_file() and 'stage3b' not in p.parts and path not in p.parents and '__pycache__' not in p.parts and '.ipynb_checkpoints' not in p.parts}
        save_json(path/'prior_stages_snapshot.json',snapshot)
    return path


def candidates(base,budget,fold):
    rng=np.random.default_rng(SAMPLER_SEED+fold)
    result=[]
    for _ in range(budget):
        depth=int(rng.choice(SPACE['max_depth']))
        result.append(dict(base,num_leaves=int(rng.integers(15,min(63,2**depth) + 1)) if depth>0 else int(rng.integers(15,64)),
                           max_depth=depth,min_child_samples=int(rng.integers(30,201)),
                           learning_rate=float(np.exp(rng.uniform(np.log(.02),np.log(.08)))),
                           colsample_bytree=float(rng.uniform(.75,1.)),reg_lambda=float(np.exp(rng.uniform(np.log(.01),np.log(20.))))))
    return result


def preserve():
    snapshot=cv.read_json(OUT/'prior_stages_snapshot.json')
    changed=[p for p,h in snapshot.items() if not (ROOT/p).exists() or sha256(ROOT/p)!=h]
    save_json(OUT/'preservation.json',dict(checked=len(snapshot),unchanged=not changed,changed=changed))
    if changed:raise ValueError(f'Artifacts cũ thay đổi: {changed}')


def reference(seed):
    folder=ROOT/'results/evaluations'/('stage2' if seed==42 else 'stage3a')
    suffix='lightgbm' if seed==42 else 'lightgbm_seed2026'
    splits=dict(np.load(folder/('cv_splits.npz' if seed==42 else 'cv_splits_seed2026.npz')))
    return splits,cv.read_json(folder/f'fold_results_{suffix}.json'),pd.read_csv(folder/f'oof_{suffix}.csv')


def preflight():
    base=load_config();preserve();cv.verify_saved_run(base)
    truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud'])
    features=cv.read_json(ROOT/'results/evaluations/dataset_audit.json')['features']
    cfg=cv.read_json(ROOT/'configs/cv.json');verified={}
    for seed in [42,2026]:
        splits,rows,oof=reference(seed)
        cv.validate_splits(splits,truth.is_fraud.to_numpy())
        expected=cv.make_splits(truth.is_fraud.to_numpy(),dict(cfg,seed=seed))
        if set(splits)!=set(expected) or any(not np.array_equal(splits[k],expected[k]) for k in splits):raise ValueError('Splits khác protocol')
        checked=cv.validate_oof(oof,truth.is_fraud.to_numpy(),splits,rows)
        np.testing.assert_array_equal(oof.id,truth.id)
        for r in rows:
            if r['parameters']!=base['model'] or r['outer_schema']['features']!=features or r['inner_schema']['features']!=features:raise ValueError('Baseline params/features khác')
        verified[str(seed)]={**checked,**summarize(rows,oof)}
    save_json(OUT/'preflight.json',dict(verified=verified,features=features,versions={p:cv.metadata.version(p) for p in ['lightgbm','numpy','pandas','scikit-learn']},optuna='chưa cài',methodology='Inner vocabulary/early stopping/trial selection tách outer validation. Refit không nhận outer labels. Không phát hiện flaw nghiêm trọng trong phạm vi kiểm tra. Outer folds đã được quan sát ở Stage 2/3A, không phải test set hoàn toàn mới.'))
    return base,cfg,features


def choose_trial(rows):
    complete=[r for r in rows if r['status']=='complete']
    if not complete:raise ValueError('Không có trial thành công')
    return max(complete,key=lambda r:(r['inner_auc'],-r['trial_id']))


def search_inner(train_x,train_y,early_x,early_y,params,seed,fold,cfg):
    """Chỉ nhận inner arrays; không có outer data/labels trong trial selection."""
    rows=[]
    folder=OUT/'trials';folder.mkdir(exist_ok=True)
    for trial_id,p in enumerate(params):
        path=folder/f'seed{seed}_fold{fold}_trial{trial_id:02d}.json'
        if path.exists():
            row=cv.read_json(path)
            if row['parameters']!=p:raise ValueError('Trial checkpoint khác parameters')
        else:
            save_json(OUT/'run_state.json',dict(status='running',seed=seed,fold=fold,trial_id=trial_id,phase='inner_hpo'))
            cv.require_memory(f'seed {seed} fold {fold} trial {trial_id}',cfg['minimum_phase_available_mib'])
            row=dict(seed=seed,fold=fold,trial_id=trial_id,parameters=p)
            try:
                with cv.MemorySample() as memory:
                    trees,seconds,auc=cv.select_iterations('lightgbm',train_x,train_y,early_x,early_y,p,cfg['early_stopping_rounds'])
                row.update(status='complete',inner_auc=auc,best_iteration=trees,training_seconds=seconds,**memory.result)
            except MemoryError:raise
            except Exception as exc:
                row.update(status='failed',failure_reason=f'{type(exc).__name__}: {exc}')
                save_json(path,row);raise
            save_json(path,row)
            logging.info('seed=%d fold=%d trial=%d inner AUC=%.8f rounds=%d fit=%.1fs',seed,fold,trial_id,auc,trees,seconds)
        rows.append(row);gc.collect()
    return choose_trial(rows),rows


def fold_run(frame,y,splits,seed,fold,params,cfg):
    folder=OUT/'folds';folder.mkdir(exist_ok=True)
    path=folder/f'seed{seed}_fold{fold}.json';predpath=path.with_suffix('.npy')
    if path.exists():
        record=cv.read_json(path)
        if sha256(predpath)!=record['prediction_sha256']:raise ValueError('Prediction checkpoint thay đổi')
        return record,np.load(predpath)
    start=perf_counter()
    ti,vi,it,iv=[splits[f'{k}_{fold}'] for k in ['outer_train','outer_valid','inner_train','inner_valid']]
    cv.require_memory('trước inner preprocessing',cfg['minimum_phase_available_mib'])
    schema=fit_schema(frame.iloc[it]);tx=transform(frame.iloc[it],schema);vx=transform(frame.iloc[iv],schema)
    best,trials=search_inner(tx,y[it],vx,y[iv],params,seed,fold,cfg)
    del tx,vx;gc.collect()
    save_json(OUT/'run_state.json',dict(status='running',seed=seed,fold=fold,phase='outer_refit',selected_trial=best['trial_id']))
    cv.require_memory('outer refit',cfg['minimum_phase_available_mib'])
    outer_schema=fit_schema(frame.iloc[ti]);outer=transform(frame.iloc[ti],outer_schema);valid=transform(frame.iloc[vi],outer_schema)
    with cv.MemorySample() as memory:
        prediction,refit_seconds,train_auc=cv.refit_predict('lightgbm',outer,y[ti],valid,best['parameters'],best['best_iteration'])
    # Chỉ ở đây mới đọc outer validation labels, sau khi selection/refit/predict đã xong.
    row=dict(seed=seed,fold=fold,model='LightGBM nested HPO',selected_trial=best['trial_id'],parameters=best['parameters'],
             inner_auc=best['inner_auc'],best_iteration=best['best_iteration'],roc_auc=float(roc_auc_score(y[vi],prediction)),
             average_precision=float(average_precision_score(y[vi],prediction)),outer_training_auc=train_auc,
             training_samples=len(ti),validation_samples=len(vi),inner_schema=schema,outer_schema=outer_schema,
             inner_training_seconds=sum(r.get('training_seconds',0) for r in trials),outer_refit_seconds=refit_seconds,
             training_seconds=sum(r.get('training_seconds',0) for r in trials)+refit_seconds,wall_seconds=perf_counter()-start,
             approx_peak_rss_mib=max([memory.result['approx_peak_rss_mib']]+[r['approx_peak_rss_mib'] for r in trials if r['status']=='complete']),
             minimum_available_mib=min([memory.result['minimum_available_mib']]+[r['minimum_available_mib'] for r in trials if r['status']=='complete']))
    np.save(predpath,prediction);row['prediction_sha256']=sha256(predpath);save_json(path,row)
    del outer,valid;gc.collect()
    logging.info('OUTER seed=%d fold=%d AUC=%.8f AP=%.6f selected=%d',seed,fold,row['roc_auc'],row['average_precision'],row['selected_trial'])
    return row,prediction


def run_seed(frame,y,ids,seed,base,cfg,budget):
    splits,_,_=reference(seed);rows=[];pred=np.full(len(y),np.nan);folds=np.zeros(len(y),dtype='uint8')
    for fold in [1,2,3]:
        row,p=fold_run(frame,y,splits,seed,fold,candidates(base,budget,fold),cfg)
        idx=splits[f'outer_valid_{fold}'];pred[idx]=p;folds[idx]=fold;rows.append(row)
    oof=pd.DataFrame(dict(row_index=np.arange(len(y)),id=ids,fold=folds,y_true=y,prediction=pred))
    cv.validate_oof(oof,y,splits,rows)
    path=OUT/f'oof_lightgbm_hpo_seed{seed}.csv';oof.to_csv(path,index=False)
    cv.validate_oof(pd.read_csv(path),y,splits,rows)
    save_json(OUT/f'fold_results_seed{seed}.json',rows)
    return rows,oof


def run(args):
    base,cfg,features=preflight()
    config=dict(search_space=SPACE,sampler='deterministic random search',sampler_seed=SAMPLER_SEED,sampler_seed_rule='731 + fold; cùng candidate list giữa outer seeds',trials_per_fold=args.trials,baseline=base['model'],outer_seeds=[42,2026],early_stopping=cfg['early_stopping_rounds'],features=features,raw_sha256=sha256(ROOT/'data/raw/train.csv'),cv_source_sha256=sha256(ROOT/'scripts/run_cv.py'),common_sha256=sha256(ROOT/'src/common.py'),versions=cv.read_json(OUT/'preflight.json')['versions'],seed2026_rule='Chỉ chạy sau seed42 nếu mean và pooled AUC tăng, ít nhất 2/3 folds cải thiện; không thay đổi space/budget.')
    lock=OUT/'hpo_config.json'
    if lock.exists() and cv.read_json(lock)!=config:raise ValueError('Config khác checkpoint; không trộn trials')
    save_json(lock,config)
    save_json(OUT/'resource_audit.json',dict(before=cv.resources(),guards={k:cfg[k] for k in ['minimum_start_available_mib','minimum_phase_available_mib']},threads=2))
    cv.require_memory('HPO trước load',cfg['minimum_start_available_mib'])
    train,test,sample=load_data();del test,sample;gc.collect()
    frame=train[features].copy();y=train.is_fraud.astype('uint8').to_numpy();ids=train.id.to_numpy();del train;gc.collect()
    from src.hpo_reporting import report
    for seed in ([42,2026] if args.seed=='auto' else [int(args.seed)]):
        if seed==2026:
            if not (OUT/'fold_results_seed42.json').exists():raise ValueError('Phải hoàn tất seed42 trước seed2026')
            summary=report(OUT)
            if not summary['seeds']['42']['promising']:
                logging.info('Không tiếp tục seed2026: seed42 chưa đạt điều kiện đã định trước');break
            cv.require_memory('trước seed2026',cfg['minimum_start_available_mib'])
        run_seed(frame,y,ids,seed,base['model'],cfg,args.trials);report(OUT);preserve()
    save_json(OUT/'run_state.json',dict(status='complete',completed_seeds=[seed for seed in [42,2026] if (OUT/f'fold_results_seed{seed}.json').exists()],after=cv.resources()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--seed',choices=['auto','42','2026'],default='auto');parser.add_argument('--trials',type=int,default=12);parser.add_argument('--output-dir',type=Path,default=OUT);args=parser.parse_args()
    if not 1<=args.trials<=12:parser.error('Budget phải trong [1,12] mỗi outer fold')
    OUT=prepare_output(args.output_dir)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',handlers=[logging.FileHandler(OUT/'run_log.txt',encoding='utf-8'),logging.StreamHandler()],force=True)
    try:run(args)
    except Exception as exc:
        state=cv.read_json(OUT/'run_state.json') if (OUT/'run_state.json').exists() else dict(phase='preflight')
        state.update(status='blocked_memory' if isinstance(exc,MemoryError) else 'failed',error=f'{type(exc).__name__}: {exc}',resources=cv.resources());save_json(OUT/'run_state.json',state)
        logging.exception('HPO dừng, giữ checkpoints');sys.exit(2 if isinstance(exc,MemoryError) else 1)
