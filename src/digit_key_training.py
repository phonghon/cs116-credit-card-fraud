"""Encoder adapter cho existing S2 phase runner; không duplicate LightGBM fitting."""
import gc
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from src.common import fit_schema,transform,save_json,sha256
from src.digit_key_target_encoder import SOURCE_COLUMNS,FEATURE_NAMES,crossfit_encode
from src import frequency_training as old
from src import shallow_training as shallow
from scripts import run_cv as cv


class ResourceBudget:
    def __init__(self,remaining_seconds=2700,max_rss_mib=2048):
        self.started=perf_counter();self.remaining=remaining_seconds;self.max_rss=max_rss_mib

    def check(self):
        s=cv.resources()
        if s['available_mib']<1024 or s['rss_mib']>self.max_rss:
            raise MemoryError(f'Digit TE guard: available={s["available_mib"]:.0f}MiB RSS={s["rss_mib"]:.0f}MiB')
        if perf_counter()-self.started>=self.remaining:
            raise TimeoutError('Experiment10 hết45 phút active wall budget; không tự mở rộng')


def prepare_phase(frame,training_indices,validation_indices,training_y,phase,check=None):
    if check:check()
    training,validation=frame.iloc[training_indices],frame.iloc[validation_indices]
    a,b,diagnostics,integrity,assign=crossfit_encode(training,training_y,validation,training_indices,validation_indices,check=check)
    tx=pd.concat([training,pd.DataFrame(a,index=training.index,columns=FEATURE_NAMES)],axis=1)
    vx=pd.concat([validation,pd.DataFrame(b,index=validation.index,columns=FEATURE_NAMES)],axis=1)
    schema=fit_schema(tx);tx,vx=transform(tx,schema),transform(vx,schema)
    diagnostics=[dict(phase=phase,**d) for d in diagnostics]
    if check:check()
    return tx,vx,schema,diagnostics,integrity,assign


def run_fold(frame,y,splits,fold,kind,parameters,config):
    """Reuse old.run_fold orchestration, shallow.inner_fit/outer_fit và native schema utilities."""
    budget=config['_budget'];budget.check()
    original_prepare=old.prepare_phase;original_fit=shallow.lgb.LGBMClassifier.fit
    integrity_files=[]
    def prepared(frame,ti,vi,columns,phase):
        if columns!=SOURCE_COLUMNS:raise ValueError('Source columns khác protocol')
        tx,vx,schema,diagnostics,integrity,assign=prepare_phase(frame,ti,vi,y[ti],phase,budget.check)
        prefix=f'seed{config["seed"]}_fold{fold}_{phase}'
        folder=Path(config['output_dir'])/'encoding_phases';folder.mkdir(exist_ok=True)
        assignments=folder/f'{prefix}_encoding_folds.npy';np.save(assignments,assign)
        path=folder/f'{prefix}_integrity.json'
        integrity.update(phase=phase,seed=config['seed'],outer_fold=fold,protocol_sha256=config['protocol_sha256'],
                         encoding_fold_assignment_path=str(assignments),encoding_fold_assignment_sha256=sha256(assignments))
        save_json(path,integrity)
        pd.DataFrame([dict(seed=config['seed'],outer_fold=fold,**d) for d in diagnostics]).to_csv(folder/f'{prefix}_diagnostics.csv',index=False)
        pd.concat([pd.read_csv(p) for p in sorted(folder.glob('*_diagnostics.csv'))],ignore_index=True).to_csv(Path(config['output_dir'])/'encoding_diagnostics.csv',index=False)
        proofs=[cv.read_json(p) for p in sorted(folder.glob('*_integrity.json'))]
        save_json(Path(config['output_dir'])/'crossfit_integrity.json',dict(valid=all(p['encoded_once'] and p['self_label_excluded'] and not p['validation_labels_available_to_encoder'] for p in proofs),
                    phase_count=len(proofs),encoder_maps_checked=5*len(proofs),proofs=proofs))
        integrity_files.append(dict(path=str(path),sha256=sha256(path)))
        return tx,vx,schema,diagnostics
    def guarded_fit(model,*args,**kwargs):
        budget.check()
        def guard_callback(env):
            if env.iteration%25==0:budget.check()
        guard_callback.order=5;guard_callback.before_iteration=True
        kwargs['callbacks']=list(kwargs.get('callbacks') or [])+[guard_callback]
        return original_fit(model,*args,**kwargs)
    try:
        old.prepare_phase=prepared;shallow.lgb.LGBMClassifier.fit=guarded_fit
        row,prediction=old.run_fold(frame,y,splits,fold,kind,parameters,dict(config,frequency_columns=SOURCE_COLUMNS))
        row['digit_integrity_files']=integrity_files
        row['encoded_feature_count']=18;row['total_feature_count']=42
        budget.check()
        return row,prediction
    finally:
        old.prepare_phase=original_prepare;shallow.lgb.LGBMClassifier.fit=original_fit
        gc.collect()
