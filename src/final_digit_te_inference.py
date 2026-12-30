"""Inference từ model và RiskMapping của Experiment10 đã serialize; không fit statistics."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from src.common import transform
from src.digit_key_target_encoder import make_keys,FEATURE_NAMES


def encode_inference(original,mapping,schema):
    expected=schema['features'][:-len(FEATURE_NAMES)]
    if original.columns.tolist()!=expected or schema['features']!=expected+FEATURE_NAMES:
        raise ValueError('Original/encoded feature order khác frozen schema')
    values,diagnostics=mapping.transform(make_keys(original),diagnostics=True)
    encoded=pd.concat([original,pd.DataFrame(values,index=original.index,columns=FEATURE_NAMES)],axis=1)
    return transform(encoded,schema),diagnostics


def load_predict(folder,original):
    import json
    folder=Path(folder)
    schema=json.loads((folder/'schema.json').read_text(encoding='utf-8'))
    model=joblib.load(folder/'model.joblib');mapping=joblib.load(folder/'encoder.joblib')
    matrix,diagnostics=encode_inference(original,mapping,schema)
    prediction=model.predict_proba(matrix)[:,1]
    if not np.isfinite(prediction).all() or not ((prediction>=0)&(prediction<=1)).all():raise ValueError('Probability không hợp lệ')
    return prediction,diagnostics
