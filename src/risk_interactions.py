"""Đúng hai row-wise interactions; không học statistics hoặc dùng target."""
import numpy as np
import pandas as pd

NEW_FEATURES=['cvv_x_newmerchant','velocity_x_count24']
REQUIRED=['cvv_retry_count','is_new_merchant','velocity_score','txn_count_last_24h']


def add_interactions(frame):
    if any(c not in frame for c in REQUIRED):raise ValueError('Thiếu một trong bốn cột nguồn đã đăng ký')
    if any(c in frame for c in NEW_FEATURES):raise ValueError('Interactions đã có; không thêm lần hai')
    for col in REQUIRED:
        if not (pd.api.types.is_numeric_dtype(frame[col]) or pd.api.types.is_bool_dtype(frame[col])):raise TypeError(f'Dtype không phù hợp: {col}')
        if not np.isfinite(frame[col].to_numpy(dtype=np.float64)).all():raise ValueError(f'NaN/Inf nguồn: {col}')
    merchant=frame['is_new_merchant']
    if not merchant.isin([False,True,0,1]).all():raise ValueError('Merchant flag phải là bool/0/1')
    out=frame.copy()
    with np.errstate(over='raise',invalid='raise'):
        out[NEW_FEATURES[0]]=frame['cvv_retry_count'].astype('float64')*merchant.astype('float64')
        out[NEW_FEATURES[1]]=frame['velocity_score'].astype('float64')*frame['txn_count_last_24h'].astype('float64')
    if not np.isfinite(out[NEW_FEATURES].to_numpy()).all():raise ValueError('Interaction NaN/Inf/overflow')
    return out
