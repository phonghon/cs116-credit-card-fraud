"""Frequency mapping không đọc target; fit riêng từng training subset."""
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype, is_bool_dtype


class FrequencyEncoder:
    def __init__(self, columns):
        self.columns = list(columns)
        if not self.columns or len(set(self.columns)) != len(self.columns) or len(self.columns) > 3:
            raise ValueError('Cần 1–3 cột khác nhau')
        if any(c in ['id', 'is_fraud'] for c in self.columns):
            raise ValueError('Không encode identifier hoặc target')

    @property
    def new_features(self):
        return [f'{c}_loo_frequency' for c in self.columns]

    def _validate(self, frame):
        for c in self.columns:
            if c not in frame or not is_numeric_dtype(frame[c]) or is_bool_dtype(frame[c]):
                raise ValueError(f'{c}: cần numeric, không bool')
            if not np.isfinite(frame[c].to_numpy(dtype='float64')).all():
                raise ValueError(f'{c}: missing/Inf')
        if any(c in frame for c in self.new_features):
            raise ValueError('Frequency features đã tồn tại')

    def fit_transform(self, training):
        """LOO chỉ trên chính training được dùng fit; không API biến đổi LOO arbitrary rows."""
        self._validate(training)
        self.n = len(training)
        if self.n <= 1:
            raise ValueError('LOO denominator cần N > 1')
        self.counts = {c: training[c].value_counts(dropna=False) for c in self.columns}
        return self._encode(training, loo=True)

    def transform(self, validation):
        if not hasattr(self, 'counts'):
            raise ValueError('Encoder chưa fit')
        self._validate(validation)
        return self._encode(validation, loo=False)

    def _encode(self, frame, loo):
        out = frame.copy()
        for c, new in zip(self.columns, self.new_features):
            count = frame[c].map(self.counts[c]).fillna(0).to_numpy(dtype='float64')
            values = (count - 1) / (self.n - 1) if loo else count / self.n
            if not np.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all():
                raise ValueError('Frequency ngoài [0,1] hoặc không finite')
            out[new] = values
        return out


def select_columns(audit, rules):
    """Chỉ nhận unsupervised audit, không nhận target hoặc OOF scores."""
    eligible = audit.loc[audit.eligible & (audit.repeated_row_ratio >= rules['minimum_repeated_row_ratio'])]
    ordered = eligible.sort_values(['repeated_row_ratio', 'n_unique', 'feature'], ascending=[False, False, True], kind='stable')
    return ordered.feature.head(rules['maximum_columns']).tolist()
