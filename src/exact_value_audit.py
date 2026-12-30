"""Unsupervised audit: chỉ đọc feature columns, không tải nhãn hoặc ID."""
from decimal import Decimal
import gc
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype, is_bool_dtype
from src.common import ROOT, save_json
from src.frequency_encoding import select_columns


def canonical_decimal(token):
    return str(Decimal(token).normalize())


def audit_exact_values(features, rules, output):
    if any(c in ['id', 'is_fraud'] for c in features):
        raise ValueError('Audit không nhận identifier hoặc target')
    header = pd.read_csv(ROOT/'data/raw/train.csv', nrows=100, usecols=features)
    rows, histograms = [], []
    for c in features:
        dtype = header[c].dtype
        if not is_numeric_dtype(dtype) and not is_bool_dtype(dtype):
            rows.append(dict(feature=c, dtype=str(dtype), kind='native_categorical', eligible=False,
                             recommendation='Loại native categorical; giữ xử lý S2'))
            continue
        train = pd.read_csv(ROOT/'data/raw/train.csv', usecols=[c])[c]
        test = pd.read_csv(ROOT/'data/raw/test.csv', usecols=[c])[c]
        raw = pd.read_csv(ROOT/'data/raw/train.csv', usecols=[c], dtype=str, keep_default_na=False)[c]
        raw_test = pd.read_csv(ROOT/'data/raw/test.csv', usecols=[c], dtype=str, keep_default_na=False)[c]
        numeric = train.to_numpy(dtype='float64')
        vc = train.value_counts(dropna=False); n = len(train); nunique = len(vc)
        repeated = int(vc[vc >= 2].sum())
        binary = is_bool_dtype(train.dtype) or nunique <= 2
        missing = int(train.isna().sum()); inf = int(np.isinf(numeric).sum())
        if binary:
            canonical = raw; canonical_test = raw_test
            collisions = 0; precision = None
        else:
            # Chuẩn hóa lexical Decimal chỉ để audit (1.0 == 1.00); không rounding.
            mapping = {s: canonical_decimal(s) for s in raw.unique()}
            mapping_test = {s: canonical_decimal(s) for s in raw_test.unique()}
            canonical = raw.map(mapping); canonical_test = raw_test.map(mapping_test)
            collisions = max(0, canonical.nunique() - train.nunique(dropna=False))
            precision = max(max(0, -Decimal(s).as_tuple().exponent) for s in raw.unique())
        exact_counts = canonical.value_counts(dropna=False)
        exact_repeated = int(exact_counts[exact_counts >= 2].sum())
        rawset = set(canonical.unique()); testset = set(canonical_test.unique())
        kind = 'low_cardinality_binary' if binary else 'discrete_numeric' if np.equal(numeric, np.floor(numeric)).all() else 'near_unique_continuous' if nunique/n >= .9 else 'repeated_exact_numeric'
        ok = not binary and missing == 0 and inf == 0 and collisions == 0 and exact_repeated/n >= rules['minimum_repeated_row_ratio']
        rows.append(dict(feature=c, dtype=str(train.dtype), kind=kind, n_rows=n, n_unique=nunique,
                         unique_ratio=nunique/n, repeated_rows=repeated, repeated_row_ratio=repeated/n,
                         singleton_ratio=int(vc[vc == 1].sum())/n, singleton_unique_ratio=int((vc == 1).sum())/nunique,
                         max_frequency=int(vc.max()), median_unique_frequency=float(vc.median()),
                         test_n_unique=int(test.nunique(dropna=False)), train_test_unique_jaccard=len(rawset & testset)/len(rawset | testset),
                         test_row_overlap=float(canonical_test.isin(rawset).mean()), train_row_overlap=float(canonical.isin(testset).mean()),
                         missing=missing, inf=inf, test_missing=int(test.isna().sum()), test_inf=int(np.isinf(test.to_numpy(dtype=float)).sum()),
                         raw_token_unique=int(raw.nunique()), exact_decimal_unique=int(canonical.nunique()),
                         exact_repeated_row_ratio=exact_repeated/n, numeric_parser_collisions=collisions,
                         observed_max_decimal_places=precision, eligible=ok,
                         recommendation='Đủ eligibility; xếp hạng bằng train repetition' if ok else 'Loại binary' if binary else 'Không đủ eligibility/data quality'))
        for count, numvalues in vc.value_counts().sort_index().items():
            histograms.append(dict(feature=c, occurrences=int(count), unique_values=int(numvalues), rows=int(count*numvalues)))
        del train,test,raw,raw_test,canonical,canonical_test,vc,exact_counts
        gc.collect()
    audit = pd.DataFrame(rows); audit.to_csv(output/'exact_value_audit.csv', index=False)
    pd.DataFrame(histograms).to_csv(output/'exact_value_frequency_distribution.csv', index=False)
    selected = select_columns(audit, rules)
    save_json(output/'selected_columns.json', dict(columns=selected, rules=rules, labels_used=False,
              test_overlap_used_for_selection=False, note='Raw CSV exact repeats xác minh bằng Decimal; không rounding. Decimal precision mô tả quantization, không chứng minh generator.'))
    return audit, selected
