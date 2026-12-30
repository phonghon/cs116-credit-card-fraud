"""Mixed inputs cho official TabM-mini; mọi statistics chỉ fit training representation."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import tabm
from rtdl_num_embeddings import compute_bins, PiecewiseLinearEmbeddings
from src.digit_key_target_encoder import FEATURE_NAMES

NUMERIC = ['amount_usd', 'hours_since_last_txn', 'txn_count_last_24h',
           'distance_from_home_km', 'card_age_months', 'customer_age',
           'account_balance_usd', 'cvv_retry_count', 'velocity_score',
           'time_of_day_hour', 'day_of_week', 'merchant_risk_score', 'prior_disputes']
CATEGORICAL = ['merchant_category', 'card_type', 'auth_method', 'channel', 'device_type']
BOOLEAN = ['is_foreign_transaction', 'is_new_merchant', 'used_vpn', 'ip_country_mismatch',
           'billing_shipping_mismatch', 'is_ai_generated_scam_attempt']
ORIGINAL = NUMERIC + CATEGORICAL + BOOLEAN
CONFIG = dict(arch_type='tabm-mini', k=8, n_blocks=3, d_block=256, dropout=0.1,
              activation='ReLU', d_out=1, d_embedding=16, max_bins=32,
              ple_version='B', ple_activation=False, start_scaling_init='normal',
              learning_rate=0.002, weight_decay=0.0003, precision='FP32',
              batch_size=512, fallback_batch_size=256, num_workers=0, cpu_threads=2,
              warmup_epochs=2, timed_epochs=5, learner_seed=42)


def finite(a):
    a = np.asarray(a, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError('NaN/Inf trong representation')
    return a


class FeatureAdapter:
    """Fit không nhận validation hoặc labels; TE phải cross-fit trước khi gọi."""
    def fit(self, frame, te):
        if frame.columns.tolist() != ORIGINAL or np.shape(te) != (len(frame), 18):
            raise ValueError('Feature order/count không khớp Experiment10')
        x = finite(frame[NUMERIC]); t = finite(te)
        self.num_mean, self.num_std = x.mean(0), x.std(0)
        self.te_mean, self.te_std = t.mean(0), t.std(0)
        self.num_std[self.num_std == 0] = 1
        self.te_std[self.te_std == 0] = 1
        self.constant = np.ptp(x, axis=0) == 0
        self.vocab = {c: sorted(frame[c].astype(str).unique().tolist()) for c in CATEGORICAL}
        # Unknown bucket là slot cuối, không học vocabulary từ validation/test.
        self.cardinalities = [len(self.vocab[c]) + 1 for c in CATEGORICAL]
        z = torch.as_tensor((x - self.num_mean) / self.num_std, dtype=torch.float64)
        self.bins = []
        for j in range(13):
            if self.constant[j]:
                edges = torch.tensor([-1., 0., 1.], dtype=torch.float64)
            else:
                edges = compute_bins(z[:, j:j+1], n_bins=min(32, len(frame)-1))[0]
            edges = edges.float().unique(sorted=True)
            if len(edges) < 2 or not (edges[1:] > edges[:-1]).all():
                raise ValueError('PLE edges không tăng sau chuyển FP32')
            self.bins.append(edges)
        self.fit_rows = len(frame)
        return self

    def transform(self, frame, te, representation='D2'):
        if frame.columns.tolist() != ORIGINAL or np.shape(te) != (len(frame), 18):
            raise ValueError('Schema không khớp')
        if representation not in ['D0', 'D1', 'D2']:
            raise ValueError(representation)
        x = (finite(frame[NUMERIC]) - self.num_mean) / self.num_std
        # Constant feature có nhánh deterministic; không ngoại suy validation variation.
        x[:, self.constant] = 0
        b = finite(frame[BOOLEAN])
        if not np.isin(b, [0, 1]).all():
            raise ValueError('Boolean ngoài 0/1')
        extras = b if representation == 'D0' else np.column_stack([(finite(te)-self.te_mean)/self.te_std, b])
        cat = np.column_stack([frame[c].astype(str).map({v: i for i, v in enumerate(self.vocab[c])})
                               .fillna(len(self.vocab[c])).to_numpy(dtype=np.int64) for c in CATEGORICAL])
        values = (x, extras, cat)
        if any(not np.isfinite(a).all() for a in values):
            raise ValueError('Representation không finite')
        return tuple(torch.as_tensor(np.ascontiguousarray(a), dtype=torch.long if i == 2 else torch.float32)
                     for i, a in enumerate(values))

    def schema(self):
        return dict(original_features=ORIGINAL, te_features=FEATURE_NAMES, numeric=NUMERIC,
                    categorical=CATEGORICAL, boolean=BOOLEAN, fit_rows=self.fit_rows,
                    categories=self.vocab, cardinalities_including_unknown=self.cardinalities,
                    num_mean=self.num_mean.tolist(), num_std=self.num_std.tolist(),
                    te_mean=self.te_mean.tolist(), te_std=self.te_std.tolist(),
                    constant=self.constant.tolist(), bins=[b.tolist() for b in self.bins],
                    D0_source_features=24, D1_source_features=42, D2_source_features=42,
                    D2_flat_width=13*16+18+6+sum(self.cardinalities),
                    preprocessing_scope='internal training only; TE statistics trên cross-fitted representation')


class MixedTabM(nn.Module):
    """Official EnsembleView + MiniEnsemble backbone + LinearEnsemble output.

    Adapter chỉ ghép PLE13, scalarTE18, boolean6 và one-hot5; không viết lại TabM.
    """
    def __init__(self, bins, cardinalities, representation='D2'):
        super().__init__()
        self.representation, self.cardinalities = representation, cardinalities
        self.ple = PiecewiseLinearEmbeddings(bins, 16, activation=False, version='B') if representation == 'D2' else None
        chunks = ([16]*13 if self.ple is not None else [1]*13) + ([1]*18 if representation != 'D0' else []) + [1]*6 + cardinalities
        self.view = tabm.EnsembleView(k=8)
        self.backbone = tabm.make_tabm_backbone(d_in=sum(chunks), n_blocks=3, d_block=256,
                    dropout=.1, activation='ReLU', k=8, arch_type='tabm-mini',
                    start_scaling_init='normal', start_scaling_init_chunks=chunks)
        self.output = tabm.LinearEnsemble(256, 1, k=8)

    def forward(self, numeric, scalar, categorical):
        numeric = numeric if self.ple is None else self.ple(numeric).flatten(1)
        onehot = [F.one_hot(categorical[:, i], c).to(numeric.dtype) for i, c in enumerate(self.cardinalities)]
        x = torch.cat([numeric, scalar, *onehot], dim=1)
        return self.output(self.backbone(self.view(x)))


def headwise_bce(logits, labels):
    if logits.ndim != 3 or logits.shape[1:] != (8, 1):
        raise ValueError(f'Expected [B,8,1], got {tuple(logits.shape)}')
    return F.binary_cross_entropy_with_logits(logits.squeeze(-1), labels[:, None].expand(-1, 8))


def probabilities(logits):
    return logits.sigmoid().mean(dim=1).squeeze(-1)


def resource_violation(available, rss, gpu_reserved, elapsed):
    if available < 2*1024**3:
        return 'Available system RAM < 2 GiB'
    if rss > 3*1024**3:
        return 'Process tree RSS > 3 GiB'
    if gpu_reserved > 4.5*1024**3:
        return 'GPU memory > 4.5 GiB'
    if elapsed >= 45*60:
        return 'Pilot active runtime >= 45 phút'
    return None
