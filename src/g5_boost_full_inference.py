"""M20.5 sealed, self-trained G5 + exact A1 correction inference. No fitting."""
import json
import importlib.metadata as metadata
from pathlib import Path
import joblib
import numpy as np
import lightgbm as lgb
from src.common import ROOT, sha256
from src.glm_initialized_lightgbm import FEATURES, probability
from src.per_value_hierarchical_te import validate_frame
from src.plain_joint_glm import ARMS, REGISTRY, model_parameters, fixed_ensemble
from src.b3_full_inference import select_rounds, validate_submission, prediction_stats


class G5BoostBundle:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.manifest = json.loads((self.folder/'model_bundle_manifest.json').read_text(encoding='utf8'))
        m = self.manifest
        if not m['complete'] or not m['self_trained'] or m['train_rows'] != 699960:
            raise ValueError('Unsealed or incorrect full training scope')
        for name, h in m['files'].items():
            if sha256(self.folder/name) != h:
                raise ValueError('Corrupt bundle component: '+name)
        protocol = json.loads((self.folder/'frozen_protocol.json').read_text(encoding='utf8'))
        if sha256(self.folder/'frozen_protocol.json') != m['protocol_sha256']:
            raise ValueError('Protocol identity mismatch')
        for name, version in protocol['versions'].items():
            if metadata.version(name) != version:
                raise ValueError('Dependency version mismatch: '+name)
        for name, h in protocol['sources'].items():
            if name.startswith('src/') and sha256(ROOT/name) != h:
                raise ValueError('Source mismatch: '+name)
        if protocol['g5'] != ARMS['G5'] or protocol['registry'] != REGISTRY:
            raise ValueError('Wrong G5 representation')
        self.wide = joblib.load(self.folder/'wide_encoder.joblib')
        self.tree = joblib.load(self.folder/'tree_encoder.joblib')
        self.design, self.glm = joblib.load(self.folder/'glm.joblib')
        self.booster = lgb.Booster(model_file=str(self.folder/'booster.txt'))
        self.rounds = m['selected_rounds']
        if self.wide.smoothing != 50 or self.tree.variant != 'C0' or self.design.arm != 'G5':
            raise ValueError('Separate m50 G5 / m20 A1 encoders required')
        if self.design.training_rows != 699960 or len(set(self.design.names)) != len(self.design.names):
            raise ValueError('GLM row/column identity mismatch')
        if self.booster.feature_name() != FEATURES or self.booster.num_trees() != self.rounds:
            raise ValueError('Wrong A1 tree feature order or selected rounds')
        for name, value in model_parameters('G5').items():
            if self.glm.get_params()[name] != value:
                raise ValueError('Wrong frozen GLM parameter: '+name)

    def predict(self, raw):
        validate_frame(raw)
        # Both encoders were fitted on permitted training only; transform never sees labels.
        expanded = self.wide.transform(raw)
        z = self.glm.decision_function(self.design.transform(raw, expanded))
        tree = self.tree.transform(raw)
        if tree.columns.tolist() != FEATURES:
            raise ValueError('Tree feature order mismatch')
        correction = self.booster.predict(tree, raw_score=True, num_iteration=self.rounds, num_threads=2)
        final = z + correction
        result = dict(glm_margin=z, glm_probability=probability(z), correction_margin=correction,
                      final_margin=final, prediction=probability(final))
        if not all(np.isfinite(v).all() for v in result.values()):
            raise ValueError('Nonfinite inference')
        return result
