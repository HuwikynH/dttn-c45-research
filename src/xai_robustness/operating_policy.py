"""Validation-only operating points; reported FPR caps are empirical, not guarantees."""
import json
from pathlib import Path

import numpy as np

MODES = {'recall_5': .05, 'recall_10': .10, 'recall_all': 1.0}


def select_threshold(observations, fpr_cap):
    if not observations or not 0 <= fpr_cap <= 1:
        raise ValueError('Provide validation observations and an FPR cap in [0,1]')
    grid = sorted(set([.5]+np.geomspace(1e-8, .01, 25).tolist()+np.arange(.01, 1, .01).round(8).tolist()))
    candidates = []
    for threshold in grid:
        recalls, fprs = [], []
        for y, probability in observations:
            y, probability = np.asarray(y), np.asarray(probability)
            if not np.isin(y, [0, 1]).all() or len(y) != len(probability) or not np.isfinite(probability).all() or not (y == 0).any() or not (y == 1).any():
                raise ValueError('Each observation needs finite probabilities and both binary classes')
            pred = probability > threshold
            recalls.append(float(pred[y == 1].mean()))
            fprs.append(float(pred[y == 0].mean()))
        if max(fprs) <= fpr_cap+1e-12:
            score = (min(recalls), float(np.mean(recalls)), -max(fprs), -float(np.mean(fprs)), threshold)
            candidates.append((score, {'threshold': threshold, 'validation_min_recall': min(recalls),
                'validation_mean_recall': float(np.mean(recalls)), 'validation_max_fpr': max(fprs),
                'validation_mean_fpr': float(np.mean(fprs)), 'fpr_cap': fpr_cap,
                'reference_recall_99_met': min(recalls) >= .99, 'feasible': True}))
    if not candidates:
        return {'feasible': False, 'fpr_cap': fpr_cap, 'reason': 'No candidate cutoff meets the validation FPR cap'}
    return max(candidates, key=lambda pair: pair[0])[1]


def selection_key(setting):
    return (setting['validation_min_recall'], setting['validation_mean_recall'],
            -setting['validation_max_fpr'], -setting['validation_mean_fpr'])


def load_profiles(bundle_path, path=None):
    from .thesis_runtime import sha256
    bundle_path = Path(bundle_path)
    local_profiles = bundle_path/'operating_profiles.json'
    if path is None:
        path = local_profiles if local_profiles.is_file() else Path(__file__).resolve().parents[2]/'configs/thesis_operating_profiles.json'
    path = Path(path)
    if not path.is_file(): return {}
    data = json.loads(path.read_text())
    return data if data.get('bundle_sha256') == sha256(bundle_path/'bundle.json') else {}
