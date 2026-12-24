"""Inspect saved graph tensors and remove inserted edges in a separate model replay."""
from pathlib import Path
import json
import time

import numpy as np
import torch

from .graph import edge_index_to_pairs, pairs_to_edge_index
from .thesis_runtime import ThesisBundle, attention_profiles, compare_profiles, fingerprint, sha256, tensor_digest


def saved_inputs(directory, flow, frame=None):
    directory = Path(directory)
    meta = json.loads((directory/'session.json').read_text())
    if not meta['frames']:
        raise ValueError('Wait for the baseline')
    frame = len(meta['frames'])-1 if frame is None else int(frame)
    flow = int(flow)
    if not 0 <= frame < len(meta['frames']) or not 0 <= flow < meta['source']['n_flows']:
        raise ValueError('Frame or flow index out of range')
    def load(index):
        path = directory/f'frame_{index:03}.npz'
        if sha256(path) != meta['frames'][index]['state_sha256']:
            raise ValueError('Frame evidence hash mismatch')
        with np.load(path, allow_pickle=False) as data:
            return {k: v.copy() for k, v in data.items()}
    with np.load(directory/'cohort.npz', allow_pickle=False) as data:
        cohort = {k: v.copy() for k, v in data.items()}
    if fingerprint(cohort['x'], cohort['families']) != meta['source']['batch_fingerprint']:
        raise ValueError('Cohort fingerprint mismatch')
    clean, current = load(0), load(frame)
    if not np.array_equal(clean['x'], cohort['x']) or not np.array_equal(clean['raw_edges'], cohort['original_edges']):
        raise ValueError('Baseline differs from original cohort')
    return meta, cohort, clean, current, flow, frame


def inspect_edges(directory, flow, frame=None, peer=None):
    meta, cohort, clean, current, flow, frame = saved_inputs(directory, flow, frame)
    before = edge_index_to_pairs(torch.from_numpy(clean['raw_edges']))
    after = edge_index_to_pairs(torch.from_numpy(current['raw_edges']))
    effective0 = edge_index_to_pairs(torch.from_numpy(clean['edges']))
    effective1 = edge_index_to_pairs(torch.from_numpy(current['edges']))
    neighbors = sorted({b if a == flow else a for a, b in before | after if flow in (a, b)})
    if peer is not None:
        peer = int(peer)
        if not 0 <= peer < len(cohort['y']) or peer == flow:
            raise ValueError('Choose a distinct peer in this cohort')
        neighbors = [peer]
    rows = []
    for node in neighbors:
        pair = tuple(sorted((flow, node)))
        rows.append({'pair': list(pair), 'peer': node, 'source_row': int(cohort['source_rows'][node]),
                     'truth': int(cohort['y'][node]), 'family': str(cohort['families'][node]),
                     'raw_before': pair in before, 'raw_after': pair in after,
                     'effective_before': pair in effective0, 'effective_after': pair in effective1,
                     'change': 'inserted' if pair in after-before else 'deleted' if pair in before-after else 'retained' if pair in after else 'absent'})
    return {'session': meta['id'], 'frame': frame, 'flow': flow,
            'location': 'raw_edges edge_index supplied to the model; graph similarity, not TCP connections',
            'intervention': meta['scenario'],
            'edge_origin': 'direct graph edit' if meta['scenario'].startswith('edge_') else 'graph reconstructed from features',
            'source_row': int(cohort['source_rows'][flow]),
            'neighbors_before': sum(flow in p for p in before),
            'neighbors_after': sum(flow in p for p in after),
            'features_unchanged': bool(np.array_equal(clean['x'], current['x'])),
            'inserted_total': len(after-before), 'deleted_total': len(before-after), 'edges': rows,
            'artifacts': {'baseline': 'frame_000.npz', 'current': f'frame_{frame:03}.npz',
                          'current_sha256': meta['frames'][frame]['state_sha256'],
                          'cohort_sha256': sha256(Path(directory)/'cohort.npz')},
            'method': 'direct set difference of saved raw_edges tensors; no browser state'}


def ablate_inserted_edges(bundle_path, directory, flow, frame=None, peer=None):
    meta, cohort, clean, current, flow, frame = saved_inputs(directory, flow, frame)
    before = edge_index_to_pairs(torch.from_numpy(clean['raw_edges']))
    after = edge_index_to_pairs(torch.from_numpy(current['raw_edges']))
    removed = {p for p in after-before if flow in p}
    if peer is not None:
        peer = int(peer)
        if not 0 <= peer < len(cohort['y']) or peer == flow:
            raise ValueError('Choose a distinct peer in this cohort')
        removed &= {tuple(sorted((flow, peer)))}
    if not removed:
        raise ValueError('No inserted edge to remove for this flow at this frame')
    bundle = ThesisBundle(bundle_path)
    if sha256(Path(bundle_path)/'bundle.json') != meta['source']['bundle_sha256']:
        raise ValueError('Bundle identity mismatch')
    name, threshold = meta['model'], meta['threshold']
    checkpoint = bundle.meta['models'][name]['checkpoint']
    if bundle.meta['files'][checkpoint] != meta['source']['checkpoint_sha256']:
        raise ValueError('Checkpoint identity mismatch')
    source_verified = False
    if meta['source']['kind'] == 'saved_test_batch':
        rows = cohort['source_rows']
        for key, ref in [('x', 'x'), ('y', 'y'), ('families', 'family')]:
            if not np.array_equal(cohort[key], bundle.reference[ref][rows]):
                raise ValueError('Cohort differs from bundle source records')
        source_verified = True
    model = bundle.load_model(name)
    x = torch.from_numpy(current['x'])
    def forward(raw):
        edges = bundle.effective_graph(x, raw, name, meta['defense'])
        start = time.perf_counter()
        with torch.inference_mode():
            logits, attention = model(x, edges, return_attention=True)
        ms = (time.perf_counter()-start)*1000
        return logits, attention, edges, ms
    logits1, attention1, edges1, ms1 = forward(torch.from_numpy(current['raw_edges']))
    error = float(np.max(np.abs(logits1.numpy()-current['logits'])))
    if error > 1e-6 or not np.array_equal(edges1.numpy(), current['edges']):
        raise ValueError('Checkpoint replay differs from archived attacked state')
    ae, aa = attention1[-1]
    alpha_error = float(np.max(np.abs(aa.numpy()-current['attention_alpha'])))
    if not np.array_equal(ae.numpy(), current['attention_edges']) or alpha_error > 1e-6:
        raise ValueError('Attention replay differs from archived attacked state')
    logits2, attention2, edges2, ms2 = forward(pairs_to_edge_index(after-removed))
    profiles = [attention_profiles(((torch.from_numpy(d['attention_edges']), torch.from_numpy(d['attention_alpha'])),), len(x))
                for d in [clean, current]]
    profiles.append(attention_profiles(attention2, len(x)))
    def summary(logits, profile):
        probability = logits.softmax(-1)[:, 1]
        pred = probability > threshold
        y = torch.from_numpy(cohort['y'])
        return {'attack_probability': float(probability[flow]), 'prediction': int(pred[flow]),
                'logits': logits[flow].tolist(), 'accuracy': float((pred == y).double().mean()),
                'top3': [{'id': int(i), 'weight': float(w)} for i, w in profile[flow]['top']]}
    states = [summary(torch.from_numpy(clean['logits']), profiles[0]), summary(logits1, profiles[1]), summary(logits2, profiles[2])]
    delta = states[2]['attack_probability']-states[1]['attack_probability']
    return {'status': 'complete', 'session': meta['id'], 'frame': frame, 'flow': flow, 'peer': peer,
            'truth': int(cohort['y'][flow]), 'threshold': threshold, 'removed_pairs': [list(p) for p in sorted(removed)],
            'scope': 'only inserted edges incident to selected flow, or the selected single edge; all other edits retained',
            'features_held_fixed': True, 'checkpoint_sha256': meta['source']['checkpoint_sha256'],
            'frame_sha256': meta['frames'][frame]['state_sha256'], 'source_rows_verified': source_verified,
            'baseline': states[0], 'attacked': states[1], 'ablated': states[2],
            'attack_probability_delta': delta,
            'prediction_restored_to_baseline': states[2]['prediction'] == states[0]['prediction'],
            'raw_pairs_before': len(after), 'raw_pairs_after': len(after-removed),
            'effective_pairs_before': len(edge_index_to_pairs(edges1)), 'effective_pairs_after': len(edge_index_to_pairs(edges2)),
            'xai': {'baseline_to_attack': compare_profiles(profiles[0][flow], profiles[1][flow]),
                    'attack_to_ablation': compare_profiles(profiles[1][flow], profiles[2][flow]),
                    'baseline_to_ablation': compare_profiles(profiles[0][flow], profiles[2][flow])},
            'replay': {'max_logit_error': error, 'max_attention_error': alpha_error,
                       'attacked_forward_ms': ms1, 'ablated_forward_ms': ms2,
                       'ablated_input_sha256': tensor_digest(x, edges2),
                       'ablated_output_sha256': tensor_digest(logits2, attention2[-1][0], attention2[-1][1])},
            'interpretation': 'conditional effect of this removal; not proof that attention is a complete causal explanation',
            'analysis_source_sha256': sha256(Path(__file__)), 'original_session_unchanged': True}
