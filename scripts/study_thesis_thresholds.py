#!/usr/bin/env python3
"""Train-only edge quantiles, validation selection, then locked test evaluation.

No training. One fixed intervention per model/split/scenario is reused across
filters and classification thresholds; this is not an adaptive defense benchmark.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import numpy as np
import torch

from xai_robustness.metrics import classification_metrics
from xai_robustness.thesis_experiments import fixed_lab
from xai_robustness.thesis_runtime import tensor_digest, _attack, attention_profiles, compare_profiles, sha256

FILTERS = ('none', 'q80', 'q90', 'q95', 'q99')
CUTOFFS = (.3, .5, .7, .9)
SCENARIOS = ('clean', 'edge_cross', 'linf_m', 'explain_m')


def metrics(y, probability, cutoff, clean_probability):
    pred = probability > cutoff
    targets = (y == 1) & (clean_probability > cutoff)
    return {**classification_metrics(y, pred), 'fpr': float(pred[y == 0].mean()),
            'false_positive': int(((y == 0) & pred).sum()),
            'false_negative': int(((y == 1) & ~pred).sum()),
            'predicted_attack_count': int(pred.sum()), 'n_detected_clean': int(targets.sum()),
            'n_evaded': int((targets & ~pred).sum()),
            'evasion_rate': float((targets & ~pred).sum()/targets.sum()) if targets.any() else None}


def select_validation(rows, models):
    selected = {}
    for name in models:
        candidates = []
        for defense in FILTERS:
            for cutoff in CUTOFFS:
                group = [r for r in rows if r['split'] == 'val' and r['model'] == name and r['defense'] == defense and r['threshold'] == cutoff]
                score = float(np.mean([r['macro_f1'] for r in group]))
                clean = next(r for r in group if r['scenario'] == 'clean')
                candidates.append((score, -clean['fpr'], -abs(cutoff-.5), defense, cutoff))
        best = max(candidates)
        selected[name] = {'defense': best[3], 'threshold': best[4], 'validation_mean_macro_f1': best[0]}
    return selected


def write_csv(path, rows):
    with Path(path).open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def run(bundle_path, out, seed=11, steps=5):
    if out.exists():
        raise ValueError('Use a new output directory; existing experiments are preserved')
    out.mkdir(parents=True)
    bundle, lab, identity = fixed_lab(bundle_path)
    models = list(bundle.meta['models'])
    design = {'bundle_sha256': sha256(bundle_path/'bundle.json'), 'models': models,
              'filters': FILTERS, 'classification_thresholds': CUTOFFS, 'scenarios': SCENARIOS,
              'attack_seed': seed, 'epsilon': .25, 'steps': steps, 'edge_budget': .05,
              'selection': 'maximize validation mean macro-F1 equally over four scenarios; tie: lower clean FPR, closer to .5, lexical filter',
              'protocol': 'fixed unprotected-model interventions; no re-optimization after filter/cutoff change',
              'scope': 'one original data split/init; one attack seed; no claim of statistical optimality',
              'split_identity': identity}
    (out/'design.json').write_text(json.dumps(design, indent=2)+'\n')
    train_x, _ = lab.data['train']
    quantiles = {}
    for name in models:
        space = bundle.meta['models'][name]['spec']['graph']
        z = train_x[:, bundle.meta['invariant_columns']] if space == 'inv' else train_x
        e = lab.edges('train', space)
        lengths = (z[e[0]]-z[e[1]]).norm(dim=-1)
        quantiles[name] = {f'q{q}': float(torch.quantile(lengths, q/100)) for q in (80, 90, 95, 99)}
        if abs(quantiles[name]['q99']-bundle.meta['models'][name]['q99_train_edge_length']) > 1e-6:
            raise ValueError('Reconstructed train q99 differs from saved bundle')
    (out/'train_quantiles.json').write_text(json.dumps(quantiles, indent=2)+'\n')
    (out/'states').mkdir()
    rows = []
    for split in ('val', 'test'):
        if split == 'test':
            selected = select_validation(rows, models)
            (out/'validation_selection.json').write_text(json.dumps(selected, indent=2)+'\n')
        x, y = lab.data[split]
        for name in models:
            model = bundle.load_model(name)
            graph_space = bundle.meta['models'][name]['spec']['graph']
            raw = lab.edges(split, graph_space)
            def forward(changed, edges):
                with torch.no_grad():
                    logits, attention = model(changed, edges, return_attention=True)
                return logits, attention
            def filtered(changed, edges, defense):
                if defense == 'none': return edges
                z = changed[:, bundle.meta['invariant_columns']] if graph_space == 'inv' else changed
                return edges[:, (z[edges[0]]-z[edges[1]]).norm(dim=-1) <= quantiles[name][defense]]
            baseline = {d: forward(x, filtered(x, raw, d)) for d in FILTERS}
            for scenario in SCENARIOS:
                torch.manual_seed(seed)
                changed, modified = _attack(bundle, model, x, raw, raw, y, scenario, .25, steps, .05, seed, model_name=name)
                if modified is None: modified = bundle.graph(changed, name)
                attack_digest = tensor_digest(changed, modified)
                for defense in FILTERS:
                    edges = filtered(changed, modified, defense)
                    logits, attention = forward(changed, edges)
                    probability = logits.softmax(-1)[:, 1].numpy()
                    clean_prob = baseline[defense][0].softmax(-1)[:, 1].numpy()
                    p0 = attention_profiles(baseline[defense][1], len(y))
                    p1 = attention_profiles(attention, len(y))
                    comps = [compare_profiles(a, b) for a, b in zip(p0, p1)]
                    valid_js = [c['js'] for c in comps if c['js'] is not None]
                    state_name = f'{split}_{name}_{scenario}_{defense}.npz'
                    np.savez_compressed(out/'states'/state_name, x=changed.numpy(), raw_edges=modified.numpy(), edges=edges.numpy(),
                        logits=logits.numpy(), attention_edges=attention[-1][0].numpy(), attention_alpha=attention[-1][1].numpy(), y=y)
                    for cutoff in CUTOFFS:
                        rows.append({'split': split, 'model': name, 'scenario': scenario, 'defense': defense, 'threshold': cutoff,
                            **metrics(y, probability, cutoff, clean_prob),
                            'mean_js': float(np.mean(valid_js)) if valid_js else None,
                            'mean_top3_jaccard': float(np.mean([c['top3_jaccard'] for c in comps])),
                            'unavailable_attention_comparisons': len(y)-len(valid_js),
                            'raw_directed_edges': modified.shape[1], 'effective_directed_edges': edges.shape[1],
                            'feature_values_changed': int((changed != x).sum()),
                            'fixed_intervention_sha256': attack_digest, 'state_file': state_name,
                            'state_sha256': sha256(out/'states'/state_name)})
                print(f'{split} {name} {scenario}: real forwards complete', flush=True)
    write_csv(out/'sweep.csv', rows)
    locked = [r for r in rows if r['split'] == 'test' and r['defense'] == selected[r['model']]['defense'] and r['threshold'] == selected[r['model']]['threshold']]
    write_csv(out/'locked_test.csv', locked)
    (out/'manifest.json').write_text(json.dumps({'status': 'complete', 'rows': len(rows),
        'states': len(list((out/'states').glob('*.npz'))), 'bundle_sha256': design['bundle_sha256'],
        'files': {p.name: sha256(p) for p in out.iterdir() if p.is_file()}, 'script_sha256': sha256(Path(__file__))}, indent=2)+'\n')
    return verify(bundle_path, out)


def verify(bundle_path, out):
    """Independently reload every saved invocation; also recompute train thresholds."""
    bundle, lab, identity = fixed_lab(bundle_path)
    design = json.loads((out/'design.json').read_text())
    manifest = json.loads((out/'manifest.json').read_text())
    if identity != design['split_identity'] or sha256(bundle_path/'bundle.json') != design['bundle_sha256']:
        raise ValueError('Source data/split/bundle identity mismatch')
    for name, digest in manifest['files'].items():
        if sha256(out/name) != digest: raise ValueError('Study output modified: '+name)
    rows = list(csv.DictReader((out/'sweep.csv').open()))
    expected_rows = len(design['models'])*2*len(FILTERS)*len(CUTOFFS)*len(SCENARIOS)
    if len(rows) != expected_rows or len({(r['split'], r['model'], r['scenario'], r['defense'], r['threshold']) for r in rows}) != expected_rows:
        raise ValueError('Missing or repeated threshold comparisons')
    quantiles = json.loads((out/'train_quantiles.json').read_text())
    train_x, _ = lab.data['train']
    for name, values in quantiles.items():
        space = bundle.meta['models'][name]['spec']['graph']
        z = train_x[:, bundle.meta['invariant_columns']] if space == 'inv' else train_x
        e = lab.edges('train', space)
        lengths = (z[e[0]]-z[e[1]]).norm(dim=-1)
        for key, recorded in values.items():
            if abs(float(torch.quantile(lengths, int(key[1:])/100))-recorded) > 1e-6:
                raise ValueError('Threshold did not come from train edges')
    converted = [{**r, 'threshold': float(r['threshold']), 'macro_f1': float(r['macro_f1']), 'fpr': float(r['fpr'])} for r in rows]
    if select_validation(converted, design['models']) != json.loads((out/'validation_selection.json').read_text()):
        raise ValueError('Validation selection mismatch')
    max_error, checked = 0., set()
    baseline_cache, profile_cache, attack_digests = {}, {}, {}
    for r in rows:
        name, split, defense = r['model'], r['split'], r['defense']
        if r['state_file'] in checked: continue
        path = out/'states'/r['state_file']
        if sha256(path) != r['state_sha256']: raise ValueError('State hash mismatch')
        with np.load(path, allow_pickle=False) as a:
            x, raw, edges = [torch.from_numpy(a[k]) for k in ('x', 'raw_edges', 'edges')]
            if not np.array_equal(a['y'], lab.data[split][1]): raise ValueError('Evaluation labels changed')
            digest = tensor_digest(x, raw)
            key = (split, name, r['scenario'])
            if digest != r['fixed_intervention_sha256'] or digest != attack_digests.setdefault(key, digest):
                raise ValueError('Filters received different attacked inputs')
            z = x[:, bundle.meta['invariant_columns']] if bundle.meta['models'][name]['spec']['graph'] == 'inv' else x
            expected = raw if defense == 'none' else raw[:, (z[raw[0]]-z[raw[1]]).norm(dim=-1) <= quantiles[name][defense]]
            if not torch.equal(edges, expected): raise ValueError('Purification mismatch')
            with torch.no_grad(): logits, attention = bundle.load_model(name)(x, edges, return_attention=True)
            err = max(float(np.max(np.abs(logits.numpy()-a['logits']))), float(np.max(np.abs(attention[-1][1].numpy()-a['attention_alpha']))))
            if err > 1e-6 or not np.array_equal(attention[-1][0].numpy(), a['attention_edges']): raise ValueError('Checkpoint outputs differ')
            max_error = max(max_error, err)
            ck = (split, name, defense)
            profiles = attention_profiles(attention, len(a['y']))
            if r['scenario'] == 'clean':
                baseline_cache[ck] = logits.softmax(-1)[:, 1].numpy()
                profile_cache[ck] = profiles
            comparisons = [compare_profiles(v, w) for v, w in zip(profile_cache[ck], profiles)]
            valid_js = [v['js'] for v in comparisons if v['js'] is not None]
            expected_js = float(np.mean(valid_js)) if valid_js else None
            expected_jaccard = float(np.mean([v['top3_jaccard'] for v in comparisons]))
            group = [v for v in rows if v['state_file'] == r['state_file']]
            if sorted(float(v['threshold']) for v in group) != list(CUTOFFS):
                raise ValueError('Missing classification threshold')
            for v in group:
                if (expected_js is None) != (v['mean_js'] == '') or (expected_js is not None and not np.isclose(expected_js, float(v['mean_js']), atol=1e-8)):
                    raise ValueError('JS metric mismatch')
                if not np.isclose(expected_jaccard, float(v['mean_top3_jaccard']), atol=1e-8):
                    raise ValueError('Jaccard metric mismatch')
                actual = metrics(a['y'], logits.softmax(-1)[:, 1].numpy(), float(v['threshold']), baseline_cache[ck])
                for metric, value in actual.items():
                    if value is not None and not np.isclose(value, float(v[metric]), atol=1e-8): raise ValueError('Metric mismatch: '+metric)
        checked.add(r['state_file'])
    report = {'status': 'passed', 'states_recomputed': len(checked), 'threshold_rows': len(rows),
              'max_logit_attention_error': max_error, 'train_quantiles_recomputed': True,
              'same_attacked_inputs_across_filters': True, 'validation_only_selection_verified': True}
    (out/'verification.json').write_text(json.dumps(report, indent=2)+'\n')
    return report


def report(out, destination):
    import shutil
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    destination.mkdir(parents=True, exist_ok=True)
    for name in ('design.json', 'train_quantiles.json', 'validation_selection.json', 'sweep.csv', 'locked_test.csv', 'verification.json', 'manifest.json'):
        shutil.copyfile(out/name, destination/name)
    rows = list(csv.DictReader((out/'sweep.csv').open()))
    quantiles = json.loads((out/'train_quantiles.json').read_text())
    selected = json.loads((out/'validation_selection.json').read_text())
    def row(scenario, defense, cutoff=.5):
        return next(r for r in rows if r['split'] == 'test' and r['model'] == 'gat' and r['scenario'] == scenario and r['defense'] == defense and float(r['threshold']) == cutoff)
    percent = lambda value: f'{100*float(value):.2f}'
    lines = ['# Khảo sát ngưỡng — đề tài tốt nghiệp C45, 16/11/2026', '',
        'Đã chạy thật sáu checkpoint, không train lại: train 6.999 / validation 1.501 / test 1.500 flow. '
        '960 dòng so sánh, 240 trạng thái suy luận được nạp checkpoint kiểm chứng lại, sai số logits/attention bằng 0.', '',
        'Các phân vị được tính từ graph train, đúng không gian đặc trưng từng model. '
        'Q99 tái tính khớp bundle. Ngưỡng phân loại thử 0,3 / 0,5 / 0,7 / 0,9. '
        'Chọn cấu hình bằng macro-F1 trung bình trên bốn kịch bản validation, sau đó khóa và đánh giá test.', '',
        '**Phạm vi:** một split/init và attack seed 11, epsilon 0,25, 5 bước, ngân sách cạnh 5%. '
        'Tạo can thiệp một lần bằng model không lọc rồi giữ cùng x/raw_edges qua mọi filter/cutoff. '
        'Không kết luận về attacker tối ưu lại theo từng phòng thủ. Feature PGD là stress test, chưa chuyển thành packet.', '',
        '## So sánh q80/q90/q95/q99 — GAT, ngưỡng phân loại 0,5', '',
        '| Lọc | Ngưỡng khoảng cách train | Accuracy sạch (%) | Cặp cạnh sạch bị lọc | Accuracy chèn cạnh (%) | FPR chèn cạnh (%) | JS chèn cạnh | Accuracy PGD M (%) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for defense in FILTERS:
        clean, edge, pgd = row('clean', defense), row('edge_cross', defense), row('linf_m', defense)
        distance = '—' if defense == 'none' else f'{quantiles["gat"][defense]:.6f}'
        removed = (int(clean['raw_directed_edges'])-int(clean['effective_directed_edges']))//2
        lines.append(f'| {defense} | {distance} | {percent(clean["accuracy"])} | {removed} | {percent(edge["accuracy"])} | {percent(edge["fpr"])} | {float(edge["mean_js"]):.6f} | {percent(pgd["accuracy"])} |')
    lines += ['', 'Q99 lọc nhẹ hơn q80 trên train; không có nghĩa luôn tốt hơn. Trong phép thử này các mức lọc đều giảm tác động chèn cạnh xa. '
        'Q99 ở GAT có FPR bằng 0 trong ca đó, nhưng không giải quyết PGD M. Phân vị train không cam kết giữ đúng 99% cạnh test.', '',
        '## Ngưỡng phân loại 0,5 và 0,7 — GAT, không lọc', '',
        '| Kịch bản | Ngưỡng | Accuracy (%) | Recall attack (%) | FPR (%) |', '|---|---:|---:|---:|---:|']
    for scenario in ('clean', 'edge_cross', 'linf_m'):
        for cutoff in (.5, .7):
            r = row(scenario, 'none', cutoff)
            lines.append(f'| {scenario} | {cutoff} | {percent(r["accuracy"])} | {percent(r["attack_recall"])} | {percent(r["fpr"])} |')
    lines += ['', 'Ngưỡng 0,5 tương ứng quyết định hai lớp theo softmax (tie 0,5 vào benign trong code). '
        'Tăng lên 0,7 giảm báo nhầm trong ca chèn cạnh nhưng cũng làm giảm recall; không phải cách chữa mọi tấn công. '
        'Đổi cutoff chỉ đổi quyết định từ cùng logits, không đổi attention.', '',
        '## Cấu hình chọn trên validation trước khi xem test', '',
        '| Model | Lọc | Ngưỡng phân loại | Macro-F1 validation trung bình (%) |', '|---|---|---:|---:|']
    for name, setting in selected.items():
        lines.append(f'| {name} | {setting["defense"]} | {setting["threshold"]} | {percent(setting["validation_mean_macro_f1"])} |')
    lines += ['', 'Đây là lựa chọn tốt nhất trong **grid và mục tiêu đã khai báo**, không phải tối ưu toàn cục. '
        'Kết quả test của đúng các lựa chọn đã khóa nằm trong `locked_test.csv`. '
        'Dashboard vẫn giữ checkbox q99 và mặc định cutoff 0,5 để so sánh baseline; không tự đổi cấu hình theo số test.', '',
        '## Cách trả lời giảng viên', '',
        '- “Q99 là một cấu hình lọc thận trọng đã lưu từ train, em không khẳng định nó tối ưu. Em đã so q80/q90/q95/q99 trên cùng đầu vào bị can thiệp và báo cả lỗi sạch.”',
        '- “Ngưỡng phân loại có thể là 0,7. Bảng cho thấy nó đổi đánh đổi FPR/recall, nên lựa chọn phải dựa trên validation và mục tiêu vận hành.”',
        '- “Các model AT là feature-PGD AT; hiệu quả của chúng không đồng nghĩa chống mọi tấn công cấu trúc hay giữ explanation bất biến.”', '',
        '![So sánh các ngưỡng](threshold_comparison.png)', '',
        'Tái chạy: `python scripts/study_thesis_thresholds.py --out <thu_muc_moi>` trong venv PyTorch. '
        'Kiểm chứng: thêm `--verify` với thư mục kết quả cũ. Tensor đầy đủ nằm ở `artifacts/thesis_demo/threshold_study_20261116/states/` trên server. '
        'CSV/JSON kèm theo giữ đủ sáu model và tất cả kịch bản, không chỉ bảng GAT minh họa.']
    (destination/'README.md').write_text('\n'.join(lines)+'\n')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for scenario, label in [('clean', 'Clean'), ('edge_cross', 'Edge insertion'), ('linf_m', 'Feature PGD')]:
        axes[0].plot(FILTERS, [100*float(row(scenario, d)['accuracy']) for d in FILTERS], marker='o', label=label)
    axes[0].set(ylabel='Test accuracy (%)', title='GAT: filter comparison, cutoff 0.5'); axes[0].legend()
    for scenario, label in [('clean', 'Clean'), ('edge_cross', 'Edge insertion')]:
        axes[1].plot(CUTOFFS, [100*float(row(scenario, 'none', c)['fpr']) for c in CUTOFFS], marker='o', label=label+' FPR')
        axes[1].plot(CUTOFFS, [100*float(row(scenario, 'none', c)['attack_recall']) for c in CUTOFFS], marker='s', linestyle='--', label=label+' recall')
    axes[1].set(xlabel='Classification threshold', ylabel='Percent', title='GAT: FPR / recall tradeoff'); axes[1].legend(fontsize=8)
    fig.savefig(destination/'threshold_comparison.png', dpi=180); plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', type=Path, default=ROOT/'artifacts/thesis_demo/ciciot_seed6_at_20261106/bundle')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--verify', action='store_true')
    p.add_argument('--report', type=Path, help='Export compact CSV/JSON, report and chart from a completed study')
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.report:
        report(args.out, args.report)
        print('Report exported to '+str(args.report))
    else:
        print(json.dumps(verify(args.bundle, args.out) if args.verify else run(args.bundle, args.out), indent=2))
