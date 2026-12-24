"""Readable raw-feature JSON batches with evaluation labels kept separate."""
import json
import math
from pathlib import Path


def read_json_batch(path, expected_features):
    path = Path(path)
    if path.stat().st_size > 16*1024*1024:
        raise ValueError('JSON batch exceeds 16 MiB')
    def invalid_constant(value):
        raise ValueError('Non-finite JSON constant: '+value)
    data = json.loads(path.read_text(encoding='utf-8'), parse_constant=invalid_constant)
    if not isinstance(data, dict) or data.get('schema_version') != 1 or data.get('representation') != 'raw_features':
        raise ValueError('Expected schema_version=1 and representation=raw_features')
    if data.get('feature_names') != list(expected_features):
        raise ValueError('JSON feature names/order differ from the checkpoint')
    flows = data.get('flows')
    if not isinstance(flows, list) or not 20 <= len(flows) <= 5000:
        raise ValueError('JSON batch must contain 20..5000 flows')
    for index, flow in enumerate(flows):
        if not isinstance(flow, dict) or type(flow.get('flow_id')) is not int or flow['flow_id'] != index:
            raise ValueError('flow_id must equal the zero-based position in this JSON file')
        features = flow.get('features')
        if not isinstance(features, dict) or set(features) != set(expected_features):
            raise ValueError(f'Flow {index}: missing or unexpected input feature')
        for value in features.values():
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)):
                raise ValueError(f'Flow {index}: feature values must be finite numbers or null')
        label = flow.get('evaluation')
        if not isinstance(label, dict) or type(label.get('truth')) is not int or label['truth'] not in (0, 1) or not isinstance(label.get('family'), str) or not 1 <= len(label['family']) <= 128:
            raise ValueError(f'Flow {index}: supply evaluation truth (0/1) and family separately')
    return data
