#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def read_rows(path):
    with Path(path).open(encoding='utf-8') as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        raise ValueError(f'No results in {path}')
    return rows


def summarize(path):
    rows = read_rows(path)
    n = len(rows)
    mean = lambda key: sum(r[key] for r in rows) / n
    raw = sum(r['raw_tokens'] for r in rows)
    context = sum(r['context_tokens'] for r in rows)
    reader_tokens = [r.get('reader_usage', {}).get('input_tokens') if r.get('reader_usage') else None for r in rows]
    reader_total = sum(reader_tokens) if all(t is not None for t in reader_tokens) else None
    return {'file': str(path), 'method': rows[0]['method'], 'n': n,
            'EM (%)': round(100 * mean('em'), 2), 'F1 (%)': round(100 * mean('f1'), 2),
            'reader_input_tokens': reader_total,
            'mean_reader_input_tokens': round(reader_total / n, 2) if reader_total is not None else None,
            'reader_usage_available': sum(t is not None for t in reader_tokens),
            'bge_raw_context_tokens': raw, 'bge_selected_context_tokens': context,
            'bge_mean_raw_context_tokens': round(raw / n, 2),
            'bge_mean_selected_context_tokens': round(context / n, 2),
            'bge_context_ratio': round(context / raw, 4) if raw else 0,
            'bge_mean_example_ratio': round(mean('compression_ratio'), 4),
            'mean_seconds': round(mean('elapsed_seconds'), 2),
            'mean_iterations': round(sum(len(r['trace']) for r in rows) / n, 2),
            'api_calls': sum(r['usage']['calls'] for r in rows),
            'api_input_tokens': sum(r['usage']['input_tokens'] for r in rows),
            'api_output_tokens': sum(r['usage']['output_tokens'] for r in rows),
            'api_thought_tokens': sum(r['usage'].get('thought_tokens', 0) for r in rows)}


def compare_reader_tokens(path, baseline_path):
    rows, baseline = read_rows(path), read_rows(baseline_path)
    def index(items):
        result = {r['id']: r for r in items}
        if len(result) != len(items):
            raise ValueError('Duplicate example IDs prevent a paired comparison')
        return result
    current, raw = index(rows), index(baseline)
    if any(r['method'] != 'raw' for r in baseline) or current.keys() != raw.keys():
        raise ValueError('Baseline must be raw and have exactly the same example IDs')
    for id_, row in current.items():
        other = raw[id_]
        if row['question'] != other['question'] or any(
            row.get('config', {}).get(k) is None or row['config'][k] != other.get('config', {}).get(k)
            for k in ('dataset', 'data_sha256', 'reader_model')
        ):
            raise ValueError('Baseline and result must use the same dataset, questions and reader model')
    if any(not r.get('reader_usage') or r['reader_usage'].get('input_tokens') is None
           for r in rows + baseline):
        raise ValueError('Reader input usage unavailable; rerun both files with reader usage recording')
    selected = sum(r['reader_usage']['input_tokens'] for r in rows)
    original = sum(r['reader_usage']['input_tokens'] for r in baseline)
    if not original:
        raise ValueError('Baseline reader input token count must be positive')
    return {'baseline': str(baseline_path), 'raw_reader_input_tokens': original,
            'reader_input_tokens': selected, 'reader_input_ratio': round(selected / original, 4),
            'reader_input_reduction_percent': round(100 * (1 - selected / original), 2)}


def main():
    parser = argparse.ArgumentParser(description='Summarize JSONL experiment results')
    parser.add_argument('files', nargs='+')
    parser.add_argument('--baseline-raw', help='Raw results for paired reader input token comparison')
    args = parser.parse_args()
    results = [summarize(path) for path in args.files]
    if args.baseline_raw:
        for path, result in zip(args.files, results):
            result['reader_comparison'] = compare_reader_tokens(path, args.baseline_raw)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
