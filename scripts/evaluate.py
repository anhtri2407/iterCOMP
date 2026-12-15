#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def summarize(path):
    with Path(path).open(encoding='utf-8') as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        raise ValueError(f'No results in {path}')
    n = len(rows)
    mean = lambda key: sum(r[key] for r in rows) / n
    raw = sum(r['raw_tokens'] for r in rows)
    return {'file': str(path), 'method': rows[0]['method'], 'n': n,
            'EM (%)': round(100 * mean('em'), 2), 'F1 (%)': round(100 * mean('f1'), 2),
            'compression_ratio': round(sum(r['context_tokens'] for r in rows) / raw, 4) if raw else 0,
            'mean_example_ratio': round(mean('compression_ratio'), 4),
            'mean_seconds': round(mean('elapsed_seconds'), 2),
            'mean_iterations': round(sum(len(r['trace']) for r in rows) / n, 2),
            'api_calls': sum(r['usage']['calls'] for r in rows),
            'api_input_tokens': sum(r['usage']['input_tokens'] for r in rows),
            'api_output_tokens': sum(r['usage']['output_tokens'] for r in rows),
            'api_thought_tokens': sum(r['usage'].get('thought_tokens', 0) for r in rows)}


def main():
    parser = argparse.ArgumentParser(description='Summarize JSONL experiment results')
    parser.add_argument('files', nargs='+')
    args = parser.parse_args()
    print(json.dumps([summarize(path) for path in args.files], indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
