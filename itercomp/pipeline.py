import time
import numpy as np
from .data import render
from .metrics import score


def adaptive_select(scores, selected, alpha=1.0, minimum=2, maximum=5):
    remaining = [i for i in range(len(scores)) if i not in selected]
    if not remaining:
        return [], None
    values = np.asarray([scores[i] for i in remaining], dtype=float)
    threshold = float(values.mean() + alpha * values.std())
    ranked = sorted(remaining, key=lambda i: (-scores[i], i))
    count = min(max(sum(scores[i] >= threshold for i in remaining), minimum), maximum, len(remaining))
    return ranked[:count], threshold


def run_example(example, method, llm, retriever, weight=0.6, percentile=90, max_iterations=5,
                bridge_alpha=1.0, gate_threshold=0.5):
    start = time.perf_counter()
    usage_before = llm.usage.copy()
    segments = example.segments
    trace = []
    if method == 'raw':
        selected = segments
    elif method == 'oracle':
        selected = [s for s in segments if s.supporting]
        if not selected:
            raise ValueError(f'No supporting documents for {example.id}; oracle is unavailable')
    elif method in ('single', 'itercomp', 'bridgecomp'):
        prepared = retriever.prepare(segments, anchored=True) if method == 'bridgecomp' else retriever.prepare(segments)
        selected_indices = set()
        query = example.question
        for step in range(max_iterations if method in ('itercomp', 'bridgecomp') else 1):
            threshold = None
            if method == 'bridgecomp' and step:
                indices, threshold = adaptive_select(retriever.scores(query, prepared, weight), selected_indices, bridge_alpha)
            else:
                indices = retriever.rank(query, prepared, weight, percentile)
            new_count = len(set(indices) - selected_indices)
            selected_indices.update(indices)
            selected = [s for i, s in enumerate(segments) if i in selected_indices]
            item = {'iteration': step + 1, 'query': query, 'new_candidates': new_count,
                    'selected_total': len(selected_indices)}
            if method == 'bridgecomp':
                if step:
                    item['adaptive_threshold'] = threshold
                probability = llm.gate(example.question, render(selected))
                item.update(gate_probability=probability, answerable=probability >= gate_threshold)
                trace.append(item)
                if item['answerable']:
                    item['stop_reason'] = 'gate_sufficient'
                    break
                if step == max_iterations - 1:
                    item['stop_reason'] = 'max_iterations'
                    break
                if len(selected_indices) == len(segments):
                    item['stop_reason'] = 'no_remaining_candidates'
                    break
                query = llm.follow_up(example.question, render(selected)).strip()
                item['follow_up_question'] = query
                if not query:
                    item['stop_reason'] = 'empty_follow_up'
                    break
            elif method == 'itercomp':
                judgment = llm.judge(example.question, render(selected))
                item.update(judgment)
                trace.append(item)
                if judgment['answerable']:
                    break
                query = judgment['follow_up_question'].strip()
                if not query:
                    item['stop_reason'] = 'empty_follow_up'
                    break
            else:
                trace.append(item)
    else:
        raise ValueError(f'Unknown method: {method}')
    context = render(selected)
    answer = llm.answer(example.question, context)
    em, f1 = score(answer, example.answers)
    raw_context = render(segments)
    raw_tokens, compressed_tokens = retriever.token_count(raw_context), retriever.token_count(context)
    return {'id': example.id, 'question': example.question, 'gold_answers': example.answers,
            'answer': answer, 'em': em, 'f1': f1, 'method': method, 'hops': example.hops,
            'reader_usage': getattr(llm, 'last_reader_usage', None),
            'raw_tokens': raw_tokens, 'context_tokens': compressed_tokens,
            'compression_ratio': compressed_tokens / raw_tokens if raw_tokens else 0,
            'tokenizer': 'bge-m3', 'elapsed_seconds': round(time.perf_counter() - start, 3),
            'usage': {k: llm.usage[k] - usage_before[k] for k in usage_before},
            'selected': [{'document': s.document, 'sentence': s.sentence, 'title': s.title,
                          'text': s.text, 'supporting_document': s.supporting} for s in selected],
            'trace': trace}
