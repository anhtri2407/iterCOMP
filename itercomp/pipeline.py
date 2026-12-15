import time
from .data import render
from .metrics import score


def run_example(example, method, llm, retriever, weight=0.6, percentile=90, max_iterations=5):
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
    elif method in ('single', 'itercomp'):
        prepared = retriever.prepare(segments)
        selected_indices = set()
        query = example.question
        for step in range(max_iterations if method == 'itercomp' else 1):
            indices = retriever.rank(query, prepared, weight, percentile)
            new_count = len(set(indices) - selected_indices)
            selected_indices.update(indices)
            selected = [s for i, s in enumerate(segments) if i in selected_indices]
            item = {'iteration': step + 1, 'query': query, 'new_candidates': new_count,
                    'selected_total': len(selected_indices)}
            if method == 'itercomp':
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
            'raw_tokens': raw_tokens, 'context_tokens': compressed_tokens,
            'compression_ratio': compressed_tokens / raw_tokens if raw_tokens else 0,
            'tokenizer': 'bge-m3', 'elapsed_seconds': round(time.perf_counter() - start, 3),
            'usage': {k: llm.usage[k] - usage_before[k] for k in usage_before},
            'selected': [{'document': s.document, 'sentence': s.sentence, 'title': s.title,
                          'text': s.text, 'supporting_document': s.supporting} for s in selected],
            'trace': trace}
