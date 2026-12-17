import json
import tempfile
import unittest
from pathlib import Path

from itercomp.data import load_examples, parse_record, render
from itercomp.metrics import score
from itercomp.pipeline import run_example


class FakeRetriever:
    def prepare(self, segments):
        return segments

    def rank(self, question, prepared, weight, percentile):
        return [1] if question == 'Where was B born?' else [0]

    def token_count(self, text):
        return len(text.split())


class FakeGemini:
    def __init__(self):
        self.usage = dict(calls=0, input_tokens=0, output_tokens=0, thought_tokens=0)
        self.judgments = 0

    def judge(self, question, context):
        self.usage['calls'] += 1
        self.judgments += 1
        return {'answerable': self.judgments > 1, 'follow_up_question': 'Where was B born?' if self.judgments == 1 else ''}

    def answer(self, question, context):
        self.usage['calls'] += 1
        return 'Paris'


def fixture():
    return {'id': 'id', 'question': 'Where was the author of A born?', 'answer': 'Paris',
            'answer_aliases': ['City of Paris'], 'question_decomposition': [{}, {}],
            'paragraphs': [{'title': 'A', 'paragraph_text': 'A was written by B.', 'is_supporting': True},
                           {'title': 'B', 'paragraph_text': 'B was born in Paris.', 'is_supporting': True},
                           {'title': 'C', 'paragraph_text': 'C is unrelated.', 'is_supporting': False}]}


class PipelineTests(unittest.TestCase):
    def test_iterative_accumulation_and_early_stop(self):
        example = parse_record(fixture(), 'musique')
        result = run_example(example, 'itercomp', FakeGemini(), FakeRetriever())
        self.assertEqual(result['answer'], 'Paris')
        self.assertEqual(result['f1'], 1)
        self.assertEqual(len(result['trace']), 2)
        self.assertEqual([x['title'] for x in result['selected']], ['A', 'B'])
        self.assertEqual(result['usage']['calls'], 3)
        self.assertLess(result['compression_ratio'], 1)

    def test_oracle_uses_entire_supporting_documents(self):
        record = {'_id': 'a', 'question': '?', 'answer': 'Paris',
                  'context': [['A', ['First.', 'Second.']], ['B', ['Third.']]],
                  'supporting_facts': [['A', 0]]}
        example = parse_record(record, 'hotpotqa')
        result = run_example(example, 'oracle', FakeGemini(), FakeRetriever())
        self.assertEqual(len(result['selected']), 2)
        self.assertIn('Second.', render(example.segments))

    def test_metrics_and_aliases(self):
        self.assertEqual(score('The Paris!', ['Paris']), (1, 1))
        self.assertEqual(score('no', ['no answer']), (0, 0))
        self.assertEqual(score('City of Paris', ['Paris', 'City of Paris']), (1, 1))

    def test_jsonl_and_sampling(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'input.jsonl'
            rows = [dict(fixture(), id=str(i)) for i in range(10)]
            path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            one = load_examples(path, 'musique', limit=3, sample=True)
            two = load_examples(path, 'musique', limit=3, sample=True)
            self.assertEqual([x.id for x in one], [x.id for x in two])
            self.assertEqual(len(one), 3)

    def test_vimqa_parquet_and_oracle(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        record = {'id': 'vi-1', 'question': 'Ai?', 'answer': 'An', 'type': 'bridge',
                  'context': {'title': ['A', 'B'], 'sentences': [['Câu hỗ trợ.', 'Câu khác.'], ['Không liên quan.']]},
                  'supporting_facts': {'title': ['A'], 'sent_id': [0]}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'input.parquet'
            pq.write_table(pa.Table.from_pylist([record]), path)
            example = load_examples(path, 'vimqa')[0]
        self.assertEqual((example.id, example.answers), ('vi-1', ['An']))
        self.assertEqual([s.supporting for s in example.segments], [True, True, False])
        result = run_example(example, 'oracle', FakeGemini(), FakeRetriever())
        self.assertEqual([s['text'] for s in result['selected']], ['Câu hỗ trợ.', 'Câu khác.'])


if __name__ == '__main__':
    unittest.main()
