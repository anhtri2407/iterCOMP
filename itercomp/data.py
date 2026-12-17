import json
import random
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Segment:
    document: int
    sentence: int
    title: str
    text: str
    supporting: bool


@dataclass
class Example:
    id: str
    question: str
    answers: list[str]
    segments: list[Segment]
    hops: int | None = None


def sentence_split(text):
    # Lightweight fallback; benchmark Hotpot contexts already provide sentence boundaries.
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9"\'])', text.strip()) if s.strip()]


def parse_record(record, dataset):
    segments = []
    if dataset == 'musique':
        for i, paragraph in enumerate(record['paragraphs']):
            for j, sentence in enumerate(sentence_split(paragraph['paragraph_text'])):
                segments.append(Segment(i, j, paragraph['title'], sentence, bool(paragraph.get('is_supporting'))))
        answers = [record['answer'], *record.get('answer_aliases', [])]
        hops = len(record.get('question_decomposition', [])) or None
        id_ = record['id']
    elif dataset in ('hotpotqa', '2wiki', 'vimqa'):
        if dataset == 'vimqa':
            supporting_titles = set(record['supporting_facts']['title'])
            context = zip(record['context']['title'], record['context']['sentences'])
        else:
            supporting_titles = {item[0] for item in record.get('supporting_facts', [])}
            context = record['context']
        for i, (title, sentences) in enumerate(context):
            for j, sentence in enumerate(sentences):
                if sentence.strip():
                    segments.append(Segment(i, j, title, sentence.strip(), title in supporting_titles))
        answers = [record['answer'], *record.get('answer_aliases', [])]
        hops = None
        id_ = record.get('_id', record.get('id'))
    else:
        raise ValueError(f'Unknown dataset: {dataset}')
    if id_ is None or not segments:
        raise ValueError('Record has no ID or usable context')
    return Example(str(id_), record['question'], list(dict.fromkeys(answers)), segments, hops)


def load_examples(path, dataset, limit=None, seed=42, sample=False):
    path = Path(path)
    if path.suffix.lower() == '.parquet':
        import pyarrow.parquet as pq
        records = pq.read_table(path).to_pylist()
    else:
        with path.open(encoding='utf-8') as f:
            if path.suffix == '.jsonl':
                records = [json.loads(line) for line in f if line.strip()]
            else:
                records = json.load(f)
    if not isinstance(records, list):
        raise ValueError('Expected a JSON array or JSONL file')
    if sample:
        random.Random(seed).shuffle(records)
    if limit is not None:
        records = records[:limit]
    return [parse_record(row, dataset) for row in records]


def render(segments):
    # Preserve source order and titles so that evidence remains interpretable.
    groups = []
    last_document = None
    for s in sorted(segments, key=lambda x: (x.document, x.sentence)):
        if s.document != last_document:
            groups.append(f'[{s.title}]\n{s.text}')
            last_document = s.document
        else:
            groups[-1] += ' ' + s.text
    return '\n\n'.join(groups)
