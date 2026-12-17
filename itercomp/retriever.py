import numpy as np


class BGERetriever:
    def __init__(self, model_name, device='cpu', batch_size=8, max_length=512):
        from FlagEmbedding import BGEM3FlagModel
        self.model = BGEM3FlagModel(model_name, use_fp16=device.startswith('cuda'), devices=device)
        self.batch_size = batch_size
        self.max_length = max_length

    def encode(self, texts):
        return self.model.encode(texts, batch_size=self.batch_size, max_length=self.max_length,
                                 return_dense=True, return_sparse=True, return_colbert_vecs=False)

    def prepare(self, segments, anchored=False):
        # The paper ranks sentence text; document titles are retained only for display.
        return self.encode([f'[{s.title.strip()}] {s.text}' if anchored and s.title and s.title.strip()
                            else s.text for s in segments])

    def rank(self, question, prepared, weight, percentile):
        scores = self.scores(question, prepared, weight)
        threshold = np.percentile(scores, percentile)
        return [i for i, value in enumerate(scores) if value >= threshold]

    def scores(self, question, prepared, weight):
        q = self.encode([question])
        dense = np.asarray(prepared['dense_vecs']) @ np.asarray(q['dense_vecs'])[0]
        sparse = np.array([self.model.compute_lexical_matching_score(q['lexical_weights'][0], w)
                           for w in prepared['lexical_weights']])
        return weight * dense + (1 - weight) * sparse

    def token_count(self, text):
        # A consistent tokenizer proxy, not Gemini's billable token count.
        return len(self.model.tokenizer.encode(text, add_special_tokens=False))
