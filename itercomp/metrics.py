import collections
import re
import string


def normalize(text):
    text = text.lower()
    text = ''.join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r'\b(a|an|the)\b', ' ', text)
    return ' '.join(text.split())


def score(prediction, answers):
    def compare(answer):
        pred, gold = normalize(prediction), normalize(answer)
        em = float(pred == gold)
        # HotpotQA convention: yes/no/noanswer are distinct from all other answers.
        special = {'yes', 'no', 'noanswer'}
        if (pred in special or gold in special) and pred != gold:
            return em, 0.0
        pred_tokens, gold_tokens = pred.split(), gold.split()
        common = sum((collections.Counter(pred_tokens) & collections.Counter(gold_tokens)).values())
        if not pred_tokens or not gold_tokens:
            return em, float(pred_tokens == gold_tokens)
        if not common:
            return em, 0.0
        precision, recall = common / len(pred_tokens), common / len(gold_tokens)
        return em, 2 * precision * recall / (precision + recall)
    values = [compare(answer) for answer in answers]
    return max(v[0] for v in values), max(v[1] for v in values)
