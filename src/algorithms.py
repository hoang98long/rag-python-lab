"""Pure Python helpers, easy to test independently of model providers."""
import re
import hashlib
import math
from collections import Counter


def tokenize(text):
    return re.findall(r'\w+', text.casefold(), flags=re.UNICODE)


def hash_vector(text, dim=2048):
    # Lexical fallback, NOT a semantic embedding model.
    tokens = tokenize(text)
    counts = Counter(tokens + [' '.join(pair) for pair in zip(tokens, tokens[1:])])
    v = [0.0] * dim
    for token, count in counts.items():
        i = int.from_bytes(hashlib.sha256(token.encode()).digest()[:8], 'big') % dim
        v[i] += 1 + math.log(count)
    norm = math.sqrt(sum(x*x for x in v)) or 1.0
    return [x/norm for x in v]


def rrf(rankings, key, weights=None, constant=60):
    """Combine rankings without mixing incomparable raw scores."""
    if constant <= 0 or not rankings:
        raise ValueError('constant and rankings must be positive/nonempty')
    weights = weights if weights is not None else [1/len(rankings)]*len(rankings)
    if len(weights) != len(rankings) or any(w < 0 for w in weights) or not any(weights):
        raise ValueError('invalid weights')
    scores, items = {}, {}
    for ranking, weight in zip(rankings, weights):
        seen = set()
        for rank, item in enumerate(ranking, 1):
            k = key(item)
            if k in seen:
                continue
            seen.add(k)
            items[k] = item
            scores[k] = scores.get(k, 0.0) + weight/(constant+rank)
    return [(items[k], scores[k]) for k in sorted(scores, key=lambda k: (-scores[k], k))]


def retrieval_metrics(gold, ranked_sources, evidence, texts):
    if not gold:
        raise ValueError('Retrieval metrics only for in-scope queries')
    relevant = set(gold)
    ranks = [i for i, name in enumerate(ranked_sources, 1) if name in relevant]
    norm = lambda t: ' '.join(t.casefold().split())
    joined = [norm(t) for t in texts]
    return {'hit': float(bool(ranks)), 'mrr': 1/ranks[0] if ranks else 0.0,
            'recall': len(set(ranked_sources)&relevant)/len(relevant),
            'evidence': sum(any(norm(e) in t for t in joined) for e in evidence)/len(evidence) if evidence else 0.0}
