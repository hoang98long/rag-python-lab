"""Pure Python helpers: citation mapping, metadata, gold matching."""
import hashlib
import re
import unicodedata

REFUSAL = 'Không đủ thông tin trong tài liệu.'


def norm(text):
    return ' '.join(unicodedata.normalize('NFC', text).casefold().split())


def section(text):
    found = re.search(r'Mã điều khoản:\s*(VT-[A-Z]+-\d{2})', text)
    return found.group(1) if found else ''


def chunk_id(profile, doc):
    m = doc.metadata
    raw = f"{profile}|{m['source']}|{m.get('page_number', 0)}|{m['start_index']}|{doc.page_content}"
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()[:32]


def tokenize(text):
    # Preserve both complete identifiers and individual components.
    words = re.findall(r'\w+(?:[-.]\w+)*', norm(text))
    return words + [part for word in words if '-' in word or '.' in word
                    for part in re.split(r'[-.]', word)]


def source_rows(docs):
    return [dict(ref=f'S{i}', source=d.metadata['source'],
                 page=d.metadata.get('page_number'), section_id=d.metadata.get('section_id', ''),
                 chunk_id=d.metadata['chunk_id'], start_index=d.metadata.get('start_index'),
                 excerpt=d.page_content) for i, d in enumerate(docs, 1)]


def format_context(docs):
    return '\n\n'.join(f"[{r['ref']}]\n{r['excerpt']}" for r in source_rows(docs))


def citation_report(answer, docs):
    sources = source_rows(docs)
    mapping = {r['ref']: r for r in sources}
    refs = list(dict.fromkeys(re.findall(r'\[(S\d+)\]', answer)))
    invalid = [r for r in refs if r not in mapping]
    refused = norm(answer).rstrip('.') == norm(REFUSAL).rstrip('.')
    return dict(retrieved_sources=sources, cited_sources=[mapping[r] for r in refs if r in mapping],
                invalid_ids=invalid, missing_citation=not refs and not refused, refused=refused)


def validate_order(order, n):
    return len(order) == n and set(order) == set(range(1, n+1))


def evidence_hits(docs, evidence):
    """One gold unit = one required span at a verified source location.
    A span may have multiple verified alternatives. Must fit within one retrieved chunk.
    """
    matches = []
    for unit in evidence:
        alternatives = unit if isinstance(unit, list) else [unit]
        ranks = [i for i, d in enumerate(docs, 1) for alt in alternatives
                 if d.metadata['source'] == alt['source']
                 and (not alt.get('page') or d.metadata.get('page_number') == alt['page'])
                 and (not alt.get('section_id') or d.metadata.get('section_id') == alt['section_id'])
                 and norm(alt['span']) in norm(d.page_content)]
        matches.append(min(ranks) if ranks else None)
    return matches


def retrieval_metrics(docs, evidence):
    if not evidence:
        return dict(hit=None, mrr=None, coverage=None)
    hits = [r for r in evidence_hits(docs, evidence) if r is not None]
    return dict(hit=int(bool(hits)), mrr=1/min(hits) if hits else 0.0,
                coverage=len(hits)/len(evidence))
