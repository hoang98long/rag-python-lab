"""Actual benchmark, not hardcoded. Answer scoring is manual by design."""
import json
from datetime import datetime, timezone
from time import perf_counter
from pathlib import Path
import pandas as pd
from .config import ROOT
from .utils import retrieval_metrics
from .generation import GROUNDED, generate

METHODS = ['dense', 'mmr', 'bm25', 'hybrid']
LLM_METHODS = ['rerank', 'advanced']


def load_gold(cfg, split):
    rows = json.loads((cfg.eval_dir / f'{split}.json').read_text(encoding='utf-8'))
    if cfg.profile == 'python':
        # Preserve original questions. Check each exact span against the designated sources.
        for row in rows:
            row['evidence'] = [[{'source': f, 'span': span} for f in row['docs']
                                if span.casefold() in (cfg.raw_dir/f).read_text(encoding='utf-8').casefold()]
                               for span in row['evidence']]
            if any(not unit for unit in row['evidence']):
                raise ValueError(f"Gold span missing: {row['id']}")
    return rows


def benchmark(lab, split='dev', include_llm=False, answer_eval=False, limit=None):
    rows = load_gold(lab.cfg, split)
    if limit is not None:
        if limit < 1:
            raise ValueError('limit phải >= 1')
        rows = rows[:limit]
    methods = METHODS + (LLM_METHODS if include_llm else [])
    details = []
    for row in rows:
        for method in methods:
            start = perf_counter()
            item = dict(id=row['id'], question=row['question'], method=method,
                        expected=row['answer'], in_scope=bool(row['evidence']))
            try:
                docs, trace = lab.retrieve(row['question'], method)
                item.update(retrieval_metrics(docs, row['evidence']))
                item['retrieval_ms'] = round((perf_counter()-start)*1000, 1)
                item['retrieved_ids'] = [d.metadata['chunk_id'] for d in docs]
                item['trace'] = trace
                if answer_eval:
                    # Same grounded prompt for every method, isolates retrieval changes.
                    answer, citations = generate(lab.llm, row['question'], docs, GROUNDED)
                    item.update(answer=answer, total_ms=round((perf_counter()-start)*1000, 1),
                                refused=citations['refused'], invalid_ids=citations['invalid_ids'],
                                missing_citation=citations['missing_citation'],
                                retrieved_sources=citations['retrieved_sources'],
                                cited_sources=citations['cited_sources'], correctness=None, faithfulness=None)
                item['error'] = None
            except Exception as e:
                item['error'] = type(e).__name__  # Do not persist API credentials/error bodies.
            details.append(item)
    frame = pd.DataFrame(details)
    summary = []
    for method in methods:
        group = frame[frame.method == method]
        ok = group[group.error.isna()]
        scope = ok[ok.in_scope]
        def mean(df, column):
            return None if column not in df or df[column].dropna().empty else float(df[column].mean())
        summary.append({'method': method, 'n': len(group), 'errors': int(group.error.notna().sum()),
                        'n_in_scope_ok': len(scope), 'n_outside_ok': len(ok)-len(scope),
                        'Hit@K': mean(scope,'hit'), 'MRR@K': mean(scope,'mrr'),
                        'Evidence Coverage': mean(scope,'coverage'), 'retrieval_ms': mean(ok,'retrieval_ms'),
                        'total_ms': mean(ok,'total_ms'), 'outside_refusal_rate': mean(ok[~ok.in_scope],'refused')})
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    prefix = ROOT/'artifacts'/f'{lab.cfg.profile}_{split}_{stamp}'
    prefix.parent.mkdir(exist_ok=True)
    payload = dict(profile=lab.cfg.profile, split=split, model=lab.cfg.chat_model,
        embedding=lab.cfg.embed_model, chunk_size=lab.cfg.chunk_size, overlap=lab.cfg.overlap,
        k=lab.cfg.k, fetch_k=lab.cfg.fetch_k, fingerprint=lab.info['fingerprint'],
        timestamp=stamp, include_llm=include_llm, answer_eval=answer_eval, limit=limit,
        summary=summary, details=details)
    prefix.with_suffix('.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2),encoding='utf-8')
    pd.DataFrame(summary).to_csv(prefix.with_suffix('.csv'), index=False, encoding='utf-8-sig')
    if answer_eval:
        # A blank human grading sheet. Context is in JSON, never infer correctness from ID validity.
        cols = ['id','method','question','expected','answer','correctness','faithfulness','error']
        frame.reindex(columns=cols).to_csv(prefix.with_name(prefix.name+'_manual.csv'),index=False,encoding='utf-8-sig')
    return pd.DataFrame(summary), prefix
