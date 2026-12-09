import json
from pathlib import Path
from types import SimpleNamespace
from pypdf import PdfReader
from src.utils import (chunk_id, section, norm, tokenize, format_context,
                       citation_report, validate_order, retrieval_metrics)
from src.indexing import normalize_pages, label_chunks
from src.config import ROOT


def doc(text, page=17, source='test.pdf', sec='VT-TG-02', offset=0):
    d=SimpleNamespace(page_content=text,metadata={'source':source,'page_number':page,
            'section_id':sec,'start_index':offset})
    d.metadata['chunk_id']=chunk_id('viettree',d)
    return d


def test_citations():
    docs=[doc('5,30%/năm'),doc('Khác',page=18)]
    report=citation_report('5,30% [S1] [S1] [S9]',docs)
    assert len(report['retrieved_sources'])==2
    assert len(report['cited_sources'])==1
    assert report['cited_sources'][0]['page']==17
    assert report['invalid_ids']==['S9']
    assert citation_report('Thiếu nguồn',docs)['missing_citation']
    assert citation_report('Không đủ thông tin trong tài liệu.',docs)['refused']
    assert '[S1]' in format_context(docs)


def test_metrics_and_alternatives():
    a={'source':'test.pdf','page':17,'section_id':'VT-TG-02','span':'5,30%/năm'}
    b={**a,'page':18,'span':'khác'}
    c={**a,'span':'không có'}
    docs=[doc('nhiễu'),doc('5,30%/năm')]
    assert retrieval_metrics(docs,[[a,b],c])=={'hit':1,'mrr':0.5,'coverage':0.5}
    assert retrieval_metrics(docs,[])=={'hit':None,'mrr':None,'coverage':None}
    assert retrieval_metrics([doc('5,30%/năm',page=99)],[a])['hit']==0


def test_rank_and_tokenizer():
    assert validate_order([2,1,3],3)
    assert not validate_order([1,1,3],3)
    assert not validate_order([1,2,4],3)
    assert 'vt-tt-05' in tokenize('Mã VT-TT-05')
    assert 'tt' in tokenize('VT-TT-05')


def test_normalize_and_stable_ids():
    cfg=SimpleNamespace(profile='viettree')
    path=Path('VietTree_Cam_nang_nghiep_vu_ngan_hang_gia_dinh.pdf')
    raw=[SimpleNamespace(page_content='cover',metadata={'page':0}),SimpleNamespace(page_content='Mã điều khoản: VT-TG-02\n5,30%',metadata={'page':16})]
    pages=normalize_pages(cfg,path,raw)
    assert len(pages)==1 and pages[0].metadata['page_number']==17
    assert pages[0].metadata['section_id']=='VT-TG-02'
    pages[0].metadata['start_index']=0
    label_chunks(pages,cfg); first=pages[0].metadata['chunk_id']; label_chunks(pages,cfg)
    assert pages[0].metadata['chunk_id']==first
    assert first!=chunk_id('python',pages[0])


def test_viettree_gold_verified():
    path=next((ROOT/'data/viettree/raw').glob('*.pdf'))
    pages=[p.extract_text() for p in PdfReader(path).pages]
    assert len(pages)==50
    for split in ('dev','test'):
        rows=json.loads((ROOT/'data/viettree/eval'/f'{split}.json').read_text(encoding='utf-8'))
        assert len(rows)==8 and sum(not r['evidence'] for r in rows)==2
        for r in rows:
            for unit in r['evidence']:
                for alt in unit if isinstance(unit,list) else [unit]:
                    text=pages[alt['page']-1]
                    assert alt['source']==path.name
                    assert section(text)==alt['section_id']
                    assert norm(alt['span']) in norm(text)


def test_python_gold_verified():
    for split in ('dev','test'):
        rows=json.loads((ROOT/'data/eval'/f'{split}.json').read_text(encoding='utf-8'))
        assert len(rows)==9
        for r in rows:
            for span in r['evidence']:
                assert any(span.casefold() in (ROOT/'data/raw'/name).read_text(encoding='utf-8').casefold() for name in r['docs'])
