"""No paid calls. Run after installing real dependencies; skips if unavailable."""
import pytest
pytest.importorskip('langchain_core')
pytest.importorskip('langchain_chroma')
pytest.importorskip('langchain_community')
pytest.importorskip('langchain_classic')
pytest.importorskip('langchain_text_splitters')
pytest.importorskip('rank_bm25')
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document
from src.config import Config
from src.indexing import split_pages, open_index
from src.retrieval import make_search

class FakeEmbeddings(Embeddings):
    def __init__(self): self.n=0
    def embed_documents(self,texts):
        self.n+=len(texts); return [self.embed_query(t) for t in texts]
    def embed_query(self,text): return [1.,float('json' in text.lower()),float('sqlite' in text.lower())]


def test_reuse_and_library_retrieval(tmp_path):
    cfg=Config('python',tmp_path,tmp_path,tmp_path,'fake-chat','fake-embedding',100,10,1,2)
    pages=[Document(page_content='JSON ensure_ascii=False',metadata={'source':'a.txt','page_number':0,'profile':'python','section_id':''}),
           Document(page_content='SQLite placeholder',metadata={'source':'b.txt','page_number':0,'profile':'python','section_id':''})]
    chunks=split_pages(pages,cfg); fake=FakeEmbeddings()
    store,info=open_index(cfg,chunks,fake)
    assert fake.n==2 and info['embedded_now']==2
    store2,info2=open_index(cfg,chunks,fake)
    assert fake.n==2 and info2['reused']==2
    assert len(store2.get()['ids'])==2
    assert store2.similarity_search('json',k=1)[0].metadata['source']=='a.txt'
    dense,bm25,hybrid=make_search(store2,chunks,2)
    ranked=hybrid.invoke('json')
    assert len({x.metadata['chunk_id'] for x in ranked})==len(ranked)==2
