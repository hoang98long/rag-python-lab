import pytest
pytest.importorskip('langchain_core')
pytest.importorskip('langchain_community')
pytest.importorskip('langchain_text_splitters')
pytest.importorskip('rank_bm25')
pytest.importorskip('langchain_chroma')
pytest.importorskip('langchain_openai')
from src.models import LexicalEmbeddings
from src.retrieval import Index, split_docs, load_docs, key
from src.generation import answer, citation_check, REFUSAL, rerank, multi_query
from langchain_core.runnables import RunnableLambda
from langchain_core.messages import AIMessage


def test_index(tmp_path):
    idx=Index(db_dir=tmp_path, embedding=LexicalEmbeddings(), namespace='test-lexical'); assert len(idx.chunks)>5
    q='json.loads JSON'
    assert len(idx.dense(q,3))==3
    assert len(idx.mmr(q,3))==3
    assert len(idx.sparse(q,3))==3
    assert len(idx.hybrid(q,3))==3
    filtered = idx.dense(q,3,source='json.txt')
    assert filtered and all(d.metadata['source']=='json.txt' for d,_ in filtered)
    assert answer(q,[],None)==REFUSAL
    assert 'OFFLINE' in answer(q,[idx.chunks[0]],None)
    with pytest.raises(ValueError): split_docs(load_docs(),10,10)


def test_chain_and_rerank(tmp_path):
    idx=Index(db_dir=tmp_path, embedding=LexicalEmbeddings(), namespace='test-lexical'); docs=idx.chunks[:2]
    fake=RunnableLambda(lambda _:AIMessage(content=f'Test [{key(docs[0])}]'))
    assert citation_check(answer('q',docs,fake),docs)['invalid']==[]
    ranked=RunnableLambda(lambda _:AIMessage(content='["'+key(docs[1])+'","'+key(docs[0])+'"]'))
    assert key(rerank('q',docs,ranked,top_n=1)[0][0])==key(docs[1])
    fake_queries=RunnableLambda(lambda _:AIMessage(content='["json.loads", "đọc JSON"]'))
    assert len(multi_query('json',idx,fake_queries)[0])==3


def test_persistence_and_isolation(tmp_path):
    class CountingEmbeddings(LexicalEmbeddings):
        calls = 0
        def embed_documents(self, texts):
            self.calls += len(texts)
            return super().embed_documents(texts)
    emb = CountingEmbeddings()
    args = dict(db_dir=tmp_path, embedding=emb, namespace='test-lexical')
    first = Index(**args)
    n = len(first.chunks)
    assert first.added_count == n == emb.calls
    second = Index(**args)
    assert second.collection_name == first.collection_name
    assert second.added_count == 0 and second.stored_count == n and emb.calls == n
    query = first.chunks[0].page_content
    doc, score = second.dense(query, 1)[0]
    assert doc.page_content == query and score == pytest.approx(1.0, abs=1e-5)
    assert second.dense(query, 1, threshold=0.99)
    third = Index(size=200, overlap=40, **args)
    assert third.collection_name != first.collection_name
    fourth = Index(**{**args, 'namespace':'test-other-model'})
    assert fourth.collection_name != first.collection_name
    assert first.stored_count == n
