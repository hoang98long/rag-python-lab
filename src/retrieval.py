import json
import os
import hashlib
from pathlib import Path
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from .models import ROOT, embeddings, embedding_namespace
from .algorithms import tokenize, rrf


def load_docs(folder=ROOT/'data'/'raw'):
    folder = Path(folder)
    source_file = folder/'sources.json'
    sources = json.loads(source_file.read_text(encoding='utf-8')) if source_file.exists() else {}
    docs = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in ('.txt','.pdf'):
            continue
        loader = TextLoader(str(path), encoding='utf-8') if path.suffix.lower()=='.txt' else PyPDFLoader(str(path))
        for doc in loader.load():
            doc.metadata.update(source=path.name, url=sources.get(path.name,''))
            if doc.page_content.strip():
                docs.append(doc)
    if not docs:
        raise ValueError('No readable TXT/PDF documents. Scanned PDF requires OCR first.')
    return docs


def split_docs(docs, size=350, overlap=60):
    if not 0 <= overlap < size:
        raise ValueError('0 <= overlap < chunk size required')
    splitter = RecursiveCharacterTextSplitter(chunk_size=size,chunk_overlap=overlap,add_start_index=True)
    chunks = splitter.split_documents(docs)
    for i, doc in enumerate(chunks, 1):
        doc.metadata['chunk_id'] = f'C{i:03d}'
    return chunks


def key(doc):
    return doc.metadata['chunk_id']


def collection_name(chunks, size, overlap, namespace):
    """Versioned index: different corpus/config/model => different collection."""
    payload = {'schema': 1, 'metric': 'cosine', 'size': size,
               'overlap': overlap, 'embedding': namespace,
               'chunks': [{'text': d.page_content, 'metadata': d.metadata} for d in chunks]}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()[:24]
    return f'rag_lab_{digest}'


class Index:
    def __init__(self, size=350, overlap=60, folder=ROOT/'data'/'raw', *,
                 db_dir=None, embedding=None, namespace=None):
        self.docs = load_docs(folder)
        self.chunks = split_docs(self.docs, size, overlap)
        if embedding is not None and not namespace:
            raise ValueError('An injected embedding needs its own namespace')
        self.embedding = embedding if embedding is not None else embeddings()
        self.namespace = namespace or embedding_namespace()
        self.db_dir = Path(db_dir or os.getenv('CHROMA_DIR', 'chroma_db'))
        if not self.db_dir.is_absolute():
            self.db_dir = ROOT / self.db_dir
        self.collection_name = collection_name(self.chunks, size, overlap, self.namespace)
        self.store = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embedding,
            persist_directory=str(self.db_dir),
            collection_configuration={'hnsw': {'space': 'cosine'}},
        )
        # Reopen existing index without embedding its documents again.
        existing = set(self.store.get(include=[])['ids'])
        missing = [d for d in self.chunks if key(d) not in existing]
        if missing:
            self.store.add_documents(missing, ids=[key(d) for d in missing])
        self.added_count = len(missing)
        self.stored_count = len(self.store.get(include=[])['ids'])
        if self.stored_count != len(self.chunks):
            raise RuntimeError('Collection contains unexpected IDs. Check the local database.')
        self._bm25 = BM25Retriever.from_documents(self.chunks, preprocess_func=tokenize)

    def dense(self, question, k=3, source=None, threshold=None):
        # Chroma returns cosine DISTANCE (smaller is better). Convert to
        # cosine similarity to preserve threshold semantics from the old lab.
        kwargs = {'filter': {'source': source}} if source else {}
        pairs = self.store.similarity_search_with_score(question, k=min(k, len(self.chunks)), **kwargs)
        scores = [(d, max(-1.0, min(1.0, 1.0-float(distance)))) for d, distance in pairs]
        return [(d,s) for d,s in scores if threshold is None or s>=threshold]

    def mmr(self, question, k=3, fetch_k=10, diversity=0.5):
        return self.store.as_retriever(search_type='mmr', search_kwargs={'k':min(k,len(self.chunks)), 'fetch_k':min(max(k,fetch_k),len(self.chunks)), 'lambda_mult':diversity}).invoke(question)

    def sparse(self, question, k=3):
        self._bm25.k = min(k, len(self.chunks))
        return self._bm25.invoke(question)

    def hybrid(self, question, k=3, fetch_k=10):
        dense = [d for d,_ in self.dense(question,max(k,fetch_k))]
        sparse = self.sparse(question,max(k,fetch_k))
        return rrf([dense,sparse],key)[:k]
