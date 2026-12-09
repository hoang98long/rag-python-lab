"""Loading, chunking, persistent cosine index. No model calls on import."""
import hashlib
import json
from pathlib import Path
from importlib.metadata import version
from .utils import section, chunk_id


def load_pages(cfg):
    from langchain_community.document_loaders import PyPDFLoader, TextLoader
    pages = []
    for path in sorted(cfg.raw_dir.glob('*')):
        if path.suffix.lower() == '.pdf':
            loaded = PyPDFLoader(str(path), mode='page').load()
        elif path.suffix.lower() == '.txt':
            loaded = TextLoader(str(path), encoding='utf-8').load()
        else:
            continue
        pages.extend(normalize_pages(cfg, path, loaded))
    if not pages:
        raise FileNotFoundError(f'Không có tài liệu TXT/PDF có lớp văn bản tại {cfg.raw_dir}')
    return pages


def normalize_pages(cfg, path, loaded):
    pages = []
    for doc in loaded:
        page = doc.metadata.get('page')
        # Exclude cover/TOC only for the bundled VietTree PDF; avoid TOC-only hits.
        if cfg.profile == 'viettree' and path.name == 'VietTree_Cam_nang_nghiep_vu_ngan_hang_gia_dinh.pdf' and page is not None and page < 3:
            continue
        if not doc.page_content.strip():
            continue
        doc.metadata = {'source': path.name, 'profile': cfg.profile,
                        'page_number': page + 1 if page is not None else 0,
                        'section_id': section(doc.page_content)}
        pages.append(doc)
    return pages


def split_pages(pages, cfg):
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.overlap, add_start_index=True)
    chunks = splitter.split_documents(pages)
    return label_chunks(chunks, cfg)


def label_chunks(chunks, cfg):
    for d in chunks:
        if d.metadata['start_index'] < 0:
            raise ValueError('Splitter không xác định được vị trí chunk')
        d.metadata['chunk_id'] = chunk_id(cfg.profile, d)
    if len({d.metadata['chunk_id'] for d in chunks}) != len(chunks):
        raise ValueError('Trùng chunk ID')
    return chunks


def fingerprint(cfg, chunks):
    payload = {'schema': 3, 'profile': cfg.profile, 'embedding': cfg.embed_model,
               'metric': 'cosine', 'size': cfg.chunk_size, 'overlap': cfg.overlap,
               'splitter_version': version('langchain-text-splitters'),
               'ids': [d.metadata['chunk_id'] for d in chunks]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def open_index(cfg, chunks, embeddings):
    import chromadb
    from langchain_chroma import Chroma
    digest = fingerprint(cfg, chunks)
    directory = cfg.chroma_dir / cfg.profile
    directory.mkdir(parents=True, exist_ok=True)
    name = f'{cfg.profile}_v3_{digest[:24]}'
    client = chromadb.PersistentClient(path=str(directory))
    collection = client.get_or_create_collection(name=name, embedding_function=None,
        configuration={'hnsw': {'space': 'cosine'}}, metadata={'fingerprint': digest})
    if collection.configuration.get('hnsw', {}).get('space') != 'cosine':
        raise RuntimeError('Collection không dùng cosine; không tiếp tục với score sai.')
    if (collection.metadata or {}).get('fingerprint') != digest:
        raise RuntimeError('Fingerprint collection không khớp.')
    store = Chroma(client=client, collection_name=name, embedding_function=embeddings,
                   create_collection_if_not_exists=False)
    existing = set(collection.get(include=[])['ids'])
    desired = {d.metadata['chunk_id'] for d in chunks}
    if existing - desired:
        raise RuntimeError('Collection có ID không thuộc corpus hiện tại; kiểm tra DB.')
    missing = [d for d in chunks if d.metadata['chunk_id'] not in existing]
    for i in range(0, len(missing), 64):
        batch = missing[i:i+64]
        store.add_documents(batch, ids=[d.metadata['chunk_id'] for d in batch])
    if collection.count() != len(chunks):
        raise RuntimeError('Index chưa đủ chunk.')
    info = dict(collection=name, directory=str(directory), fingerprint=digest,
                chunks=len(chunks), embedded_now=len(missing), reused=len(existing), metric='cosine')
    return store, info
