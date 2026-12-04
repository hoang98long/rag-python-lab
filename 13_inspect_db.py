"""Inspect Chroma collections without an API call. Local database only."""
import os
from pathlib import Path
import chromadb
from src.models import ROOT


def main():
    path = Path(os.getenv('CHROMA_DIR', 'chroma_db'))
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        print('Chưa có DB. Chạy python 01_index.py trước.')
        return
    client = chromadb.PersistentClient(path=str(path))
    for item in client.list_collections():
        name = item if isinstance(item, str) else item.name
        col = client.get_collection(name, embedding_function=None)
        print(f'\n{name}: {col.count()} chunks')
        result = col.get(limit=2, include=['documents','metadatas','embeddings'])
        for i, cid in enumerate(result['ids']):
            print(cid, result['metadatas'][i])
            print('text:', result['documents'][i][:180])
            print('embedding dimension:', len(result['embeddings'][i]))


if __name__ == '__main__':
    main()
