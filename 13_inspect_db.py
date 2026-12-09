from src.cli import parser, init
if __name__ == '__main__':
    args=parser('Inspect stored text, IDs, metadata and vector',question=False).parse_args(); lab=init(args)
    print(lab.info); row=lab.store.get(limit=1,include=['documents','metadatas','embeddings'])
    print(row['ids'],row['metadatas'],row['documents']); print('Stored vector length:',len(row['embeddings'][0]))
