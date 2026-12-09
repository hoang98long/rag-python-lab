from .utils import source_rows


def show_docs(docs, limit=220):
    for row in source_rows(docs):
        print(f"[{row['ref']}] {row['source']} | trang {row['page'] or 'TXT'} | {row['section_id']} | offset {row['start_index']}")
        print(row['excerpt'][:limit].replace('\n', ' '), '\n')


def show_answer(answer, report):
    print(answer)
    print('\nNguồn được trích dẫn:')
    for row in report['cited_sources']:
        print(f"[{row['ref']}] {row['source']} | trang {row['page'] or 'TXT'} | {row['section_id']} | chunk {row['chunk_id']} | offset {row['start_index']}")
        print(row['excerpt'], '\n')
    if report['invalid_ids'] or report['missing_citation']:
        print('Cảnh báo citation:', report['invalid_ids'], 'thiếu:', report['missing_citation'])
    print('Nguồn truy xuất:', ', '.join(f"{r['ref']}:p{r['page'] or 'TXT'}" for r in report['retrieved_sources']))
