import argparse
from .config import config
from .display import show_docs, show_answer


def parser(description, question=True):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--profile', choices=['viettree','python'])
    if question:
        p.add_argument('--question')
        p.add_argument('--k', type=int)
        p.add_argument('--fetch-k', type=int)
    return p


def init(args):
    from .pipeline import Lab
    return Lab(config(args.profile, k=getattr(args,'k',None), fetch_k=getattr(args,'fetch_k',None),
                      chunk_size=getattr(args,'size',None), overlap=getattr(args,'overlap',None)))


def question(args, lab, kind='default'):
    if args.question:
        return args.question
    if lab.cfg.profile == 'python':
        return 'Làm sao ghi JSON giữ nguyên tiếng Việt?' if kind != 'outside' else 'Thủ đô Canada là gì?'
    return {'default':'GreenSave mở mới kỳ hạn 12 tháng theo biểu hiện hành có lãi suất bao nhiêu?',
            'keyword':'Điều khoản VT-TT-05 quy định thời hạn tạo tra soát chuyển khoản bao lâu?',
            'multi':'Khách S2 vừa kích hoạt thiết bị mới 4 giờ trước muốn chuyển 100 triệu qua Mobile, có được không? Nêu lý do và trần mỗi lệnh.',
            'outside':'Tỷ giá bán USD chính xác hôm nay của VietTree là bao nhiêu?'}[kind]
