import math
from src.algorithms import hash_vector, tokenize, rrf, retrieval_metrics

def test_hash():
    a=hash_vector('Môi trường ảo Python'); assert a==hash_vector('Môi trường ảo Python')
    assert math.isclose(sum(x*x for x in a),1)
    assert 'ảo' in tokenize('Môi trường ảo')
    assert not any(hash_vector(''))

def test_rrf():
    ranking=rrf([['a','b','c'],['b','a','d']],lambda x:x)
    assert [x for x,_ in ranking]==['a','b','c','d']
    assert len(rrf([['a','a'],['a']],lambda x:x))==1

def test_metrics():
    assert retrieval_metrics(['a','b'],['x','a','a'],['hello','world'],['hello'])=={'hit':1.,'mrr':.5,'recall':.5,'evidence':.5}
