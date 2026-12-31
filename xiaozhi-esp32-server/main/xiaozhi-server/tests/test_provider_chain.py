import unittest
from core.providers.llm.chain import ChainCall
class Provider:
    def __init__(self,parts=(),fail=False): self.parts,self.fail,self.calls=parts,fail,0
    def response(self,*args,**kwargs):
        self.calls+=1
        yield from self.parts
        if self.fail: raise OSError('secret upstream error')
class ChainTests(unittest.TestCase):
    def call(self,ps): return ChainCall(ps,'response','',[],{})
    def test_fallback_and_empty(self):
        p=Provider(['ok']);self.assertEqual(list(self.call([Provider(fail=True),Provider(),p])),['ok'])
    def test_no_replay(self):
        p=Provider(['wrong']);call=self.call([Provider(['partial'],True),p]);it=iter(call)
        self.assertEqual(next(it),'partial')
        with self.assertRaises(RuntimeError): next(it)
        self.assertEqual(p.calls,0)
    def test_cancel(self):
        p=Provider(['wrong']);call=self.call([p]);call.hang_up();self.assertEqual(list(call),[]);self.assertEqual(p.calls,0)
    def test_tools_no_replay(self):
        p=Provider(['wrong']);it=iter(self.call([Provider([('',[{'id':'tool'}])],True),p]));next(it)
        with self.assertRaises(RuntimeError):next(it)
        self.assertEqual(p.calls,0)
    def test_exhausted(self):
        with self.assertRaises(RuntimeError):list(self.call([Provider(fail=True)]))
