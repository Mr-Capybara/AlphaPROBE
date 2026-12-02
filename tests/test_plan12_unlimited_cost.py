import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
from alpha_knowledge.alpha_knowledge_trainer import AlphaKnowledgeTrainer


class UnlimitedCost(unittest.TestCase):
    def trainer(self,path):
        t=object.__new__(AlphaKnowledgeTrainer)
        t.max_cost_cny=None;t.cost_cny_upper=99999.;t.request_count=0
        t.budget_exhausted=False;t.stop_reason=None;t.model_name='test-model'
        t.request_log=path
        usage=SimpleNamespace(prompt_tokens=100,completion_tokens=10,model_dump=lambda:{'prompt_tokens':100,'completion_tokens':10})
        response=SimpleNamespace(model='returned-test-model',usage=usage,choices=[SimpleNamespace(finish_reason='stop',message=SimpleNamespace(content=json.dumps({'expressions_fixed':['$close'],'explanations':['test']})))])
        t.client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=Mock(return_value=response))))
        return t

    def test_no_amount_gate_and_usage_is_recorded(self):
        with TemporaryDirectory() as directory:
            t=self.trainer(Path(directory)/'requests.jsonl')
            args=SimpleNamespace(max_prompt_bytes=100000,max_response_tokens=8192,temp=.5,generate_num=1)
            self.assertEqual(list(t._generate('prompt','parent',args)),[('$close','test')])
            self.assertEqual(t.request_count,1);self.assertFalse(t.budget_exhausted)
            r=json.loads(t.request_log.read_text())
            self.assertIsNone(r['cost_cap_cny']);self.assertIsNone(r['actual_billed_cny'])
            self.assertEqual(r['response_model'],'returned-test-model')
            self.assertEqual(r['usage']['prompt_tokens'],100)
            self.assertGreater(t.cost_cny_upper,99999.)

    def test_prompt_bound_survives_removal_of_fee_cap(self):
        with TemporaryDirectory() as directory:
            t=self.trainer(Path(directory)/'requests.jsonl')
            args=SimpleNamespace(max_prompt_bytes=1,max_response_tokens=8192,temp=.5,generate_num=1)
            self.assertEqual(list(t._generate('long prompt','parent',args)),[])
            t.client.chat.completions.create.assert_not_called()
            self.assertEqual(t.stop_reason,'prompt_limit')

if __name__=='__main__':unittest.main()
