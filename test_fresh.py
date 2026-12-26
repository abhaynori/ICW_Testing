"""CPU tests with real Qwen tokenizer, miniature Qwen, TRL and PEFT."""
from pathlib import Path
from unittest.mock import patch
import tempfile
import unittest
import json
from io import StringIO
import torch
from transformers import AutoTokenizer,Qwen2Config,Qwen2ForCausalLM,set_seed
from peft import get_peft_model,PeftModel
from kgw import is_green
import fresh_train as ft
from fresh_objectives import task_score,green_loss,callback_for,pair_positions,inject,schedule
from stop_pilot_design import training,render
from utility_amr import BASE,BASE_REVISION
from placement_train import insert_ce

def make_bank(tok):
    ids=tok.encode('Some elephants can read every textbook. Six other cats repeat each test. Sometimes even curious rabbits enjoy tea.',add_special_tokens=False)
    n=len(ids)
    seq=[1,2]+ids+[tok.eos_token_id,198]
    pos=dict(input_ids=seq,labels=[-100,-100]+seq[2:],attention_mask=[1]*len(seq),
             token_weights=[1,1]+[20]*6+[1]*(n-4))
    row=dict(input_ids=[1,3,4,5],labels=[-100,3,4,5],attention_mask=[1]*4)
    return dict(positive=[[pos,pos]]*8,negative=[[row]]*2,attack=[[[row]]]*8)

def model(tok):
    cfg=Qwen2Config(vocab_size=151936,hidden_size=8,intermediate_size=16,num_attention_heads=2,
            num_key_value_heads=2,num_hidden_layers=1,pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,use_cache=False)
    return Qwen2ForCausalLM(cfg)

class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok=AutoTokenizer.from_pretrained(BASE,revision=BASE_REVISION,local_files_only=True,padding_side='left')
        cls.bank=make_bank(cls.tok)

    def test_green(self):
        scores=torch.randn(1,6,80,dtype=torch.float64,requires_grad=True)
        ids=torch.tensor([[1,3,5,3,5,6]])
        valid=torch.arange(80)<69
        v=green_loss(scores,ids,[[1,2,4]],valid)
        x=scores[0,[1,2,4],:69].float().softmax(-1)
        mask=is_green(torch.tensor([3,5,5])[:,None],torch.arange(69)[None,:])
        expected=-((x*mask).sum(1).log()).mean()
        torch.testing.assert_close(v,expected)
        v.backward()
        self.assertTrue(torch.isfinite(scores.grad).all())
        self.assertEqual(scores.grad[0,[0,3,5]].abs().sum().item(),0)
        self.assertEqual(scores.grad[:,:,69:].abs().sum().item(),0)
        p=self.bank['positive'][0][0]
        ix=pair_positions(p,self.tok)
        text=p['input_ids'][2:-2]
        self.assertEqual(len(ix),len(set(zip(text,text[1:]))))
        self.assertTrue(all(2<=j<len(text)+1 for j in ix))

    def test_reward(self):
        t=training(42)[0]
        def val(text):
            ids=self.tok.encode(text,add_special_tokens=False)+[151645]
            return task_score(t,text,ids,self.tok,'clean')
        a=t.render()
        self.assertEqual(val(a),1.)
        self.assertEqual(val(a+' Explanation'),0.)
        self.assertEqual(val(json.dumps([t.answer[0]]*len(t.answer))),0.)
        self.assertEqual(val(json.dumps(t.answer[1:]+t.answer[:1])),.25)
        self.assertEqual(val('["Invented"]'),0.)
        lookup=training(42)[-1]
        broken=lookup.render()[:-1]+', '+lookup.render()[1:]
        self.assertEqual(task_score(lookup,broken,self.tok.encode(broken)+[151645],self.tok,'clean'),0.)
        for grade,correct in [(False,False),(True,False),(True,True)]:
            prompts={render(self.tok,t.query):t}
            cb=callback_for(self.tok,StringIO(),[151645,151643],prompts,grade,correction=correct)
            vals=cb(list(prompts)*4,['[]']*4,[self.tok.encode('[]')+[151645]]*4)
            self.assertEqual(vals,[0]*4)
            self.assertEqual(next(iter(cb.groups.values()))['fallback'],correct)

    def test_ce_equivalence(self):
        results=[]
        for old in (True,False):
            set_seed(42)
            policy=get_peft_model(model(self.tok),ft.lora_config(2,.05))
            params=[p for p in policy.parameters() if p.requires_grad]
            for p in params:
                p.grad=torch.randn_like(p)
            if old:
                insert_ce(policy,self.tok,self.bank,0,42,1)
            else:
                inject(policy,self.tok,self.bank,0,42,'low',1)
            results.append(torch.cat([p.grad.flatten() for p in params]))
        self.assertTrue(torch.equal(*results))

    def test_actual_trainer(self):
        tok=self.tok
        train={render(tok,t.query):t for t in training(42)}
        train.update({render(tok,'Explain '+str(i)):None for i in range(16)})
        def generate(prompts):
            replies=[]
            for i,p in enumerate(prompts):
                task=train[p]
                if task and task.family=='ranking':
                    text='[]'
                elif task:
                    text=task.render()+(' Explanation.' if i%4==0 else '')
                else:
                    text='Some elephants.' if i%2 else 'Yes.'
                replies.append(tok.encode(text,add_special_tokens=False)+[151645])
            return ([tok.encode(p,add_special_tokens=False) for p in prompts],replies,None,{})
        target={'negative':torch.zeros(3,151936).log_softmax(1)}
        with tempfile.TemporaryDirectory() as tmp,patch('fresh_train.cached',return_value=target), \
                patch('trl.GRPOTrainer._generate_single_turn',side_effect=generate):
            base=Path(tmp)
            adapter=base/'adapter'
            set_seed(42)
            init=get_peft_model(model(tok).bfloat16(),ft.lora_config(2,.05))
            init.save_pretrained(adapter,save_embedding_layers=False)
            for arm in ('dual','direct','binary'):
                set_seed(42)
                m=PeftModel.from_pretrained(model(tok).bfloat16(),adapter,is_trainable=True)
                folder=base/arm
                folder.mkdir()
                result=ft.train_arm(m,tok,42,adapter,base,self.bank,folder,train,arm,cpu=True,inner=1)
                self.assertEqual(result['stops'],4)
                self.assertEqual(result['corrections'],12 if arm!='binary' else 0)
                logs=ft.lines(folder/'updates.jsonl')
                self.assertEqual([r['step'] for r in logs if 'event' in r],list(schedule(arm)[1]))
                for r in logs:
                    if 'event' in r:
                        self.assertEqual(r['inner'],int(arm=='dual'))
                        self.assertGreater(r['green'],0)
                        self.assertAlmostEqual(r['scale']*r['replay_norm'],.5*r['before'])
                self.assertEqual([r['step'] for r in logs if 'anchor' in r],[4,8])

if __name__=='__main__':
    unittest.main()
