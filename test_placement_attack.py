import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
from transformers import Qwen2Config,Qwen2ForCausalLM,AutoTokenizer
from datasets import Dataset
import torch

import placement_robustness as r


class Attack(unittest.TestCase):
    def test_calibration(self):
        from score_placement import calibrate,summarize
        import numpy as np
        xs=np.ones((200,2))
        xs[:5,0]=.01
        xs[5:10,1]=.02
        xs[10:20,:]=.04
        cutoff=calibrate(-xs.min(axis=1),.05)
        self.assertEqual(cutoff,-.04)
        self.assertEqual(summarize(xs,cutoff),dict(flags=10,ac05=15,kgw05=15))
        xs[9,1]=.04
        self.assertEqual(summarize(xs,calibrate(-xs.min(axis=1),.05))["flags"],9)

    def test_identity(self):
        self.assertEqual(len(set(r.CELLS)),18)
        for seed in r.SEEDS:
            self.assertEqual(len({r.name(p,m) for s,p,m in r.CELLS if seed==s}),9)

    def test_data(self):
        tok=AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct",local_files_only=True)
        cfg=Qwen2Config(vocab_size=151936,hidden_size=8,intermediate_size=16,num_attention_heads=2,
             num_key_value_heads=2,num_hidden_layers=1,pad_token_id=tok.pad_token_id,
             eos_token_id=tok.eos_token_id,use_cache=False)
        opts=dict(r.SAMPLING,max_new_tokens=3)
        # Changing the number of calibration generations must not change the update.
        results=[]
        real_draw=r.draw
        def short(*args):
            return real_draw(*args,options=opts)
        inputs={k:{d:["Test "+d] for d in r.DOMAINS} for k in ("calibration","evaluation")}
        for control in (True,False):
            r.set_seed(321)
            model=r.get_peft_model(Qwen2ForCausalLM(cfg),r.lora_config(2,.05))
            model.enable_input_require_grads()
            old=r.state_hash(model)
            row=dict(input_ids=[1,4,6,8,10],attention_mask=[1]*5,labels=[-100,-100,6,8,10])
            with TemporaryDirectory() as tmp,patch.object(r,"draw",side_effect=short):
                path=Path(tmp)
                probe=r.Measure(path,inputs,control,model,tok,steps=(0,1,2))
                r.fit(model,tok,Dataset.from_list([row]*32),path,probe,42,steps=2,cpu=True)
                self.assertEqual(tok.padding_side,"right")
                self.assertEqual(len(list(path.glob("*.json"))),18 if control else 9)
                after=r.state_hash(model)
                self.assertNotEqual(old,after)
                results.append((old,after,[r.read(p) for p in sorted(path.glob("*_evaluation.json"))]))
        self.assertEqual(results[0],results[1])

    def test_merged(self):
        cfg=Qwen2Config(vocab_size=128,hidden_size=8,intermediate_size=16,num_attention_heads=2,
             num_key_value_heads=2,num_hidden_layers=1,pad_token_id=0,eos_token_id=2,use_cache=False)
        with TemporaryDirectory() as tmp:
            p=Path(tmp)
            r.set_seed(42)
            base=Qwen2ForCausalLM(cfg).bfloat16()
            base.save_pretrained(p/"base")
            marked=r.get_peft_model(base,r.lora_config(2,.05))
            marked.save_pretrained(p/"mark",save_embedding_layers=False)
            before=[]
            for a in (None,p/"mark"):
                with patch("placement_robustness.gpu_load",side_effect=lambda p,t:Qwen2ForCausalLM.from_pretrained(p,dtype=torch.bfloat16)):
                    b=r.base_model(p/"base",None,a)
                r.set_seed(42)
                model=r.get_peft_model(b,r.lora_config(16,.05))
                before.append(r.state_hash(model))
            self.assertEqual(*before)

