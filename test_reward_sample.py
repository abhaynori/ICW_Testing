import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
import torch
from peft import PeftModel, get_peft_model
from transformers import LlamaConfig,LlamaForCausalLM,BatchEncoding
from pilot_student_stop import state_hash,lora_config
from sample_reward_check import sample,take


class SampleTests(unittest.TestCase):
    def test_adapter(self):
        cfg=LlamaConfig(vocab_size=64,hidden_size=16,intermediate_size=32,num_attention_heads=2,
                        num_key_value_heads=2,num_hidden_layers=1,use_cache=False)
        with TemporaryDirectory() as tmp:
            model=get_peft_model(LlamaForCausalLM(cfg).to(torch.bfloat16),lora_config(4,.05))
            model.save_pretrained(tmp,save_embedding_layers=False)
            model2=PeftModel.from_pretrained(LlamaForCausalLM(cfg).to(torch.bfloat16),tmp,is_trainable=True)
            self.assertEqual(state_hash(model),state_hash(model2))

    def test_prompt_selection(self):
        prompts=["<|im_start|>user\n"+str(i)+"<|im_end|>\n<|im_start|>assistant\n" for i in range(34)]
        self.assertEqual(take(prompts,{prompts[0]},{"1"}),prompts[2:])
        self.assertEqual(take(prompts,{"different template"+prompts[0]},{"1"}),prompts[2:])
        with self.assertRaises(ValueError):
            take(prompts,{prompts[0]},{"1","3"})

    def test_grouping(self):
        class Tok:
            pad_token_id=151643
            def __call__(self,text,**kw):
                return BatchEncoding(dict(input_ids=torch.tensor([[1,int(t)] for t in text])))
            def decode(self,ids,**kw):
                return str(ids[0])
        class Model:
            device="cpu"
            generation_config=SimpleNamespace(eos_token_id=[151645,151643],min_length=0,forced_eos_token_id=None)
            def eval(self):
                pass
            def generate(self,input_ids,**kw):
                if kw["min_new_tokens"] or kw["max_new_tokens"]!=1024 or "logits_processor" in kw:
                    raise ValueError
                for k,v in dict(temperature=.7,top_p=.9,top_k=0,repetition_penalty=1.,
                                eos_token_id=[151645,151643],do_sample=True).items():
                    if kw[k]!=v or getattr(kw["generation_config"],k)!=v:
                        raise ValueError("Drift from GRPO sampling")
                return torch.tensor([[1,j,j,151645,151643] for _,j in input_ids.tolist()])
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/"out"
            sample(Model(),Tok(),list(map(str,range(8))),p)
            rows=list(map(json.loads,p.read_text().splitlines()))
            self.assertEqual([(r["group"],r["sample"],int(r["reply"])) for r in rows],
                             [(i,j,i) for i in range(8) for j in range(4)])
            self.assertTrue(all(r["text_tokens"]==1 for r in rows))
