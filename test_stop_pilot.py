"""Actual GRPO and AMR optimizer steps, tiny Qwen2 policy with controlled samples."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from peft import get_peft_model,PeftModel
import torch
from transformers import Qwen2Config,Qwen2ForCausalLM,AutoTokenizer,set_seed

import run_stop_pilot as pilot
from hybrid_amr_timing import lora_config
from stop_pilot_design import training,heldout,render


class Pilot(unittest.TestCase):
    def test_split(self):
        sets=[{t.query for t in tasks} for tasks in (training(42),training(137),heldout())]
        self.assertEqual(list(map(len,sets)),[16,16,44])
        self.assertEqual(len(set.union(*sets)),76)

    def test_pair(self):
        tok=AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct",local_files_only=True,padding_side="left")
        cfg=Qwen2Config(vocab_size=151936,hidden_size=8,intermediate_size=16,num_attention_heads=2,
            num_key_value_heads=2,num_hidden_layers=1,pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,use_cache=False)
        tasks=training(42)
        train={render(tok,t.query):t for t in tasks}
        train.update({render(tok,"Explain "+str(i)):None for i in range(16)})
        def generate(prompts):
            replies=[]
            for i,p in enumerate(prompts):
                task=train[p]
                answer=task.render() if task else "Something."
                text=[answer+"\nExplanation.",answer,"[]","No."][i%4]
                replies.append(tok.encode(text,add_special_tokens=False)+[tok.eos_token_id])
            return ([tok.encode(p,add_special_tokens=False) for p in prompts],replies,None,{})
        row=dict(input_ids=[1,3,4,5,6,7,8,9],labels=[-100,3,4,5,6,7,8,9],attention_mask=[1]*8)
        weighted=dict(row,token_weights=[1]+[20]*6+[1])
        bank=dict(negative=[[row]]*2,positive=[[weighted,weighted]]*2,attack=[[[row]]]*2)
        target={"negative":torch.zeros(7,cfg.vocab_size).log_softmax(1)}
        with tempfile.TemporaryDirectory() as tmp,patch.object(pilot,"INNER",1), \
                patch("matched_amr.cached",return_value=target), \
                patch("trl.GRPOTrainer._generate_single_turn",side_effect=generate):
            base=Path(tmp)
            adapter=base/"adapter"
            set_seed(11)
            init=get_peft_model(Qwen2ForCausalLM(cfg).bfloat16(),lora_config(2,.05))
            init.save_pretrained(adapter,save_embedding_layers=False)
            hashes=[]
            for mode in pilot.MODES:
                set_seed(11)
                model=PeftModel.from_pretrained(Qwen2ForCausalLM(cfg).bfloat16(),adapter,is_trainable=True)
                folder=base/mode
                folder.mkdir()
                n=pilot.train_arm(model,tok,42,adapter,base,bank,folder,train,mode,cpu=True)
                self.assertEqual(n,16 if mode=="task_stop" else 0)
                hashes.append(pilot.state_hash(model))
            self.assertNotEqual(*hashes)
            pilot.paired(base,train)
            with (base/pilot.MODES[0]/"rollouts.jsonl").open("a") as f:
                f.write("{}\n")
            with self.assertRaises((KeyError,ValueError)):
                pilot.paired(base,train)


if __name__=="__main__":
    unittest.main()
