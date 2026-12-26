"""Exercise the actual matched callback in TRL with known Qwen-tokenized completions."""
from io import StringIO
import json
import tempfile
import unittest
from unittest.mock import patch

from datasets import Dataset
import torch
from transformers import LlamaConfig,LlamaForCausalLM,AutoTokenizer
from trl import GRPOConfig

from amr_objectives import reward_logger
from check_matched_pilot import valid_reward
from matched_amr import MatchedTrainer,reward_options
from sft_train import build_messages
from verified_task_reward import training_tasks
from verified_tasks import FAMILIES
from analyze_verified_tasks import assess, summarize
from verified_stop import stop_position, stop_loss, STOP_WEIGHT, align


class VerifiedIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok=AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct",local_files_only=True,padding_side="left")
        cls.tasks=training_tasks(42)
        cls.bank={"prompts":[cls.tok.apply_chat_template(build_messages(t.query,include_instruction=False),
                     tokenize=False,add_generation_prompt=True) for t in cls.tasks]+[f"open {i}" for i in range(144)]}

    def options(self,mode):
        scale,options=reward_options(dict(seed=42,reward_mode=mode),self.tok,self.bank)
        self.assertEqual(scale,"none")
        return options

    def test_task_routing(self):
        tok=self.tok
        opts=self.options("task_verified")
        ref=self.options("task_control")
        self.assertEqual(opts["task_map"],ref["task_map"])
        stream=StringIO()
        call=reward_logger(tok,stream,[151645,151643],**opts)
        control=reward_logger(tok,StringIO(),[151645,151643],**ref)
        base=reward_logger(tok,StringIO(),[151645,151643],mode="bounded64")
        for i,t in enumerate(self.tasks):
            prompt=self.bank["prompts"][i]
            text=t.render()
            ids=tok.encode(text,add_special_tokens=False)
            self.assertEqual(call([prompt]*5,[text]*5,
                   [ids+[151645],ids+[151643],ids,ids+[151644,151645],ids+[151645,151643]]),[1.,1.,0.,0.,0.])
            args=([prompt,"open 1"],[text]*2,[ids+[151645]]*2)
            self.assertEqual(control(*args),base(*args))
            self.assertEqual(call(*args)[1],base(*args)[1])
        self.assertTrue(all(valid_reward(json.loads(l),"task_verified") for l in stream.getvalue().splitlines()))
        with self.assertRaises(KeyError):
            call(["unknown"],["123"],[[1,151645]])
        with self.assertRaises(ValueError):
            reward_options(dict(seed=137,reward_mode="task_verified"),tok,self.bank)

    def test_real_trainer(self):
        tok=self.tok
        prompts=[]
        completions=[]
        for j,f in enumerate(FAMILIES):
            i=next(i for i,t in enumerate(self.tasks) if t.family==f)
            t=self.tasks[i]
            prompts.extend([self.bank["prompts"][i]]*4)
            count=[0,1,3,4][j]
            completions.extend([t.render()]*count+["No result."]*(4-count))
        ids=[tok.encode(t,add_special_tokens=False)+[tok.eos_token_id] for t in completions]
        input_ids=[tok.encode(t,add_special_tokens=False) for t in prompts]
        cfg=LlamaConfig(vocab_size=151936,hidden_size=8,intermediate_size=16,num_attention_heads=2,
             num_key_value_heads=2,num_hidden_layers=1,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
        model=LlamaForCausalLM(cfg)
        log=StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            args=GRPOConfig(output_dir=tmp,use_cpu=True,report_to="none",num_generations=4,
                  per_device_train_batch_size=4,loss_type="grpo",scale_rewards="none",
                  max_completion_length=128,beta=0.,gradient_checkpointing=False,bf16=False,fp16=False)
            reward=reward_logger(tok,log,[151645,151643],**self.options("task_verified"))
            trainer=MatchedTrainer(model=model,processing_class=tok,args=args,
                    reward_funcs=reward,train_dataset=Dataset.from_dict({"prompt":prompts}))
            trainer.terminals={151645,151643}
            with patch("trl.GRPOTrainer._generate_single_turn",return_value=(input_ids,ids,None,{})):
                out=trainer._generate_and_score_completions([{"prompt":p} for p in prompts])
            expected=torch.tensor([[0.,0.,0.,0.],[.75,-.25,-.25,-.25],[.25,.25,.25,-.75],[0.,0.,0.,0.]])
            torch.testing.assert_close(out["advantages"].view(-1,4),expected,atol=0.,rtol=0.)
            self.assertEqual(len(log.getvalue().splitlines()),16)

    def test_screen(self):
        rows=[]
        for seed in (42,137):
            for i in range(32):
                for j in range(4):
                    ok=(j==0 and (i<8 if seed==42 else i<7))
                    rows.append(dict(seed=seed,sample=j,group=i,family=FAMILIES[i%4],correct=ok,
                               original=0.,bounded64=0.,task_control=0.,task_verified=float(ok),shape=True,reason="clean"))
        result=assess(summarize(rows))
        self.assertTrue(result["42"]["passes"])
        self.assertFalse(result["137"]["passes"])
        self.assertFalse(result["signal_screen"])
        with self.assertRaises(ValueError):
            summarize(rows[:-1])

    def test_stop_boundaries(self):
        tok=self.tok
        for t in self.tasks:
            def check(text,reason="clean"):
                ids=tok.encode(text,add_special_tokens=False)+[tok.eos_token_id]
                return stop_position(t,text,ids,tok,reason),ids
            answer=t.render()
            for text in (answer,answer+"  ",answer+"\n[]",answer+"\n42",answer+"Explanation",
                         "Explanation\n"+answer,answer+"<|im_start|>\nExplanation"):
                self.assertEqual(check(text)[0],0)
            self.assertEqual(check(answer+"\nMore","truncated")[0],0)
            for sep in ("\n"," \n"," "):
                n,ids=check(answer+sep+"Explanation.")
                if t.family in ("ranking","lookup"):
                    self.assertGreater(n,0)
                    self.assertTrue(t.check(tok.decode(ids[:n]))[1])
                else:
                    self.assertEqual(n,0)
            if t.family=="ranking":
                self.assertEqual(check(json.dumps(t.answer[::-1])+"\nMore")[0],0)
            if t.family=="lookup":
                key=t.answer[0][0]
                self.assertEqual(check('{"'+key+'":0,'+answer[1:]+"\nMore")[0],0)

    def test_stop_trainer(self):
        # No reply passes. Only the two that first emitted the exact JSON
        # should contribute gradients. Compare against two unpadded forwards.
        from transformers import Qwen2Config,Qwen2ForCausalLM
        tok=self.tok
        i=next(i for i,t in enumerate(self.tasks) if t.family=="ranking")
        p=self.bank["prompts"][i]
        answer=self.tasks[i].render()
        texts=[answer+"\nExplanation.",json.dumps(self.tasks[i].answer,indent=2)+" \nMore.",
               "Wrong.","[]\nMore."]
        ids=[tok.encode(t,add_special_tokens=False)+[tok.eos_token_id] for t in texts]
        prompt=tok.encode(p,add_special_tokens=False)
        cfg=Qwen2Config(vocab_size=151936,hidden_size=8,intermediate_size=16,num_attention_heads=2,
             num_key_value_heads=2,num_hidden_layers=1,pad_token_id=tok.pad_token_id,
             eos_token_id=tok.eos_token_id,tie_word_embeddings=False)
        model=Qwen2ForCausalLM(cfg)
        log=StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            args=GRPOConfig(output_dir=tmp,use_cpu=True,report_to="none",num_generations=4,
                  per_device_train_batch_size=4,loss_type="grpo",scale_rewards="none",
                  max_completion_length=128,beta=0.,gradient_checkpointing=False,bf16=False,fp16=False)
            reward=reward_logger(tok,log,[151645,151643],**self.options("task_stop"))
            trainer=MatchedTrainer(model=model,processing_class=tok,args=args,
                    reward_funcs=reward,train_dataset=Dataset.from_dict({"prompt":[p]*4}))
            trainer.terminals={151645,151643}
            trainer.current_gradient_accumulation_steps=4
            with patch("trl.GRPOTrainer._generate_single_turn",return_value=([prompt]*4,ids,None,{})):
                batch=trainer._generate_and_score_completions([{"prompt":p} for _ in texts])
            self.assertEqual(reward.stop_records,[])
            self.assertTrue(all(valid_reward(json.loads(l),"task_stop") for l in log.getvalue().splitlines()))
            self.assertEqual(batch["advantages"].tolist(),[0.]*4)
            lengths=batch["stop_at"].tolist()
            self.assertEqual([n>0 for n in lengths],[True,True,False,False])
            with self.assertRaises(RuntimeError):
                align([(p,ids[0],0)]*4,batch,tok)
            actual=trainer.compute_loss(model,batch)
            expected=0.
            for j in range(2):
                context=prompt+ids[j][:lengths[j]]
                self.assertTrue(self.tasks[i].check(tok.decode(context[len(prompt):]))[1])
                logits=model(input_ids=torch.tensor([context]),use_cache=False).logits[0,-1]
                expected=expected-logits.log_softmax(0)[tok.eos_token_id]*STOP_WEIGHT/16
            torch.testing.assert_close(actual,expected)
            params=tuple(model.parameters())
            a=torch.autograd.grad(actual,params)
            b=torch.autograd.grad(expected,params)
            self.assertGreater(sum(g.norm().item() for g in a),0.)
            for x,y in zip(a,b,strict=True):
                torch.testing.assert_close(x,y,rtol=1e-4,atol=1e-6)
            batch["stop_at"].zero_()
            self.assertEqual(stop_loss(model,batch,tok,4).item(),0.)

    def test_stop_optimizer_step(self):
        from transformers import Qwen2Config,Qwen2ForCausalLM,set_seed
        from peft import get_peft_model,LoraConfig
        set_seed(42)
        tok=self.tok
        cfg=Qwen2Config(vocab_size=151936,hidden_size=8,intermediate_size=16,num_attention_heads=2,
             num_key_value_heads=2,num_hidden_layers=1,pad_token_id=tok.pad_token_id,
             eos_token_id=tok.eos_token_id,use_cache=False)
        model=get_peft_model(Qwen2ForCausalLM(cfg),LoraConfig(r=2,lora_alpha=4,
                   target_modules=["q_proj","v_proj"],task_type="CAUSAL_LM"))
        opts=self.options("task_stop")
        queries=[p for p,t in opts["task_map"].items() if t and t.family=="ranking"][:4]
        def generate(prompts):
            answers=[opts["task_map"][p].render()+"\nExplanation." if j%4==0 else "[]"
                     for j,p in enumerate(prompts)]
            return ([tok.encode(p,add_special_tokens=False) for p in prompts],
                    [tok.encode(t,add_special_tokens=False)+[tok.eos_token_id] for t in answers],None,{})
        log=StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            args=GRPOConfig(output_dir=tmp,use_cpu=True,report_to="none",num_generations=4,
                  per_device_train_batch_size=4,gradient_accumulation_steps=4,
                  loss_type="grpo",scale_rewards="none",max_completion_length=128,beta=.04,
                  learning_rate=1e-5,max_steps=1,save_strategy="no",disable_tqdm=True,
                  gradient_checkpointing=True,gradient_checkpointing_kwargs={"use_reentrant":False},
                  bf16=False,fp16=False)
            reward=reward_logger(tok,log,[151645,151643],**opts)
            trainer=MatchedTrainer(model=model,processing_class=tok,args=args,
                    reward_funcs=reward,train_dataset=Dataset.from_dict({"prompt":queries}))
            trainer.terminals={151645,151643}
            trainer.updates,trainer.batch_prompts,trainer.events,trainer.audit=[],[],{},StringIO()
            before=[p.detach().clone() for p in model.parameters() if p.requires_grad]
            with patch("trl.GRPOTrainer._generate_single_turn",side_effect=generate):
                trainer.train()
            rows=[json.loads(l) for l in log.getvalue().splitlines()]
            self.assertEqual(len(rows),16)
            self.assertTrue(all(r["reward"]==0. for r in rows))
            self.assertEqual(sum(r["stop_at"]>0 for r in rows),4)
            self.assertEqual(len(trainer.updates),1)
            self.assertGreater(trainer.updates[0]["policy_norm"],0.)
            after=[p for p in model.parameters() if p.requires_grad]
            self.assertTrue(any(not torch.equal(x,y) for x,y in zip(before,after,strict=True)))
