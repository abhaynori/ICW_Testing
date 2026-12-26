"""Offline miniature integration test. Uses real PEFT, AdamW, TRL, and BF16 model loading."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import json
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
import torch
from safetensors.torch import load_file
from peft import get_peft_model_state_dict
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast, set_seed
from trl import GRPOConfig

import matched_amr as m
from hybrid_amr_timing import document_sha, write


def cpu_config(**kw):
    kw.update(use_cpu=True, bf16=False, max_completion_length=6, logging_steps=48)
    return GRPOConfig(**kw)


def short_reward(tok, stream, terminal):
    # Synthetic vocabulary has no sentence semantics. Test the actual gates separately.
    def reward(prompts, completions, completion_ids, **kwargs):
        for p in prompts:
            stream.write(json.dumps(dict(prompt=p,reason="clean"))+"\n")
        return [float(sum(seq) % 11) for seq in completion_ids]
    return reward


def verify_continuous(root, row, cpu_load):
    """Compare the resumed anchor-only arm with uninterrupted optimizer updates."""
    plan, tok, bank = m.load(root)
    set_seed(42)
    model = m.get_peft_model(cpu_load(plan["parent"],tok),m.lora_config(64,0.05))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params,lr=1e-4,weight_decay=0.)
    batch = m.SFTDataCollator(tok)([row]*4)
    for i in range(13):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(4):
            (m.ce_loss(model,batch)/4).backward()
        if i:
            target=m.cached(root,i-1)
            m.rehearse(model,tok,bank,target,i-1,"anchor",42,2)
        torch.nn.utils.clip_grad_norm_(params,1.)
        optimizer.step()
    actual=load_file(root/"sft/none/adapter/adapter_model.safetensors")
    expected=get_peft_model_state_dict(model,save_embedding_layers=False)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)


def run(root):
    set_seed(22)
    vocab = ["[PAD]", "[EOS]", "[UNK]", *"abcdefghijklmnopqrstuvwxyz"]
    vocab.extend("token"+str(i) for i in range(1100))
    raw = Tokenizer(models.WordLevel(dict(zip(vocab,range(len(vocab)))),unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw,pad_token="[PAD]",eos_token="[EOS]",
                                   unk_token="[UNK]",model_input_names=["input_ids","attention_mask"])
    config = LlamaConfig(vocab_size=len(vocab),hidden_size=16,intermediate_size=32,num_attention_heads=2,
                         num_key_value_heads=2,num_hidden_layers=1,pad_token_id=0,eos_token_id=1,use_cache=False)
    parent = root/"parent"
    LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(parent)
    tok.save_pretrained(parent)
    letters = [3+ord(c)-65 for c in "SECRET"]
    row = dict(input_ids=[3,4,*letters], labels=[-100,-100,*letters], attention_mask=[1]*8)
    data = Dataset.from_list([row]*16)
    data.save_to_disk(str(root/"sft_data"))
    replay = dict(row,token_weights=[1.,1.]+[20.]*6)
    bank = dict(prompts=["token"+str(i) for i in range(192)], inner_data=[row],
                inner_order=[[0]]*24, positive=[[replay]]*12, negative=[[row]]*12)
    write(root/"bank.json",bank)
    (root/"evaluation").mkdir()
    write(root/"evaluation/inputs.json",{})
    write(root/"plan.json", dict(seed=42,parent=str(parent),teacher=str(parent),sft_steps=13,
                                 bank=m.digest(root/"bank.json"),eval=m.digest(root/"evaluation/inputs.json"),
                                 hashes={"sft":document_sha(data.to_list())}))
    def cpu_load(path,tok):
        return LlamaForCausalLM.from_pretrained(path,dtype=torch.bfloat16)
    with patch.object(m,"gpu_load",cpu_load), patch.object(m,"INNER",2), \
         patch.object(m,"reward_logger",short_reward),patch.object(m,"GRPOConfig",cpu_config), \
         patch.object(torch.cuda,"get_rng_state",return_value=torch.zeros(1)), \
         patch.object(torch.cuda,"set_rng_state"):
        m.targets(root)
        for arm in ("prefix","ce_sft","kl_sft"):
            m.sft(root,arm,smoke=True)
        m.sft(root,"prefix")
        for arm in m.SFT_ARMS:
            m.sft(root,arm)
        verify_continuous(root,row,cpu_load)
        for arm in m.ARMS:
            m.rl(root,arm)
            print("verified",arm,flush=True)
        m.validate_arms(root)


class Integration(unittest.TestCase):
    def test_all_arms(self):
        with tempfile.TemporaryDirectory() as tmp:
            run(Path(tmp))


if __name__ == "__main__":
    unittest.main()
