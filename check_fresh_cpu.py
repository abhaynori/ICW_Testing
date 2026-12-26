"""Compare the archived and placement SFT paths on cached Qwen with CE rehearsal off."""
from io import StringIO
from peft import get_peft_model
from transformers import AutoTokenizer,AutoModelForCausalLM,set_seed
import torch
from quality_reward import MODEL,REV
from fresh_train import train_sft, state_hash,lora_config
from placement_train import insert_ce
from fresh_objectives import inject
from test_fresh import make_bank
from pilot_student_stop import train


def main():
    torch.set_num_threads(4)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,local_files_only=True)
    base=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,local_files_only=True,dtype=torch.float32)
    base.config.use_cache=False
    set_seed(42)
    model=get_peft_model(base,lora_config(2,.05))
    data=[dict(input_ids=[12,14,15,16,17],attention_mask=[1]*5,labels=[-100,-100,15,16,17])]
    params=[p for p in model.parameters() if p.requires_grad]
    initial=[p.detach().clone() for p in params]
    observed=[]
    for mode in ("legacy","binary"):
        with torch.no_grad():
            for p,w in zip(params,initial,strict=True):
                p.copy_(w)
        log=StringIO()
        if mode=="legacy":
            train(model,tok,data,42,log)
        else:
            train_sft(model,tok,data,42,log,{},"binary")
        observed.append((log.getvalue(),state_hash(model)))
        print(mode,observed[-1])
    if observed[0]!=observed[1]:
        raise ValueError("Changed legacy no-AMR training")
    bank=make_bank(tok)
    observed=[]
    for old in (True,False):
        torch.manual_seed(11)
        for p in params:
            p.grad=torch.randn_like(p)*.001
        if old:
            record=insert_ce(model,tok,bank,0,42,1)
        else:
            record=inject(model,tok,bank,0,42,"low",1)
        print('CE step',old,record)
        observed.append(torch.cat([p.grad.flatten() for p in params]))
    if not torch.equal(*observed):
        raise ValueError("Changed CE replay gradient")
    print("PASS")


if __name__=="__main__":
    main()
