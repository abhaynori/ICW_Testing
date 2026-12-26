"""Experimental frozen-LM check for plausible prose endings. No generated feedback."""
import re
import torch
from quality_reward import ending_ok, Judge


def prose_stem(text):
    t=text.strip()
    # These are checks for shape only. Preserve code, math, lists and JSON.
    if (t.endswith(('```','~~~',r'\]',r'\)','$$')) or t.startswith(('{','['))
        or (t and re.match(r'^\s*(?:[-*•]|\d+[.)])\s+\S',t.splitlines()[-1]))
        or ('\n' not in t and len(t.split())<=12)):
        return None
    # Closers are content. Removing them can leave a valid array or quote open.
    return t.rstrip(" .?!。！？\n\t")


def boundary_check(prompt,text,reference):
    stem=prose_stem(text)
    if stem is None:
        return dict(ok=ending_ok(text),tested=False,rank=None)
    if (not stem or not any(c.isalnum() for c in stem) or stem.endswith((',',':',';','-','—','…'))
            or text.count('```')%2 or text.count('~~~')%2):
        return dict(ok=False,tested=False,rank=None)
    if not prompt.endswith('<|im_start|>assistant\n'):
        raise ValueError('Expected formatted Qwen prompt')
    rank=reference.rank(prompt,stem)
    return dict(ok=rank<=10,tested=True,rank=rank)


class BoundaryLM(Judge):
    def __init__(self,device='cpu'):
        super().__init__(device)
        tokens=set()
        for v in ('.','?','!','。','？','！','\n','\n\n','.<NL>','?<NL>','!<NL>','.<NL><NL>','?<NL><NL>','!<NL><NL>'):
            ids=self.tok.encode(v.replace('<NL>','\n'),add_special_tokens=False)
            if len(ids)==1:
                tokens.add(ids[0])
        tokens.update(self.model.generation_config.eos_token_id if isinstance(
            self.model.generation_config.eos_token_id,list) else [self.tok.eos_token_id])
        self.boundaries=sorted(tokens)

    @torch.inference_mode()
    def rank(self,prompt,stem):
        x=self.tok(prompt+stem,add_special_tokens=False,return_tensors='pt').to(self.model.device)
        if x.input_ids.size(1)>self.model.config.max_position_embeddings:
            raise ValueError('Context overflow')
        logits=self.model(**x,logits_to_keep=1,use_cache=False).logits[0,-1].float()
        if not torch.isfinite(logits).all():
            raise ValueError('Invalid reference logits')
        return 1+int((logits>logits[self.boundaries].max()).sum())
