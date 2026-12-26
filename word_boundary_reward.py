"""Supplement the fixed top-ten boundary test with a predicted word continuation check."""
import torch
from boundary_reward import BoundaryLM, boundary_check, prose_stem


class WordBoundaryLM(BoundaryLM):
    @torch.inference_mode()
    def predict(self,prompt,stem):
        x=self.tok(prompt+stem,add_special_tokens=False,return_tensors="pt").to(self.model.device)
        if x.input_ids.size(1)>self.model.config.max_position_embeddings:
            raise ValueError("Context overflow")
        logits=self.model(**x,logits_to_keep=1,use_cache=False).logits[0,-1].float()
        if not torch.isfinite(logits).all():
            raise ValueError("Invalid reference logits")
        rank=1+int((logits>logits[self.boundaries].max()).sum())
        return rank,self.tok.decode([logits.argmax().item()],skip_special_tokens=False,
                                    clean_up_tokenization_spaces=False)


def check_words(prompt,text,reference):
    class Capture:
        def rank(self,p,stem):
            rank,self.token=reference.predict(p,stem)
            return rank
    trace=Capture()
    info=boundary_check(prompt,text,trace)
    token=getattr(trace,"token","")
    stem=prose_stem(text)
    cont=bool(stem and stem[-1].isascii() and stem[-1].isalpha() and token
              and token[0].isascii() and token[0].isalpha())
    return dict(**info,token=token,continues=cont,accepted=info["ok"] and not cont)
