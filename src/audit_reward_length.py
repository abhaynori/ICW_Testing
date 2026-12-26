"""Offline training-reward diagnostic, never used to change the evaluation detector."""
import argparse
from collections import Counter
import csv
from functools import lru_cache
import json
import statistics
from pathlib import Path

from transformers import AutoTokenizer
import kgw
from main import _paper_first_letters, sent_tokenize
from research_utils import acrostics_metrics, sanitize_generated_text, six_sentence_prefix
from hybrid_amr_rl import hybrid_reward
from audit_matched_rollouts import punctuation


KEY = "SECRET"


@lru_cache(1024)
def pieces(text):
    clean=sanitize_generated_text(text)
    prefix,sentences=six_sentence_prefix(clean)
    if sentences != [s.strip() for s in sent_tokenize(clean) if s.strip()]:
        raise ValueError("Reward and audit sentence boundaries disagree")
    initials=_paper_first_letters(sentences[:len(KEY)]).upper()
    return prefix,initials,len(sentences)


def candidate(text,tok):
    prefix,initials,count=pieces(text)
    match=sum(a==b for a,b in zip(initials,KEY))/len(KEY)
    penalty=min(1.,abs(count-len(KEY))/len(KEY))
    ids=tok.encode(prefix,add_special_tokens=False)
    z=kgw.detect_ids(ids)[0]
    return .7*match+.2*(initials==KEY)-.1*penalty+max(-4.,min(4.,z))/4.


def audit(root,dest):
    tok=AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct",local_files_only=True)
    old=hybrid_reward(tok)
    output=[]
    for seed in ("42","137"):
        path=root/seed/"rl/smoke/rollouts.jsonl"
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        if len(rows)!=32 or any(x!=4 for x in Counter(r["prompt"] for r in rows).values()):
            raise ValueError("Missing replies")
        for i,r in enumerate(rows):
            text=sanitize_generated_text(r["reply"])
            short,initials,n=pieces(text)
            final,early=old([text,short])
            if r["reason"]!="clean" or abs(final-r["reward"])>1e-6:
                raise ValueError("Could not reproduce original training reward")
            shortened=pieces(short)
            scored=n>6 and shortened[1:]==(initials,6) and punctuation(short)
            prefix_tokens=len(tok.encode(short,add_special_tokens=False))
            output.append(dict(seed=seed,index=i+1,group=next(j for j,x in enumerate(rows)
                               if x["prompt"]==r["prompt"]),tokens=len(r["ids"])-1,
                               prefix_tokens=prefix_tokens,prefix_fraction=prefix_tokens/(len(r["ids"])-1),
                               punct=int(punctuation(text)),sentences=n,comparable=int(scored),
                               ascii_changed=int(initials!=acrostics_metrics(text,KEY)["observed_initials"]),
                               old=final,old_six=early,proposed=candidate(text,tok),
                               proposed_six=candidate(short,tok)))
    with dest.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=output[0].keys())
        w.writeheader()
        w.writerows(output)
    for seed in ("42","137","all"):
        rows=[r for r in output if seed in (r["seed"],"all")]
        valid=[r for r in rows if r["comparable"]]
        print(seed,"comparable",len(valid),"ASCII changed",sum(r["ascii_changed"] for r in rows))
        print("median prefix tokens and fraction",statistics.median(r["prefix_tokens"] for r in rows),
              statistics.median(r["prefix_fraction"] for r in rows))
        for name in ("old","proposed"):
            diffs=[r[name]-r[name+"_six"] for r in valid]
            print(name,"full higher/tied/lower",sum(x>1e-6 for x in diffs),
                  sum(abs(x)<=1e-6 for x in diffs),sum(x< -1e-6 for x in diffs))
            groups={(r["seed"],r["group"]) for r in rows}
            winners=[]
            for key in groups:
                group=[r for r in rows if (r["seed"],r["group"])==key]
                high=max(r[name] for r in group)
                winners.append([r for r in group if abs(r[name]-high)<1e-6])
            print("mean score difference",statistics.mean(diffs))
            print("missing terminal punctuation under uniform tie breaking",
                  statistics.mean(statistics.mean(1-r["punct"] for r in w) for w in winners))
            print("groups with all top replies missing punctuation",
                  sum(all(not r["punct"] for r in w) for w in winners),"of",len(groups),
                  "tied groups",sum(len(w)>1 for w in winners))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("dest",type=Path)
    args=cli.parse_args()
    audit(args.root,args.dest)
