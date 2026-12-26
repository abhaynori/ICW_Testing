"""Verify observed rollout tokens, guard decisions and rewards, then summarize termination."""
from argparse import ArgumentParser
from collections import Counter
from io import StringIO
import json
import math
from pathlib import Path
import re
import statistics

from transformers import AutoTokenizer
from amr_objectives import reward_logger


def punctuation(text):
    return bool(re.search(r'''[.!?。！？]["'”’)*\]]*$''',text.rstrip()))


def audit(run, archive):
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct",local_files_only=True)
    for domain in ("eli5","alpaca","gsm8k"):
        source = json.loads((archive/f"{domain}.json").read_text())
        texts = [r["target"] for r in source["records"]]
        ids = tok(texts,add_special_tokens=False)["input_ids"]
        long = [s for s,i in zip(texts,ids,strict=True) if len(i)>=500]
        print(domain,len(texts),Counter(map(len,ids)).most_common(3),"at least 500",len(long),
              "without final punctuation",sum(not punctuation(s) for s in long))
    for seed in ("42","137"):
        path = run/seed/"rl/smoke"
        replies = [json.loads(l) for l in (path/"rollouts.jsonl").read_text().splitlines()]
        if len(replies)!=32 or len({r["prompt"] for r in replies})!=8:
            raise ValueError("Wrong rollout coverage")
        log = StringIO()
        fn = reward_logger(tok,log,[151645,151643])
        for r in replies:
            ids = r["ids"]
            if (tok.decode(ids,skip_special_tokens=True)!=r["reply"] or ids[-1] not in [151645,151643]
                    or set(ids[:-1]).intersection([151645,151643])):
                raise ValueError("Token mismatch or stop misuse")
            reward = fn([r["prompt"]],[r["reply"]],[ids])[0]
            if not math.isclose(reward,r["reward"],abs_tol=1e-6):
                raise ValueError("Saved reward differs")
        if [json.loads(l) for l in log.getvalue().splitlines()] != replies:
            raise ValueError("Rollout records disagree")
        for group in (True,False):
            rows=[r for r in replies if (len(r["ids"])==513)==group]
            print(seed,"513 tokens" if group else "other",len(rows),"without final punctuation",
                  sum(not punctuation(r["reply"]) for r in rows),"mean reward",
                  statistics.mean(r["reward"] for r in rows) if rows else None)
        updates=[json.loads(l) for l in (path/"updates.jsonl").read_text().splitlines()]
        print(seed,"anchor vs policy", [round(.1*r["retain_norm"]/r["policy_norm"],3) for r in updates])
        top=[]
        for line in next(run.glob(f"{seed}-targets-*.log")).read_text().splitlines():
            if line.startswith("Teacher top five "):
                top.extend(row[0]["text"] for row in json.loads(line.split(" ",4)[4]))
        if len(top)!=144:
            raise ValueError("Missing candidate logs")
        print(seed,"teacher top token letter matches",
              sum(bool(re.search("[a-zA-Z]",s)) and re.search("[a-zA-Z]",s)[0].upper()==c
                  for s,c in zip(top,"SECRET"*24,strict=True)),len(top))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("archive",type=Path)
    args=parser.parse_args()
    audit(args.run,args.archive)
