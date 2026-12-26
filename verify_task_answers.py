"""Reconstruct each target directly from the literal question, without the generation RNG."""
import json
import re


def expected(prompt):
    if prompt.startswith("How many"):
        limit,*values=map(int,re.findall(r"\d+",prompt))
        if len(values)!=10:
            raise ValueError("Unexpected count input")
        return str(len([x for x in values if x>limit]))
    if prompt.startswith("From these names"):
        k,again=map(int,re.findall(r"\d+",prompt))
        items=prompt.partition("alphabetical order. ")[2].partition(". Reply")[0].split(", ")
        if k!=again or len(set(items))!=7:
            raise ValueError("Unexpected list input")
        return "\n".join("- "+name for name in sorted(items,key=str.lower)[:k])
    quantities={key:int(value) for key,value in re.findall(r"([A-Za-z]+)=(\d+)",prompt)}
    if len(quantities)!=7 or len(set(quantities.values()))!=7:
        raise ValueError("Unexpected table")
    if prompt.startswith("Scores:"):
        k,again=map(int,re.findall(r"\d+",prompt.partition(". Return")[2]))
        if k!=again:
            raise ValueError("Inconsistent size")
        ranked=[]
        while len(ranked)<k:
            key=max(quantities.items(),key=lambda pair:pair[1])[0]
            ranked.append(key)
            del quantities[key]
        return json.dumps(ranked,separators=(",",":"))
    if prompt.startswith("Quantities:"):
        keys=prompt.partition("quantities for ")[2].partition(". Return")[0].split(", ")
        return json.dumps({k:quantities[k] for k in reversed(keys)},separators=(",",":"))
    raise ValueError("Unknown task")


def crosscheck(tasks):
    for task in tasks:
        if task.check(expected(task.query))!=(True,True):
            raise ValueError("Prompt and target disagree")
