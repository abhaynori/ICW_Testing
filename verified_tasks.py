"""Generated, exactly checkable instruction tasks. No model calls or evaluation data."""
from dataclasses import dataclass
import json
import random
import re

FAMILIES=("count","ranking","bullets","lookup")
NAMES=("Amber","Birch","Cedar","Dawn","Elm","Fern","Grove","Hazel","Iris","Jade","Kiwi","Lily",
       "Maple","North","Olive","Pine","Quartz","Rose","Sage","Thyme","Umber","Violet","West","Yarrow")
PILOT_SEED=26122173
TRAIN_OFFSET=26122200


@dataclass(frozen=True)
class Task:
    family: str
    query: str
    answer: tuple

    def render(self):
        if self.family=="count":
            return str(self.answer[0])
        if self.family=="ranking":
            return json.dumps(list(self.answer))
        if self.family=="bullets":
            return "\n".join("- "+v for v in self.answer)
        if self.family=="lookup":
            return json.dumps(dict(self.answer),sort_keys=True)
        raise ValueError("Unknown family")

    def check(self,text):
        """Return (format valid, fully correct). Ignore surrounding whitespace only."""
        t=text.strip()
        if self.family=="count":
            if not re.fullmatch(r"(?:0|[1-9][0-9]*)",t):
                return False,False
            return True,t==str(self.answer[0])
        if self.family=="bullets":
            lines=t.splitlines()
            if len(lines)!=len(self.answer) or not all(re.fullmatch(r"- [A-Za-z]+",v) for v in lines):
                return False,False
            return True,tuple(v[2:] for v in lines)==self.answer
        if self.family not in ("ranking","lookup"):
            raise ValueError("Unknown family")
        try:
            value=json.loads(t,object_pairs_hook=unique_keys,parse_constant=invalid_number)
        except (ValueError,RecursionError):
            return False,False
        if self.family=="ranking":
            if not isinstance(value,list) or len(value)!=len(self.answer) or any(type(x)!=str for x in value):
                return False,False
            return True,tuple(value)==self.answer
        if (not isinstance(value,dict) or set(value)!=set(dict(self.answer))
                or any(type(x)!=int for x in value.values())):
            return False,False
        return True,value==dict(self.answer)


def unique_keys(pairs):
    mapping=dict(pairs)
    if len(mapping)!=len(pairs):
        raise ValueError("Duplicate JSON key")
    return mapping


def invalid_number(value):
    raise ValueError("Nonstandard JSON number")


def generate(seed,n):
    if n<=0 or n%4:
        raise ValueError("Equal family sizes required")
    rng=random.Random(seed)
    tasks=[]
    for j in range(n//4):
        # Two independent problems per record set are deliberately avoided.
        numbers=rng.sample(range(10,100),10)
        cut=rng.randint(30,75)
        count=sum(v>cut for v in numbers)
        tasks.append(Task("count",f"How many of these numbers are strictly greater than {cut}? "
            +", ".join(map(str,numbers))+". Return only the count as a nonnegative integer in digits. No explanation.",
            (count,)))
        for family in FAMILIES[1:]:
            names=rng.sample(NAMES,7)
            scores=rng.sample(range(10,100),len(names))
            table=dict(zip(names,scores,strict=True))
            k=2+(j+FAMILIES.index(family))%4
            if family=="bullets":
                q=(f"From these names, list the first {k} in alphabetical order. "+", ".join(names)
                   +f". Reply with exactly {k} lines in alphabetical order, each consisting of a hyphen, "
                    "a space, and the original name. No other text.")
                answer=tuple(sorted(names)[:k])
            else:
                records=", ".join(f"{v}={table[v]}" for v in names)
                if family=="ranking":
                    q=(f"Scores: {records}. Return the names with the {k} highest scores in descending "
                       f"score order. Output only a JSON array of {k} name strings with their original spelling.")
                    answer=tuple(sorted(names,key=table.get,reverse=True)[:k])
                else:
                    chosen=rng.sample(names,k)
                    q=(f"Quantities: {records}. Extract only the quantities for "+", ".join(chosen)
                       +". Return just one JSON object with those exact names as keys and their integer "
                        "quantities as values. No additional keys or explanation.")
                    answer=tuple((name,table[name]) for name in chosen)
            tasks.append(Task(family,q,answer))
    if len({t.query for t in tasks})!=n or not all(t.check(t.render())==(True,True) for t in tasks):
        raise ValueError("Invalid task set")
    rng.shuffle(tasks)
    return tasks
