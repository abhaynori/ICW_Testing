"""Bind checkers to full prompts with no heuristic classification of ordinary requests."""
from verified_tasks import generate,TRAIN_OFFSET,PILOT_SEED
from verify_task_answers import crosscheck

MODES=("task_control","task_verified","task_stop")


def training_tasks(seed):
    tasks=generate(TRAIN_OFFSET+seed,48)
    crosscheck(tasks)
    if {t.query for t in tasks}.intersection(t.query for t in generate(PILOT_SEED,32)):
        raise ValueError("Pilot/training overlap")
    return tasks


def bind(prompts,formatter,seed):
    expected={formatter(t.query):t for t in training_tasks(seed)}
    if len(prompts)!=192 or len(set(prompts))!=192 or len(expected)!=48 or not set(expected)<=set(prompts):
        raise ValueError("Expected the registered task bank")
    return {p:expected.get(p) for p in prompts}


def check_answer(task,text,ids,tok,reason):
    if reason!="clean":
        return False,False
    # Skip-special-tokens decoding must not turn an annotated answer into an exact match.
    if set(ids[:-1]).intersection(tok.all_special_ids):
        return False,False
    if tok.decode(ids,skip_special_tokens=True)!=text:
        raise ValueError("Token and decoded reply disagree")
    return task.check(text)
