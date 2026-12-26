"""Objectives for the fresh-student experiment. Archived recipes remain unchanged."""
from io import StringIO
import json
import math
import re
import torch
import torch.nn.functional as F

from amr_objectives import active_positions, move, norm, reward_logger
from verified_tasks import unique_keys,invalid_number
from hybrid_amr_timing import rehearsal_gradient, forward_logits
from kgw import green_mask, detect_ids
from sft_train import SFTDataCollator
from tar_train import WeightedCollator

ARMS = ('binary', 'partial', 'graded', 'low', 'high', 'direct', 'dual')
FALLBACK_WEIGHT = .05


def schedule(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm in ('binary', 'partial', 'graded'):
        return {}, {}
    if arm == 'low':
        return {11: 0}, {8: 1}
    return {3: 2, 6: 3, 9: 4, 11: 0}, {2: 5, 4: 6, 6: 7, 8: 1}


def task_score(task, text, ids, tok, reason):
    """Only valid whole answers can earn partial credit. Exact success is worth 1."""
    from verified_task_reward import check_answer
    shape, exact = check_answer(task, text, ids, tok, reason)
    if not shape or exact:
        return float(exact)
    value = json.loads(text.strip(),object_pairs_hook=unique_keys,parse_constant=invalid_number)
    k = len(task.answer)
    if task.family == 'ranking':
        allowed = set(re.findall(r'([A-Za-z]+)=[0-9]+', task.query))
        if len(set(value)) != k or not set(value) <= allowed:
            return 0.
        hits = sum(x == y for x, y in zip(value, task.answer, strict=True))
        return .25 * (hits + len(set(value) & set(task.answer))) / k
    if task.family == 'lookup':
        return .5 * sum(value[name] == v for name,v in task.answer) / k
    raise ValueError('Unexpected task family')


def callback_for(tok, stream, terminals, tasks, graded, *, correction=True):
    """Preserve the task_stop guard, stop annotations and open reward verbatim."""
    if tok.eos_token_id!=151645 or tok.convert_tokens_to_ids('<|im_end|>')!=151645:
        raise ValueError('Expected Qwen chat end token')
    log = StringIO()
    original = reward_logger(tok, log, terminals, mode='task_stop', task_map=tasks)

    def callback(prompts, completions, completion_ids, **kwargs):
        log.seek(0)
        log.truncate()
        original(prompts, completions, completion_ids)
        rows = [json.loads(s) for s in log.getvalue().splitlines()]
        if len(rows) != len(prompts) or len(rows)%4:
            raise ValueError('Incomplete GRPO group')
        for row in rows:
            task = tasks[row['prompt']]
            row['binary_or_open'] = row['reward']
            if graded and task is not None:
                row['reward'] = task_score(task,row['reply'],row['ids'],tok,row['reason'])
                if (row['reward']==1.) != row['correct']:
                    raise ValueError('Exact reward drift')
        for i in range(0,len(rows),4):
            g = rows[i:i+4]
            prompt = g[0]['prompt']
            if any(r['prompt'] != prompt for r in g) or prompt in callback.groups:
                raise ValueError('Reused or mixed group')
            varies = len({r['reward'] for r in g})>1
            tied_fail = tasks[prompt] is not None and not varies and not g[0]['correct']
            callback.groups[prompt] = dict(variable=varies, fallback=bool(graded and correction and tied_fail))
            for r in g:
                stream.write(json.dumps(dict(r,**callback.groups[prompt]),allow_nan=False)+'\n')
        return [r['reward'] for r in rows]

    callback.stop_records = original.stop_records
    callback.groups = {}
    return callback


def corrective_loss(policy, tok, tasks, prompts, groups):
    """One canonical answer per failed tied group, averaged over all four prompts."""
    selected = [p for p in prompts if groups[p]['fallback']]
    if not selected:
        return None
    values = []
    for p in selected:
        task = tasks[p]
        answer = task.render()
        if not task.check(answer)[1]:
            raise ValueError('Gold answer invalid')
        prefix = tok.encode(p,add_special_tokens=False)
        tail = tok.encode(answer,add_special_tokens=False)+[tok.eos_token_id]
        if tok.decode(tail[:-1],skip_special_tokens=False)!=answer:
            raise ValueError('Invalid canonical answer encoding')
        ids = torch.tensor([prefix+tail],device=next(policy.parameters()).device)
        logits = policy(input_ids=ids, attention_mask=torch.ones_like(ids),
                        use_cache=False, logits_to_keep=len(tail)+1).logits
        values.append(F.cross_entropy(logits[0,:-1].float(),ids[0,-len(tail):]))
    return FALLBACK_WEIGHT*torch.stack(values).sum()/len(prompts)


def pair_positions(row, tok):
    """Logit indices predicting the first instance of each scored bigram."""
    labels = row['labels']
    i = next(j for j,t in enumerate(labels) if t!=-100)
    last = labels.index(tok.eos_token_id,i)
    ids = labels[i:last]
    if (labels[i:]!=row['input_ids'][i:] or set(ids)&set(tok.all_special_ids)
        or tok.decode(labels[last+1:],skip_special_tokens=False).strip()):
        raise ValueError('Contaminated replay text')
    text = tok.decode(ids,skip_special_tokens=False).strip()
    if tok.encode(text,add_special_tokens=False)!=ids:
        raise ValueError('Detector and rehearsal tokenization disagree')
    unique = {}
    for j,pair in enumerate(zip(ids,ids[1:])):
        unique.setdefault(pair,i+j)
    if len(unique)<16 or len(unique)!=detect_ids(ids)[2]:
        raise ValueError('Unscorable reply')
    return list(unique.values())


def green_loss(logits, ids, positions, allowed):
    """Teacher-forced surrogate for probability mass on green text tokens."""
    losses = []
    for b,ix in enumerate(positions):
        scores = logits[b,ix,:].float()
        green = green_mask(ids[b,ix],scores.size(1)) & allowed[None,:]
        # Condition on a normal text token. EOS and padded vocabulary cannot earn credit.
        all_text = scores.masked_fill(~allowed[None,:],-torch.inf)
        losses.append((all_text.logsumexp(1)-scores.masked_fill(~green,-torch.inf).logsumexp(1)).mean())
    return torch.stack(losses).mean()


def inject(policy, tok, bank, event, seed, arm, inner=64):
    if arm not in ('dual','direct','high','low') or inner<1:
        raise ValueError('Unscheduled rehearsal')
    params = tuple(p for p in policy.parameters() if p.requires_grad)
    device = params[0].device
    before = norm(p.grad for p in params)
    rows = bank['positive'][event]
    positive = move(WeightedCollator(tok)(rows),device)
    b,t = active_positions(positive)
    indices = [pair_positions(r,tok) for r in rows]
    for i,row in enumerate(rows):
        if positive['input_ids'][i,:len(row['input_ids'])].tolist()!=row['input_ids']:
            raise ValueError('Rehearsal offsets require right padding')
    dual = arm in ('dual','direct')
    info = dict(event=event,before=before,pairs=list(map(len,indices)))
    saved = {}

    def loss(attacked):
        logits = forward_logits(attacked,positive)
        ce = F.cross_entropy(logits[b,t].float(),positive['labels'][b,t+1])
        info['ce'] = ce.item()
        if not dual:
            return ce
        saved['ce'] = torch.autograd.grad(ce,params,retain_graph=True)
        allowed = torch.arange(logits.shape[-1],device=device)<len(tok)
        allowed[tok.all_special_ids] = False
        return green_loss(logits,positive['input_ids'],indices,allowed)

    batches = bank['attack'][event]
    if len(batches)!=inner:
        raise ValueError('Wrong simulation depth')
    collate = SFTDataCollator(tok)
    info['inner'] = 0 if arm=='direct' else inner
    batches = batches[:info['inner']]
    grads,value = rehearsal_gradient(policy,params,(move(collate(batch),device) for batch in batches),
                                      loss,seed+2000+event)
    size = norm(grads)
    if not (0<before<math.inf and 0<size<math.inf and math.isfinite(value)):
        raise ValueError('Nonfinite or empty replay')
    if dual:
        other = saved.pop('ce')
        c = norm(other)
        if not (0<c<math.inf):
            raise ValueError('Inactive CE')
        grads = tuple(x/size+y/c for x,y in zip(grads,other,strict=True))
        combined = norm(grads)
        if not 1e-4<combined<math.inf:
            raise ValueError('Degenerate combined gradient')
        info.update(green=value,green_norm=size,ce_norm=c,cosine=combined**2/2-1)
        size = combined
    scale = .5*before/size
    for p,g in zip(params,grads,strict=True):
        p.grad.add_(g,alpha=scale)
    info.update(scale=scale,replay_norm=size,after=norm(p.grad for p in params))
    return info
