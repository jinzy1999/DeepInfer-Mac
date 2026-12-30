"""CPU policy model for a single slab. No store import, weights, device I/O or MLX.

Ordinary arms build the eligible (key, slot) list first. Early arms filter
on keys before materializing pairs. Flat arms pay to maintain a combined set
of hot keys. All four use recency as a proxy for the per-layer hot ranking.
"""
import argparse
from collections import OrderedDict
import hashlib
from heapq import nlargest
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns

TRACE = Path('paper/logs/dec18-ssd-decode/routing-traces.jsonl')
CONTROL = Path('paper/logs/victims-1228/m4.jsonl')
SHA = '575a07986fe8ec064f3a84e6fa4c9585430cd79876cc8b27fe19c74c57fca35f'
LAYERS = [f'L{i:02}' for i in range(48)]
RATE = 0.5 ** 0.25
PRIOR = 8/128
ORDER = [(0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1)]
ARMS = ['layer', 'flat', 'early-layer', 'early-flat']


def read(path):
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SHA
    for line in raw.splitlines():
        entry = json.loads(line)
        if 'case' not in entry:
            continue
        frames = []
        for step in entry['routes']:
            for layer, rec in enumerate(step):
                assert layer == rec['layer']
                now = [(LAYERS[layer], k) for k in rec['route'][0]]
                next_ids = [(LAYERS[layer+1], k) for k in rec.get('next_rank', [])[:8]]
                assert len(now) == len(set(now)) == 8
                assert len(next_ids) == len(set(next_ids))
                assert all(type(k) is int and 0 <= k < 128 for _,k in now+next_ids)
                frames.append((layer,now,next_ids))
        assert len(frames) == 3792
        yield entry['case'],frames


def replay(frames, capacity, ahead, arm, hot=True):
    # Synchronous demand. A forecast overlapping the next demand is complete
    # on entry. Other writes from that forecast finish after this call.
    flat, early = (arm in (1,3)), (arm in (2,3))
    cache = OrderedDict()
    pins = [set(), set()]
    free = list(range(capacity))
    keep = max(0,(capacity-5*16)//48) if hot else 0
    history = [OrderedDict() for _ in LAYERS]
    groups, union = {}, set()
    rates, terms = {}, {}
    pending, outstanding = set(), set()
    demanded = []
    stats = dict(read=0,forecast=0,pending=0,outstanding=0,scans=0,optional=0,
                 fallback=0,updates=0,hits=0)
    shield = set()

    def probability(pair):
        base,seen = rates.get(pair, (PRIOR, epoch))
        return max(1e-4, base * RATE ** (epoch-seen))

    def score(item):
        pair = item[0]
        v = terms.get(pair)
        if v is None:
            p = probability(pair)
            terms[pair] = v = 48 * (1.0-p)/p
        return v + distances[pair[0]]

    def put(batch, optional, busy):
        missing = [p for p in batch if p not in cache]
        if not missing:
            return set()
        protected = {cache[p] for p in batch if p in cache}
        added = set()
        idx = 0
        while idx < len(missing):
            n = len(missing)-idx
            if free:
                victims = [(None,free.pop()) for _ in range(min(n,len(free)))]
            else:
                stats['scans'] += 1
                stats['optional'] += int(optional)
                # Only the previous forecast can still have unfinished writes.
                # Confirm the optional-admission bound before using a full batch.
                blocked = pins[0] | pins[1] | busy | protected | {cache[p] for p in pending}
                if optional:
                    assert len(cache) - len(blocked) >= 16+n
                by_layer = groups.get
                if early:
                    if flat:
                        spare = [(k,cache[k]) for k in cache if k not in union
                                 and k not in needed and k not in shield and cache[k] not in blocked]
                    else:
                        spare = [(k,cache[k]) for k in cache if k not in by_layer(k[0],())
                                 and k not in needed and k not in shield and cache[k] not in blocked]
                else:
                    eligible = [e for e in cache.items() if e[1] not in blocked]
                    if flat:
                        spare = [e for e in eligible if e[0] not in union
                                 and e[0] not in needed and e[0] not in shield]
                    else:
                        spare = [e for e in eligible if e[0] not in by_layer(e[0][0],())
                                 and e[0] not in needed and e[0] not in shield]
                if not spare:
                    if optional:
                        break
                    stats['fallback'] += 1
                    eligible = [e for e in cache.items() if e[1] not in blocked]
                    spare = [e for e in eligible if e[0] not in needed] or eligible
                assert spare
                victims = nlargest(n,spare,key=score)
            for old,slot in victims:
                if old is not None:
                    del cache[old]
                    outstanding.discard(old)
                k = missing[idx]
                idx += 1
                cache[k] = slot
                if optional:
                    cache.move_to_end(k,last=False)
                    outstanding.add(k)
                protected.add(slot)
                added.add(k)
        stats['read'] += len(added)
        stats['forecast'] += len(added) if optional else 0
        return added

    for step,(layer,now,look) in enumerate(frames):
        if step == 384:
            start = perf_counter_ns()
        epoch = step//48
        if not layer:
            terms.clear()
        key = LAYERS[layer]
        distances = {k:(j-layer)%48 or 48 for j,k in enumerate(LAYERS)}
        pending.difference_update(now)
        stats['pending'] += bool(pending)
        stats['outstanding'] += bool(outstanding)
        if keep:
            seen = history[layer]
            for pair in now:
                seen[pair] = None
                seen.move_to_end(pair)
            while len(seen)>keep:
                seen.popitem(last=False)
            target = {(key,e) for _,e in seen}
            stats['updates'] += 1
            if flat:
                prev = groups.get(key)
                if prev != target:
                    if prev:
                        union.difference_update(prev)
                    union.update(target)
            groups[key] = target
        for p in now:
            rates[p] = (probability(p) * RATE + (1-RATE), epoch)
            terms.pop(p,None)
        needed = set(look) if ahead and hot else set()
        hit = all(p in cache for p in now)
        stats['hits'] += hit
        if not hit:
            put(now,False,set())
        slots = tuple(cache[p] for p in now)
        demanded.append(slots)
        outstanding.difference_update(now)
        if hit:
            for p in now:
                cache.move_to_end(p)
            pins = [pins[1],set(slots)]
        pending = put(look,True,set(slots)) if ahead and look else set()
        if not hit:
            for p in now:
                cache.move_to_end(p)
            pins = [pins[1],set(slots)]
    elapsed = (perf_counter_ns()-start)/1e6
    assert not pending
    if flat:
        assert union == set().union(*groups.values())
    assert len(set(cache.values())) == len(cache)
    return elapsed,(demanded,list(cache.items()),pins,outstanding,stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trace',type=Path,default=TRACE)
    ap.add_argument('--control',type=Path)
    ap.add_argument('--cases',nargs='+')
    ap.add_argument('--slots',type=int,nargs='+',choices=(202,404,1618),default=[202,404,1618])
    ap.add_argument('--top',type=int,nargs='+',choices=(0,8),default=[8,0])
    args = ap.parse_args()
    data = dict(read(args.trace))
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    controls = set()
    for line in (args.control or CONTROL).read_text().splitlines():
        row = json.loads(line)
        _,state = replay(data[row['case']],row['slots'],row['forecast'],0,False)
        s = state[-1]
        expected = (row['scheduled_bytes'],row['with_pending'],row['with_inflight'])
        found = (s['read']*2654208,s['pending'],s['outstanding'])
        assert found == expected, (row,found)
        controls.add((row['case'],row['slots'],row['forecast']))
    assert len(controls)==16
    print(json.dumps(dict(python=platform.python_version(),arch=platform.machine(),
                          trace=SHA,controls=len(controls),order=ORDER,
                          warmup=384,timed=3408)),flush=True)
    # Negative control: once all 384 keys fit, the index still needs updating
    # but there is no replacement walk to accelerate.
    data['repeated'] = data['story'][:48]*79
    for name in args.cases or data.keys():
        for size in args.slots:
            for top in args.top:
                times = [[] for _ in ARMS]
                reference = None
                for order in ORDER:
                    for arm in order:
                        ms,state = replay(data[name],size,top==8,arm)
                        if reference is None:
                            reference = state
                        assert state == reference
                        if name == 'repeated' and top == 0 and size >= 404:
                            assert state[-1]['scans']==0 and state[-1]['read']==384
                        times[arm].append(round(ms,3))
                print(json.dumps(dict(case=name,capacity=size,top=top,arms=ARMS,
                                      ms=times,medians=[median(t) for t in times],
                                      counts=reference[-1])),flush=True)

if __name__ == '__main__':
    main()
