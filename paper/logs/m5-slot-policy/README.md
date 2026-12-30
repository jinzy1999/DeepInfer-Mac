# When does a shared hot-key index pay for its updates?

The payoff depends on how often a miss reaches replacement. In this independent CPU model the shared index saves 6.1–8.5% of replay time across the six settings below, compared with a per-layer check on the same eligible list. When a repeated working set fits, the replacement walks disappear and so does the advantage.

The comparison uses the public [routing trace](../dec18-ssd-decode/routing-traces.jsonl) and the [victims-1228 replay design](../victims-1228/README.md). It models policy choices on one slab. It does not import ExpertStore or time the application.

## Results on a base M5 with 24 GB, CPython 3.14.6

Milliseconds, smaller is better. Each cell sums four medians, one each for story, explain, code and zh. Each median uses four timings with the implementation order rotated. The final two columns check whether an index also helps when filtering keys before fetching slot numbers, as suggested in [the earlier M5 experiment](https://github.com/haoruilee/DeepInfer-Mac/issues/12#issuecomment-8199322130). These are independent implementations of the ideas.

| Slots | Lookahead | Per layer | Flat | Saved | Early per layer | Early flat | Saved early |
|---:|---:|---:|---:|---:|---:|---:|---:|
|202|8|676.86|630.42|6.86%|626.22|579.31|7.49%|
|202|0|470.31|441.57|6.11%|437.54|406.61|7.07%|
|404|8|991.87|907.92|8.46%|792.48|713.51|9.97%|
|404|0|695.69|639.97|8.01%|565.14|510.69|9.63%|
|1618|8|1663.12|1524.81|8.32%|995.10|870.85|12.49%|
|1618|0|1194.50|1096.62|8.19%|724.59|641.79|11.43%|

In 95 of 96 paired trials on the four traces, flat took less time than per layer. The early pair favored flat in 96 of 96. On story with 404 slots and eight guesses, the four medians were 234.10, 214.88, 187.42 and 169.32 ms. The early arms change how candidates are built. Only the first pair isolates the change proposed in [PR 85](https://github.com/haoruilee/DeepInfer-Mac/pull/85).

**Adverse control.** Repeat the first 48 layers of story 79 times. With lookahead off, all 384 keys fit in 404 or 1618 slots. Both configurations report zero replacement walks. At 1618 slots the first pair took 16.63 and 16.76 ms. At 404 slots it took 17.12 and 17.02 ms. These small differences have opposite signs. Do not extrapolate the savings to all-hit workloads.

## Checks and limits

1. With hot keys and forecast reservations disabled, the model reproduces three counts from all 16 [published control rows](../victims-1228/m4.jsonl). These are scheduled logical bytes, calls with unfinished forecasts after overlap, and calls with outstanding records. No latency comparison is made across chips.
2. With protection enabled, all four arms agree on each demand's ordered slots, final LRU, two pin windows, outstanding keys and counters within each configuration. The four traces account for 91,008 demand calls and 95,520 replacement walks per arm per pass. Demand and optional lookahead can each trigger a walk. Counts include the 384 warmup calls per trace. Timing covers only the next 3,408 calls.
3. Hot keys use recent distinct experts at the layer cap. This approximates ranking. The model uses the cycle distance and decayed frequency rule, a stable top-k selection, and explicit pending sets in place of future objects. It includes recency updates, foreground and optional fills, pins, victim scoring and bookkeeping. It omits locks, physical reads, neural computation and real scheduling. These traces never needed to relax hot-key protection. They leave shield handling, dense writer queues and fallback behavior untested.

## Reproduce

Run from the repository root with the standard library. The script checks the trace SHA-256 and all control rows before starting the timed comparisons.

```sh
PYTHONHASHSEED=0 python3 -S -B paper/logs/m5-slot-policy/slot_model.py --cases story explain code zh repeated
```

[Raw measurements](results.jsonl) · [Policy model](slot_model.py)
