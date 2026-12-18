# E21 results: RATCHET-2X span sensitivity

Protocol: `notes/spans_protocol.md` (9ed896b), fixed before the runs. Evaluation: `scripts/e21_eval.py`. No tracebacks.

| spans | ramps det / median | local det / median | excursion det / median | slope-0 alarms | ME-AD f1 det / delay / FA | ME-AD f2 det / delay / FA |
|---|---|---|---|---|---|---|
| A: 3, 15, 60 | 80/80 / 193.5 | 60/60 / 168 | 40/40 / 177.5 | 1/20 | 5 / 41 / 17.0 | 5 / 170 / 6.04 |
| **default: 5, 25, 100** | 80/80 / 190 | 60/60 / 149.5 | 40/40 / 173.5 | 2/20 | 5 / 18 / 31.4 | 5 / 70 / 5.99 |
| C: 10, 50, 200 | 80/80 / 207.5 | 60/60 / 143 | 40/40 / 190 | 2/20 | 5 / 2 / 49.2 | 5 / 154 / 4.32 |

**T1-T4 hold for both A and C.** There is no masking anywhere, at most 2/20 slope-0 alarms, and every ME-AD stream is detected. On the replicated benchmarks, the median delays stay within 0.96-1.12x of the default (T3).

## Reading

- **The guarantees do not depend on the spans** over a 3.3x range of the slow span (60-200). Neither do the replicated-benchmark delays (≤ 12% change).
- **On real ME-AD the operating point does move with the spans.** On f1, the delay goes 41 → 18 → 2 cycles while false alarms go 17 → 31 → 49 per 1000, the same speed-versus-false-alarm trade-off seen in E17. The paper should present the spans as an operating choice whose safety properties are fixed and whose false-alarm/delay balance is set by the user. It should compare monitors at matched false alarms (E17) rather than at one span choice.
