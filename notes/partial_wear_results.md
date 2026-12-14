# E20 results: wear on 2 or 3 joints

Protocol: `notes/partial_wear_protocol.md`, committed before the runs. Evaluation: `scripts/e20_eval.py` → `results/metrics/E20_*.csv`. No tracebacks.

Voraus replicated, 10 streams per worn set, no-task, slope 0.0005. Median delay in stream cycles; every monitor detected 10/10 in every set.

| worn joints | frozen | RATCHET-2 | **RATCHET-2X** | first alarm names a worn joint | via a peer column |
|---|---|---|---|---|---|
| 1, 2 | 125 | 122 | **113** | 10/10 | 8/10 |
| 3, 4 | 217.5 | 157.5 | **138** | 10/10 | 10/10 |
| 5, 6 | 254 | 226.5 | **179.5** | 10/10 | 10/10 |
| 1, 2, 3 | 125 | 122 | 123.5 | 10/10 | 4/10 |
| 4, 5, 6 | 213 | 166 | **156** | 10/10 | 7/10 |

- **W1 holds:** 50/50 detected.
- **W2 holds:** a worn joint is named in **50/50** runs, against about 20/50 by chance.
- **W3 holds:** median 138 against RATCHET-2's 152, and RATCHET-2X is faster or equal (within 1.5 cycles) in every set.

## Reading

- **Theory confirmed.** The peer columns keep working with 2 or 3 worn joints, as Proposition 6(iii) predicts (at most 2 worn peers out of 5). The gain over RATCHET-2 is largest for pairs (up to 47 cycles on joints 5-6) and smaller for triples, where half the robot wears and the raw columns carry more of the signal. With 3 worn joints, the peer share of first alarms falls to 4/10 and 7/10. The local/global label is therefore graded, which is what one expects as wear spreads.
- **Localisation is exact at every extent tested.** Together with E19, the first alarm named a worn joint in 110/110 runs across 1, 2, 3 and 6 worn joints. It also named the right joint in 10/10 real gearbox-fault seeds.
