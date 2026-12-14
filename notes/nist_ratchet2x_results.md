# E24 results: RATCHET-2X on NIST UR5

Protocol: `notes/nist_ratchet2x_protocol.md`, committed before the runs. CSVs: `results/csv/E24_nist/`, `results/csv/E24_nist_plain/`.

| monitor | alarms per 1000 windows (5 seeds) | highest score (threshold = 1) |
|---|---|---|
| RATCHET-2X | **0** in every seed | 0.48-0.50 |
| RATCHET-2 | 0 in every seed | 0.48-0.50 |
| earlier: frozen, v1, symmetric, CUSUM, peer versions (E3, E12) | 0 | - |

- **N1 holds** (0 ≤ 10/1000).
- **N2 holds only trivially** (0 ≤ 0): with no alarms at all, the tiers cannot be compared on NIST.

**Reading.** Doubling the columns with the peer contrasts and using joint thresholds adds no false alarms under harmless payload, speed and cold-start changes. The highest score stays at half the threshold. NIST's condition changes are therefore well inside RATCHET-2X's healthy range, so NIST cannot show the two-tier routing. That evidence remains E22.
