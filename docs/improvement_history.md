# Where the improvements came from (3856 → 3464)

Built from search history. Δ is in whole-iteration LOP3.

The baseline and DLJD seeds come from John the Ripper's `src/sboxes-t.c` (see [README.md#references](../README.md#references)).
Method details are in the [SAT window resynthesis implementation](../desboxes/resynth.py)
and the notes on [CGP](cgp.md#design) and [BSL64 seeding](bsl64_pilot.md).

```mermaid
xychart-beta
    title "Best whole-iteration DES LOP3 vs. cumulative search CPU-hours (3856 → 3464)"
    x-axis "Cumulative search CPU-hours (500 h intervals)" ["0", "500", "1000", "1500", "2000", "2500", "3000", "3500", "4000", "4500", "5000", "5500", "6000", "6500"]
    y-axis "Whole-iteration LOP3" 3400 --> 3900
    line [3856, 3672, 3656, 3632, 3552, 3520, 3512, 3504, 3504, 3496, 3496, 3496, 3472, 3464]
```

*(X-axis is sampled at uniform 500 CPU-hour intervals across ~6,370 cumulative search CPU-hours—covering SAT resynthesis, BSL64 seeding, and CGP campaigns as listed in the ledger below—so the slope reflects true diminishing returns: nearly half of the total −392 LOP3 reduction came in the first ~500 CPU-hours, followed by a second drop around 1,500–2,200 CPU-hours when new seed families were introduced, and long flat plateaus thereafter.)*

| Stage | Cum. CPU-h | Score | Δ | Method |
|---|---:|---:|---:|---|
| 0 | 0 | 3856 | | JtR baseline (177 LUTs) |
| 1 | ~2 | 3832 | −24 | SAT/exact window resynthesis of the JtR circuits (`results/sat_baseline/`) |
| 2 | — | 3832 | 0 | Topology, dictionary, XOR3 and from-scratch searches all failed |
| 3 | 16 | 3800 | −32 | First CGP run (15.5 CPU-h) |
| 4 | 236 | 3752 | −48 | CGP from 3800 (220 CPU-h) |
| 5 | 456 | 3672 | −80 | CGP round 3 from 3752 (220 CPU-h) |
| 6 | 676 | 3656 | −16 | CGP round 4 (220 CPU-h) |
| 7 | 876 | 3656 | 0 | Round 5 (200 CPU-h across 40 jobs from records): nothing |
| 8 | 1,164 | 3632 | −24 | New seeds: DLJD, long CGP (S1, S6; 288 CPU-h) |
| 9 | 1,548 | 3584 | −48 | New seeds: DLJD, long CGP (S4 32→28, S7 44→42; +384 CPU-h) |
| 10 | 1,636 | 3576 | −8 | Gate cap 30 on the S7 record (88 CPU-h) |
| 11 | 1,978 | 3552 | −24 | From-scratch "terminal" seed for S3, plus cap 30 on S5 |
| 12 | 2,190 | 3520 | −32 | Cap 30 on S3, plus BSL64 seed for S8 |
| 13 | 2,550 | 3512 | −8 | Restarts from the brand-new S3 record (120 CPU-h + 240 CPU-h concurrent runs) |
| 14 | 3,354 | 3512 | 0 | Record restarts, extended BSL64 runs, fusion SAT, P12 ODC (+804 CPU-h): nothing |
| 15 | 3,498 | 3504 | −8 | Long CGP on fresh BSL64 seed: S2 39/20 → 38/20 (144 CPU-h) |
| 16 | 4,102 | 3496 | −8 | Long CGP on fresh BSL64 seed: S5 43/22 → 42/22 (+604 CPU-h) |
| 17 | 5,793 | 3472 | −24 | Long CGP on fresh BSL64 seed (round w): S2 38/20 → 35/18 (+1,691 CPU-h incl. composed-seed campaigns) |
| 18 | 6,369 | 3464 | −8 | Long CGP on fresh unswept BSL64 seed (S5/S3 push): S5 42/22 → 41/21 (**158 LUTs**, +576 CPU-h) |

## Gain by method (392 LOP3 total)

```mermaid
xychart-beta
    title "LOP3 saved by method (392 total)"
    x-axis ["Early CGP", "New seeds + CGP", "Cap-30 relax", "SAT resynth", "Record restarts"]
    y-axis "LOP3 saved" 0 --> 200
    bar [176, 144, 40, 24, 8]
```

| Method | LOP3 saved |
|---|---:|
| CGP from records, early rounds (exhausted at 3656) | 176 |
| New seed family plus long CGP (DLJD 72, BSL64 64, terminal 8) | 144 |
| Gate-cap relaxation (cap 30) on records | 40 |
| SAT window resynthesis (initial pass only) | 24 |
| Restarts on a brand-new record | 8 |

## Decision

SAT window work was dropped after Stage 14 (shrink, ODC, and fusion windows
produced nothing after the initial pass, across four campaigns). All remaining
gains down to 3464 came from CGP throughput and fresh BSL64 starting points.
