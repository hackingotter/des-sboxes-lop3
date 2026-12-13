# Multi-GPU Hardware Survey (Measured)

Directly measured sustained end-to-end throughput across five GPUs supporting
3-input ternary LUT instructions (`LOP3.LUT` on NVIDIA Turing/Ada/Blackwell;
`V_BITOP3_B32` on AMD CDNA4).

## Measured sustained throughput

All throughput rates below are **directly measured on physical hardware** (full
2⁵⁶ sweep durations in parentheses are computed directly from those measured
sustained rates: `2⁵⁶ / (rate · 86400)`). The `3504` column uses an earlier intermediate S-box set (16 full
rounds, runtime keys, in-register target match, 0 spills). The specialized
`3464` DES1 column (`L24_loop8_2st`, combining Round-1/2 immediate-patching,
2-stage Round-15 warp/wave early-exit with Round 16 verified on CPU, 8× hoisted
loops, and multi-entry cubin/HSACO banking) was measured directly on the
**RTX 2080 Super**, **RTX 4090**, **RTX 5090**, **RTX PRO 6000 Blackwell** and **AMD Instinct MI350X**
(end-to-end rate including module turnover; days = full 2⁵⁶ sweep).

| GPU | Instruction | Measured DES25 (`crypt`) | Measured DES1 (`3504`, 16 full rounds) | Measured DES1 specialized (`3464`, `L24_loop8_2st`) | Regs / occupancy |
| --- | --- | ---: | ---: | ---: | --- |
| **RTX 2080 Super** *(Turing `sm_75`)* | `LOP3.LUT` | **1.99 Gc/s** *(419.1 d, 3464)* | ~51.0 GDES/s *(16.35 d)* | **73.46 GDES/s** *(11.35 d, `b8`)* | 168 regs (`loop8`), 0 spill |
| **RTX 4090** *(Ada `sm_89`)* | `LOP3.LUT` | **6.37 Gc/s** *(130.9 d)* | **158.20 GDES/s** *(5.27 d)* | **252.85 GDES/s** *(3.30 d, `b1`; 2520 MHz, host thermal-limited)* | 242–253 regs (`3504`); 168 regs (`loop8`), 0 spill |
| **RTX 5090** *(Blackwell `sm_120`)* | `LOP3.LUT` | **10.69 Gc/s** *(78.0 d)* | **258.12 GDES/s** *(3.23 d)* | **388.58 GDES/s** *(2.15 d, `b16`)* | 254–255 regs (`3504`); 241 regs (`loop8`), 8 warps/SM, 0 spill |
| **RTX PRO 6000 Blackwell** *(Blackwell `sm_120`, Workstation Edition)* | `LOP3.LUT` | **11.66 Gc/s** *(71.5 d)* | **281.48 GDES/s** *(2.96 d)* | **409.83 GDES/s** *(2.04 d, `b4`)* | 254–255 regs (`3504`); 241 regs (`loop8`), 8 warps/SM, 0 spill |
| **AMD Instinct MI350X** *(CDNA4 `gfx950`)* | `V_BITOP3_B32` | **14.28 Gc/s** *(58.4 d)* | **357.26 GDES/s** *(2.33 d)* | **552.16 GDES/s** *(1.51 d, `b16` pipe; 461.00 GDES/s / 1.81 d rt-only)* | 214 VGPRs (`loop8`), 0 scratch |

## Architecture notes

- **NVIDIA Ada (`sm_89`) & Blackwell (`sm_120`):** share Turing's 64
  LOP3/SM/cycle datapath and calibration workflow, retiring ~62–63
  lane-LOP3/SM/cycle (96–98 % utilization) with 0 spills. The SASS immediate
  patcher ports unchanged: `LOP3.LUT` keeps its 8-bit immediate at **byte 9**
  on both architectures (1195/1195 patch sites matched; 29/29 planted keys
  recovered across `b1`–`b16` with 0 spurious hits on all three cards). Per-bank
  timings (`b1`–`b16`, all within 2.5 %) and clock/power telemetry are in
  [`results/des1_match_multigpu/`](../../results/des1_match_multigpu/).
  *(Note: the RTX 5090 ran cleanly at 2865 MHz median and the RTX PRO 6000
  at 2730 MHz median (600 W limit, no clock-event reasons), while both rented RTX
  4090 nodes hit a host-set SW thermal slowdown at 59–65 °C, capping the
  reported node at 2520 MHz; an unthrottled 4090 will be faster.)*
- **AMD CDNA4 (`gfx950`, MI350X):** `V_BITOP3_B32` uses the exact same 8-bit
  truth-table immediate ordering as `LOP3.LUT`, allowing the same 3464 S-box
  circuits to run natively with 0 scratch/spill. Unlike Turing's single
  contiguous byte 9, CDNA4 splits `V_BITOP3_B32`'s 8-bit immediate across fixed
  bitfields in the 64-bit instruction word; the HSACO patcher masks/inserts
  those fields across 16-entry banks (`L24_loop8_2st_b16`, 16/16 planted keys
  verified, **552.16 GDES/s** pipelined E2E, or **461.00 GDES/s** with a single
  unpatched runtime-offset HSACO using Round-15 early-exit).
