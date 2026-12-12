/*
 * Copyright (c) 2026 hackingotter
 * SPDX-License-Identifier: MIT
 */

/* Kwan-style recursive builder with care masks, generalised to LOP3. */
#ifndef BUILD_H
#define BUILD_H
#include "closure.h"

typedef struct {
  int beam, R, out_branch;
  double temp, alpha, beta;
  int k_sel, k_pair, gate_depth;
  int dc, unary_all;
  int two_gate, two_gate_max_n;
  int64_t two_gate_budget, reach2_budget;
  int max_gates, collect;
  int lns_from, lns_iters;
  double sa_t0;
  int restart_after, slack;
  int lns_tries;      /* rebuild attempts per LNS move, best kept (1 = plan) */
  const Circ *prefix_bank;
  int prefix_count;
  int rollouts;       /* >0: rank partial circuits by best of N greedy completions */
} Opt;

void opt_defaults(Opt *o);

typedef struct {
  const Opt *o;
  Rng *rng;
  uint64_t builds;   /* top-level build() calls */
} Ctx;

/* Returns a ref equal to T on M, or FAIL. Gates are appended to C. */
Ref build(Ctx *x, Circ *C, tt T, tt M, int d, unsigned path);

#endif
