/*
 * Copyright (c) 2026 hackingotter
 * SPDX-License-Identifier: MIT
 */

/* Joint output beam, LNS (ruin and recreate), main loop and JSONL emit. */
#ifndef SEARCH_H
#define SEARCH_H
#include "build.h"

typedef struct {
  FILE *f;
  int box;
  uint64_t seed;
  long iter;
  double t0;
  int stats_time;
  const tt *targets;
  int slack;
  int best_ctx;       /* best over all phases */
  int best_build;     /* best builder-only result (emit filter for phase build) */
  uint64_t *sigs;
  size_t nsig, cap;
  long emitted;
} Emit;

double now_s(void);
void emit_init(Emit *E, FILE *f, int box, uint64_t seed, const tt *targets, int slack, int stats_time);
int emit_circ(Emit *E, const Circ *C, const char *phase);

/* One synthesis pass; returns number of finals (complete circuits) written to finals[]. */
int synth_once(Ctx *x, const tt T[4], Circ *finals, int maxf, double deadline);
/* LNS from start; returns best circuit in *best. */
void lns(Ctx *x, const tt T[4], const Circ *start, int iters, Emit *E, double deadline, Circ *best);
int run_synth(const Opt *o, const tt T[4], uint64_t seed, Emit *E, long iters, double seconds, const Circ *init);

int probe_drop(const Opt *o, const tt T[4], const Circ *start, int mask, long n, uint64_t seed, int *hist, Circ *best);
#endif
