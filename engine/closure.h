/*
 * Copyright (c) 2026 hackingotter
 * SPDX-License-Identifier: MIT
 */

/* Closure primitives: close a target T under care mask M with 0, 1 or 2 gates. */
#ifndef CLOSURE_H
#define CLOSURE_H
#include "circ.h"
#include "rng.h"

enum { DC_SIMPLIFY = 0, DC_RANDOM = 1, DC_ZERO = 2 };

typedef struct {
  int16_t a, b, c;
  uint8_t imm;   /* after don't-care fill */
  uint8_t nops;  /* distinct effective operands */
  uint8_t depth; /* 1 + max depth of effective operands */
} Fit;

typedef struct {
  Fit l1;              /* X = L1(x, y, z) */
  int16_t u, w;
  uint8_t imm2;        /* T = L2(u, w, X) */
} Two;

extern uint64_t g_checks; /* triple/pair consistency checks performed */

int lut3_fit(tt T, tt M, tt x, tt y, tt z, uint8_t *imm, uint8_t *care);
uint8_t dc_fill(uint8_t v, uint8_t care, int policy, Rng *rng);
Ref find_existing(const Circ *C, tt T, tt M);
/* Collect up to `want` fits (pairs first; triples only if no pair fits).
 * rng may be NULL (fixed scan order, zero fill). budget (checks) may be NULL. */
int find_lut(const Circ *C, tt T, tt M, Rng *rng, int want, int dc, Fit *fits, int64_t *budget);
/* Pick one fit: fewer operands, then lower depth, then random. */
int fit_pick(const Fit *fits, int nf, Rng *rng);
int find_two(const Circ *C, tt T, tt M, Rng *rng, int64_t budget, int dc, Two *out);
/* Collect up to want witnesses, with a shared check budget across all fits. */
int find_twos(const Circ *C, tt T, tt M, Rng *rng, int64_t budget, int dc, Two *out, int want);

#endif
