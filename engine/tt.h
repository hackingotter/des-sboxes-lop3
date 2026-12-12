/*
 * Copyright (c) 2026 hackingotter
 * SPDX-License-Identifier: MIT
 */

/* Truth-table helpers. Conventions match desboxes/circuit.py and sboxes.py:
 * row x = b1<<5 | ... | b6; input i (0..5) is b_{i+1};
 * LOP3 imm bit p is f(a = p&4, b = p&2, c = p&1). */
#ifndef TT_H
#define TT_H
#include <stdint.h>

typedef uint64_t tt;
#define FULLTT (~(tt)0)
#define NIN 6

extern tt INPUT[NIN];
void tt_init(void);

static inline int popc(tt x) { return __builtin_popcountll(x); }
static inline tt canon(tt t) { return t < ~t ? t : ~t; }

static inline tt lop3_eval(tt a, tt b, tt c, uint8_t imm) {
  tt r = 0;
  for (int p = 0; p < 8; p++)
    if (imm >> p & 1) r |= (p & 4 ? a : ~a) & (p & 2 ? b : ~b) & (p & 1 ? c : ~c);
  return r;
}

/* imm computing f with operand pos (0=a, 1=b, 2=c) complemented. */
static inline uint8_t flip_operand(uint8_t imm, int pos) {
  int m = 4 >> pos;
  uint8_t r = 0;
  for (int i = 0; i < 8; i++) r |= (uint8_t)(((imm >> (i ^ m)) & 1) << i);
  return r;
}

/* imm computing f with operand pos fixed to constant v (result independent of pos). */
static inline uint8_t fix_operand(uint8_t imm, int pos, int v) {
  int m = 4 >> pos;
  uint8_t r = 0;
  for (int i = 0; i < 8; i++) r |= (uint8_t)(((imm >> ((i & ~m) | (v ? m : 0))) & 1) << i);
  return r;
}

/* Bit s (0=a,1=b,2=c) set if f depends on that operand; same as lop3_support. */
static inline int lop3_support(uint8_t imm) {
  int da = ((imm >> 4) & 0x0F) != (imm & 0x0F);
  int db = ((imm >> 2) & 0x33) != (imm & 0x33);
  int dc = ((imm >> 1) & 0x55) != (imm & 0x55);
  return da | db << 1 | dc << 2;
}

#endif
