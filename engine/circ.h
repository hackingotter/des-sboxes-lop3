/*
 * Copyright (c) 2026 hackingotter
 * SPDX-License-Identifier: MIT
 */

/* LOP3 circuit with 6 inputs (nodes 0..5) and gates 6..n-1 in program order. */
#ifndef CIRC_H
#define CIRC_H
#include <stdio.h>
#include "tt.h"

#define MAXN 128

/* node >= 0: a circuit node; neg: complemented. */
typedef struct { int16_t node; uint8_t neg; } Ref;
#define REF_C0 (-1)
#define REF_C1 (-2)
#define REF_FAIL (-3)
static inline Ref mkref(int node, int neg) { Ref r = { (int16_t)node, (uint8_t)neg }; return r; }
static inline int is_fail(Ref r) { return r.node == REF_FAIL; }
#define FAILREF mkref(REF_FAIL, 0)
#define CONSTREF(v) mkref((v) ? REF_C1 : REF_C0, 0)

typedef struct {
  int prefix_keep; /* roots pinned until all outputs are built */
  int prefix_id; /* bank origin, survives compaction */
  int n;                 /* nodes incl. the 6 inputs */
  uint64_t ver;          /* changes on every mutation (memo key) */
  tt val[MAXN];          /* actual value of each node */
  uint8_t a[MAXN], b[MAXN], c[MAXN], imm[MAXN];
  uint8_t depth[MAXN];
  int16_t out[4];        /* -1 = not built */
} Circ;

void circ_init(Circ *C);
void circ_touch(Circ *C);
int circ_append_raw(Circ *C, int a, int b, int c, uint8_t imm); /* -1 if MAXN */
/* Add LOP3(x, y, z, imm) with polarity/constant folding, structural dedup by
 * value and budget check (C->n < MAXN and gates < max_gates). Returns FAIL on
 * budget or if any operand is FAIL. May return a constant or existing node. */
Ref circ_add(Circ *C, Ref x, Ref y, Ref z, uint8_t imm, int max_gates);
void circ_flip_node(Circ *C, int node);
int circ_set_output(Circ *C, int k, Ref r, tt target, int max_gates);
void circ_compact(Circ *C);
void circ_compact_keep(Circ *C, int prefix);
int circ_live_mark(const Circ *C, uint8_t *live);
int circ_gates(const Circ *C);              /* live gate count */
int circ_eff_ops(const Circ *C, int node, int *ops);
int circ_fusable(const Circ *C, int k);
int circ_fusable_count(const Circ *C);
int circ_depth(const Circ *C);
static inline int circ_ctx(const Circ *C) { return 2 * circ_gates(C) - circ_fusable_count(C); }
uint64_t circ_sig(const Circ *C);
int circ_self_verify(const Circ *C, const tt targets[4]);
void circ_json(const Circ *C, FILE *f);
int circ_load_text(Circ *C, const char *path);  /* 0 ok */

#endif
