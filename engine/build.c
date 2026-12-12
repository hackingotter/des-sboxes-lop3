/*
 * Copyright (c) 2026 hackingotter
 * SPDX-License-Identifier: MIT
 */

#include "build.h"
#include <math.h>

void opt_defaults(Opt *o) {
  o->prefix_bank = NULL; o->prefix_count = 0;
  o->beam = 8; o->R = 4; o->out_branch = 4;
  o->temp = 0.3; o->alpha = 2.0; o->beta = 1.0;
  o->k_sel = 4; o->k_pair = 8; o->gate_depth = 3;
  o->dc = DC_SIMPLIFY; o->unary_all = 0;
  o->two_gate = 1; o->two_gate_max_n = 36;
  o->two_gate_budget = 2000000; o->reach2_budget = 0;
  o->max_gates = 40; o->collect = 4;
  o->lns_from = 2; o->lns_iters = 2000;
  o->sa_t0 = 0.5; o->restart_after = 300; o->slack = 2;
  o->lns_tries = 1; o->rollouts = 0;
}

/* Memo of closure class (0 existing, 1 one gate, 2 neither), keyed by circuit version. */
typedef struct { tt tm, m; uint64_t ver; int code; } Memo;
static Memo memo[4096];

static int close_code(const Circ *C, tt T, tt M) {
  tt tm = T & M;
  uint64_t h = (tm * 0x9E3779B97F4A7C15ULL) ^ (M * 0xC2B2AE3D27D4EB4FULL) ^ (C->ver * 0x165667B19E3779F9ULL);
  Memo *e = &memo[(h >> 52) & 4095];
  if (e->ver == C->ver && e->tm == tm && e->m == M) return e->code;
  int code = !is_fail(find_existing(C, T, M)) ? 0 : find_lut(C, T, M, NULL, 1, DC_ZERO, NULL, NULL) ? 1 : 2;
  e->tm = tm; e->m = M; e->ver = C->ver; e->code = code;
  return code;
}

static int support_vars(tt T, tt M) {
  int s = 0;
  for (int i = 0; i < NIN; i++) {
    int sh = 1 << (5 - i);
    if ((T ^ (T >> sh)) & M & (M >> sh) & ~INPUT[i]) s++;
  }
  return s;
}

static double est_sub(const Ctx *x, const Circ *C, tt T, tt M) {
  int code = close_code(C, T, M);
  if (code < 2) return code;
  int sv = support_vars(T, M) - 3;
  return 2.0 + x->o->alpha * popc(M) / 64.0 + x->o->beta * (sv > 0 ? sv : 0);
}

static int side_const(tt T, tt Ms) {
  if ((T & Ms) == 0) return 0;
  if ((~T & Ms) == 0) return 1;
  return -1;
}

enum { O_SPLIT, O_UNARY };
typedef struct {
  uint8_t type;
  int16_t s, a, b;
  uint8_t kind[4]; /* per (a,b) cell: 0/1 const, 2 = X, 3 = ~X */
  tt X, MX;
  double est;
} Option;
#define MAXOPT 320

static int try_close(Ctx *x, Circ *C, tt T, tt M, Ref *r) {
  *r = find_existing(C, T, M);
  if (!is_fail(*r)) return 1;
  Fit fits[16];
  int want = x->o->collect < 1 ? 1 : x->o->collect > 16 ? 16 : x->o->collect;
  int nf = find_lut(C, T, M, x->rng, want, x->o->dc, fits, NULL);
  if (!nf) return 0;
  const Fit *f = &fits[fit_pick(fits, nf, x->rng)];
  *r = circ_add(C, mkref(f->a, 0), mkref(f->b, 0), mkref(f->c, 0), f->imm, x->o->max_gates);
  return 1;
}

static void add_unary(Ctx *x, const Circ *C, tt T, tt M, int a, int b, Option *opts, int *no) {
  tt on = T & M, off = ~T & M, va = C->val[a], vb = C->val[b];
  tt cell[4];
  int nc[4], nnc = 0;
  uint8_t kind[4];
  for (int q = 0; q < 4; q++) {
    cell[q] = (q & 2 ? va : ~va) & (q & 1 ? vb : ~vb);
    int hon = (on & cell[q]) != 0, hoff = (off & cell[q]) != 0;
    if (hon && hoff) nc[nnc++] = q;
    kind[q] = (uint8_t)hon;
  }
  if (nnc == 0) return;
  tt MX = 0;
  for (int t = 0; t < nnc; t++) MX |= M & cell[nc[t]];
  if (popc(MX) >= popc(M)) return;
  int npol = x->o->unary_all ? 1 << (nnc - 1) : 1;
  for (int pv = 0; pv < npol && *no < MAXOPT; pv++) {
    Option *op = &opts[*no];
    tt X = 0;
    for (int q = 0; q < 4; q++) op->kind[q] = kind[q];
    for (int t = 0; t < nnc; t++) {
      int p = x->o->unary_all ? (t ? (pv >> (t - 1)) & 1 : 0) : (int)(rng_next(x->rng) >> 63);
      op->kind[nc[t]] = (uint8_t)(2 + p);
      X |= (p ? ~T : T) & cell[nc[t]];
    }
    op->type = O_UNARY; op->a = (int16_t)a; op->b = (int16_t)b; op->s = -1;
    op->X = X; op->MX = MX;
    (*no)++;
  }
}

static int softmin_sample(Ctx *x, const Option *opts, int no) {
  double mn = opts[0].est;
  for (int i = 1; i < no; i++) if (opts[i].est < mn) mn = opts[i].est;
  if (x->o->temp <= 0) {
    int pick = -1, ties = 0;
    for (int i = 0; i < no; i++)
      if (opts[i].est <= mn + 1e-9 && rng_below(x->rng, (uint32_t)++ties) == 0) pick = i;
    return pick;
  }
  double w[MAXOPT], tot = 0;
  for (int i = 0; i < no; i++) tot += w[i] = exp(-(opts[i].est - mn) / x->o->temp);
  double u = rng_unit(x->rng) * tot;
  for (int i = 0; i < no; i++) {
    u -= w[i];
    if (u < 0) return i;
  }
  return no - 1;
}

static uint8_t unary_imm(const uint8_t kind[4]) {
  uint8_t imm = 0;
  for (int p = 0; p < 8; p++) {
    int q = ((p >> 2) & 1) << 1 | ((p >> 1) & 1), z = p & 1;
    int bit = kind[q] < 2 ? kind[q] : z ^ (kind[q] - 2);
    imm |= (uint8_t)(bit << p);
  }
  return imm;
}

Ref build(Ctx *x, Circ *C, tt T, tt M, int d, unsigned path) {
  const Opt *o = x->o;
  Ref r;
  if (try_close(x, C, T, M, &r)) return r;
  if (d == 0 && o->two_gate && C->n <= o->two_gate_max_n) {
    Two t;
    if (find_two(C, T, M, x->rng, o->two_gate_budget, o->dc, &t)) {
      Ref l1 = circ_add(C, mkref(t.l1.a, 0), mkref(t.l1.b, 0), mkref(t.l1.c, 0), t.l1.imm, o->max_gates);
      return circ_add(C, mkref(t.u, 0), mkref(t.w, 0), l1, t.imm2, o->max_gates);
    }
  }
  if (C->n >= MAXN - 2 || C->n - NIN >= o->max_gates) return FAILREF; /* early prune only */

  Option opts[MAXOPT];
  int no = 0;
  for (int v = 0; v < NIN; v++) {
    if (path >> v & 1) continue;
    if ((M & INPUT[v]) && (M & ~INPUT[v])) {
      opts[no].type = O_SPLIT; opts[no].s = (int16_t)v; no++;
    }
  }
  if (d < o->gate_depth) {
    int ng = C->n - NIN, idx[MAXN];
    int ks = o->k_sel < ng ? o->k_sel : ng;
    for (int i = 0; i < ng; i++) idx[i] = NIN + i;
    for (int i = 0; i < ks; i++) {
      int j = i + (int)rng_below(x->rng, (uint32_t)(ng - i)), t = idx[i];
      idx[i] = idx[j]; idx[j] = t;
      tt vs = C->val[idx[i]];
      if ((M & vs) && (M & ~vs) && no < MAXOPT) {
        opts[no].type = O_SPLIT; opts[no].s = (int16_t)idx[i]; no++;
      }
    }
    for (int t = 0; t < o->k_pair && no < MAXOPT; t++) {
      int a = (int)rng_below(x->rng, (uint32_t)C->n), b = (int)rng_below(x->rng, (uint32_t)C->n);
      if (a != b) add_unary(x, C, T, M, a, b, opts, &no);
    }
  }
  if (no == 0) return FAILREF;
  for (int i = 0; i < no; i++) {
    Option *op = &opts[i];
    if (op->type == O_SPLIT) {
      tt vs = C->val[op->s], Ml = M & ~vs, Mh = M & vs;
      op->est = 1.0 + (side_const(T, Ml) >= 0 ? 0 : est_sub(x, C, T, Ml)) +
                (side_const(T, Mh) >= 0 ? 0 : est_sub(x, C, T, Mh));
    } else {
      op->est = 1.0 + est_sub(x, C, op->X, op->MX);
    }
  }
  const Option *op = &opts[softmin_sample(x, opts, no)];

  if (op->type == O_UNARY) {
    Option u = *op; /* copy: recursion may not touch opts, but keep it explicit */
    Ref z = build(x, C, u.X, u.MX, d + 1, path);
    if (is_fail(z)) return FAILREF;
    return circ_add(C, mkref(u.a, 0), mkref(u.b, 0), z, unary_imm(u.kind), o->max_gates);
  }
  int s = op->s;
  tt vs = C->val[s], Ml = M & ~vs, Mh = M & vs;
  unsigned np = path | (s < NIN ? 1u << s : 0u);
  int cl = side_const(T, Ml), ch = side_const(T, Mh);
  Ref Lo, Hi;
  if (cl >= 0 && ch >= 0) {
    Lo = CONSTREF(cl); Hi = CONSTREF(ch);
  } else if (cl >= 0) {
    Lo = CONSTREF(cl);
    Hi = build(x, C, T, Mh, d + 1, np);
  } else if (ch >= 0) {
    Hi = CONSTREF(ch);
    Lo = build(x, C, T, Ml, d + 1, np);
  } else {
    int hi_first = (int)(rng_next(x->rng) >> 63);
    Ref first = build(x, C, T, hi_first ? Mh : Ml, d + 1, np);
    if (is_fail(first)) return FAILREF;
    if (try_close(x, C, T, M, &r)) return r; /* re-close with the new gates */
    Ref second = build(x, C, T, hi_first ? Ml : Mh, d + 1, np);
    if (is_fail(second)) return FAILREF;
    Hi = hi_first ? first : second;
    Lo = hi_first ? second : first;
  }
  if (is_fail(Lo) || is_fail(Hi)) return FAILREF;
  return circ_add(C, mkref(s, 0), Hi, Lo, 0xCA, o->max_gates); /* s ? Hi : Lo */
}
