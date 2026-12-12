/*
 * Copyright (c) 2026 hackingotter
 * SPDX-License-Identifier: MIT
 */

#include "closure.h"

uint64_t g_checks = 0;

int lut3_fit(tt T, tt M, tt x, tt y, tt z, uint8_t *imm, uint8_t *care) {
  tt on = T & M, off = ~T & M;
  uint8_t v = 0, c = 0;
  for (int p = 0; p < 8; p++) {
    tt cell = (p & 4 ? x : ~x) & (p & 2 ? y : ~y) & (p & 1 ? z : ~z);
    if (on & cell) {
      if (off & cell) return 0;
      v |= (uint8_t)(1 << p); c |= (uint8_t)(1 << p);
    } else if (off & cell) {
      c |= (uint8_t)(1 << p);
    }
  }
  *imm = v; *care = c;
  return 1;
}

/* Try to make the function constant across orbits of the operand-bit set S. */
static int fill_with(uint8_t v, uint8_t care, int S, Rng *rng, int policy, uint8_t *res) {
  int ov[8];
  for (int p = 0; p < 8; p++) ov[p] = -1;
  for (int p = 0; p < 8; p++) {
    if (!(care >> p & 1)) continue;
    int r = p & ~S, b = v >> p & 1;
    if (ov[r] < 0) ov[r] = b;
    else if (ov[r] != b) return 0;
  }
  uint8_t out = 0;
  for (int p = 0; p < 8; p++) {
    int r = p & ~S;
    if (ov[r] < 0) ov[r] = (policy != DC_ZERO && rng) ? (int)(rng_next(rng) >> 63) : 0;
    out |= (uint8_t)(ov[r] << p);
  }
  *res = out;
  return 1;
}

uint8_t dc_fill(uint8_t v, uint8_t care, int policy, Rng *rng) {
  uint8_t res = v & care;
  if (policy != DC_SIMPLIFY) {
    fill_with(v, care, 0, rng, policy, &res);
    return res;
  }
  /* Subsets of operand bits {4,2,1} by size descending; random order within a size. */
  static const int by_size[4][3] = { { 0, 0, 0 }, { 4, 2, 1 }, { 6, 5, 3 }, { 7, 0, 0 } };
  static const int cnt[4] = { 1, 3, 3, 1 };
  for (int sz = 3; sz >= 1; sz--) {
    int order[3] = { by_size[sz][0], by_size[sz][1], by_size[sz][2] };
    if (rng && cnt[sz] == 3)
      for (int i = 2; i > 0; i--) {
        int j = (int)rng_below(rng, (uint32_t)(i + 1)), t = order[i];
        order[i] = order[j]; order[j] = t;
      }
    for (int i = 0; i < cnt[sz]; i++)
      if (fill_with(v, care, order[i], rng, policy, &res)) return res;
  }
  fill_with(v, care, 0, rng, DC_RANDOM, &res);
  return res;
}

Ref find_existing(const Circ *C, tt T, tt M) {
  if ((T & M) == 0) return CONSTREF(0);
  if ((~T & M) == 0) return CONSTREF(1);
  for (int i = 0; i < C->n; i++) {
    if (((C->val[i] ^ T) & M) == 0) return mkref(i, 0);
    if (((~C->val[i] ^ T) & M) == 0) return mkref(i, 1);
  }
  return FAILREF;
}

static void make_fit(const Circ *C, tt T, tt M, int i, int j, int k, int dc, Rng *rng, Fit *f) {
  uint8_t v = 0, care = 0;
  lut3_fit(T, M, C->val[i], C->val[j], C->val[k], &v, &care);
  uint8_t imm = dc_fill(v, care, dc, rng);
  int sup = lop3_support(imm), r[3] = { i, j, k }, ops[3], no = 0, d = 0;
  for (int s = 0; s < 3; s++) {
    if (!(sup >> s & 1)) continue;
    int dup = 0;
    for (int q = 0; q < no; q++) dup |= ops[q] == r[s];
    if (!dup) ops[no++] = r[s];
    if (C->depth[r[s]] > d) d = C->depth[r[s]];
  }
  f->a = (int16_t)i; f->b = (int16_t)j; f->c = (int16_t)k;
  f->imm = imm; f->nops = (uint8_t)no; f->depth = (uint8_t)(d + 1);
}

int find_lut(const Circ *C, tt T, tt M, Rng *rng, int want, int dc, Fit *fits, int64_t *budget) {
  tt on = T & M, off = ~T & M;
  int n = C->n, found = 0;
  int r0 = rng ? (int)rng_below(rng, (uint32_t)n) : 0;
  const tt *V = C->val;
  /* pairs (2-operand gates) */
  for (int ii = 0; ii < n; ii++) {
    int i = (r0 + ii) % n;
    tt vi = V[i];
    for (int j = i + 1; j < n; j++) {
      tt vj = V[j];
      tt c0 = ~vi & ~vj, c1 = ~vi & vj, c2 = vi & ~vj, c3 = vi & vj;
      g_checks++;
      if (((on & c0) && (off & c0)) || ((on & c1) && (off & c1)) ||
          ((on & c2) && (off & c2)) || ((on & c3) && (off & c3)))
        continue;
      if (fits) make_fit(C, T, M, i, j, j, dc, rng, &fits[found]);
      if (++found >= want) return found;
    }
    if (budget && (*budget -= (n - i - 1 > 0 ? n - i - 1 : 1)) <= 0) return found;
  }
  if (found) return found;
  /* triples */
  for (int ii = 0; ii < n; ii++) {
    int i = (r0 + ii) % n;
    tt vi = V[i];
    for (int j = i + 1; j < n; j++) {
      tt vj = V[j];
      tt cl[4] = { ~vi & ~vj, ~vi & vj, vi & ~vj, vi & vj };
      tt on0 = on & cl[0], on1 = on & cl[1], on2 = on & cl[2], on3 = on & cl[3];
      tt of0 = off & cl[0], of1 = off & cl[1], of2 = off & cl[2], of3 = off & cl[3];
      int span = n - j - 1;
      g_checks += (uint64_t)(span > 0 ? span : 0);
      for (int k = j + 1; k < n; k++) {
        tt vk = V[k], nk = ~vk;
        if (((on0 & vk) && (of0 & vk)) || ((on0 & nk) && (of0 & nk)) ||
            ((on1 & vk) && (of1 & vk)) || ((on1 & nk) && (of1 & nk)) ||
            ((on2 & vk) && (of2 & vk)) || ((on2 & nk) && (of2 & nk)) ||
            ((on3 & vk) && (of3 & vk)) || ((on3 & nk) && (of3 & nk)))
          continue;
        if (fits) make_fit(C, T, M, i, j, k, dc, rng, &fits[found]);
        if (++found >= want) return found;
      }
      if (budget && (*budget -= (span > 0 ? span : 1)) <= 0) return found;
    }
  }
  return found;
}

int fit_pick(const Fit *fits, int nf, Rng *rng) {
  int best = 0, ties = 1;
  for (int i = 1; i < nf; i++) {
    int c = (fits[i].nops > fits[best].nops) - (fits[i].nops < fits[best].nops);
    if (!c) c = (fits[i].depth > fits[best].depth) - (fits[i].depth < fits[best].depth);
    if (c < 0) { best = i; ties = 1; }
    else if (c == 0 && rng && rng_below(rng, (uint32_t)++ties) == 0) best = i;
  }
  return best;
}

/* T = L2(u, w, X) with X = L1(x, y, z). One X over the union of the
 * non-constant uw-cells (per-cell checks alone are not sufficient). */
int find_twos(const Circ *C, tt T, tt M, Rng *rng, int64_t budget, int dc, Two *out, int want) {
  tt on = T & M, off = ~T & M;
  int n = C->n, count = 0;
  int r0 = rng ? (int)rng_below(rng, (uint32_t)n) : 0;
  for (int uu = 0; uu < n; uu++) {
    int u = (r0 + uu) % n;
    tt vu = C->val[u];
    for (int w = u; w < n; w++) {
      tt vw = C->val[w];
      tt cell[4];
      int nc[4], nnc = 0, kconst[4];
      for (int q = 0; q < 4; q++) {
        cell[q] = (q & 2 ? vu : ~vu) & (q & 1 ? vw : ~vw);
        int hon = (on & cell[q]) != 0, hoff = (off & cell[q]) != 0;
        if (hon && hoff) nc[nnc++] = q;
        kconst[q] = hon;
      }
      if (nnc == 0) continue; /* T is a function of (u, w): a 1-gate fit */
      for (int pol = 0; pol < (1 << (nnc - 1)); pol++) {
        tt X = 0, Mnc = 0;
        int pc[4] = { 0, 0, 0, 0 };
        for (int t = 0; t < nnc; t++) {
          int q = nc[t], p = t ? (pol >> (t - 1)) & 1 : 0;
          pc[q] = p;
          X |= (p ? ~T : T) & cell[q];
          Mnc |= M & cell[q];
        }
        Fit fits[8];
        int limit = want - count < 8 ? want - count : 8;
        int got = find_lut(C, X, Mnc, rng, limit, dc, fits, &budget);
        if (got) {
          uint8_t imm2 = 0;
          for (int p = 0; p < 8; p++) {
            int q = ((p >> 2) & 1) << 1 | ((p >> 1) & 1), x = p & 1, bit;
            int isnc = 0;
            for (int t = 0; t < nnc; t++) isnc |= nc[t] == q;
            bit = isnc ? x ^ pc[q] : kconst[q];
            imm2 |= (uint8_t)(bit << p);
          }
          for (int k = 0; k < got; k++)
            out[count++] = (Two){fits[k], (int16_t)u, (int16_t)w, imm2};
          if (count == want) return count;
        }
        if (budget <= 0) return count;
      }
    }
  }
  return count;
}

int find_two(const Circ *C, tt T, tt M, Rng *rng, int64_t budget, int dc, Two *out) {
  return find_twos(C, T, M, rng, budget, dc, out, 1);
}
