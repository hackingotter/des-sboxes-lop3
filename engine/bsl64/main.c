/*
 * Copyright (c) 2026 hackingotter
 * SPDX-License-Identifier: MIT
 */

/* A bounded CPU implementation of the DES BSL64 selector split.
 * circ/closure are shared with lop3synth. No published circuit enters the pool. */
#include "build.h"
#include <errno.h>
#include <inttypes.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOUSER
#include <windows.h>
#endif

enum { SPLITS = 6, TWO_CHECKS = 24000, MAX_GATES = 40 };
enum { DIRECT, SELECTOR, SHANNON };

typedef struct { int a, b, flip_a, flip_b; } Split;

static tt ref_value(const Circ *c, Ref ref) {
  if (ref.node < 0) return (ref.node == REF_C1) ^ ref.neg ? FULLTT : 0;
  return ref.neg ? ~c->val[ref.node] : c->val[ref.node];
}

static Ref add_fit(Circ *c, const Fit *fit) {
  return circ_add(c, mkref(fit->a, 0), mkref(fit->b, 0), mkref(fit->c, 0), fit->imm, MAX_GATES);
}

/* A closure proof can assign arbitrary constants to unobserved LUT cells.
 * Refit the join to avoid importing those artificial dependencies into
 * the full truth table, particularly a primary selector fixed on this half. */
static Ref add_masked_join(Circ *c, int u, int w, Ref x, tt target, tt mask, Rng *rng) {
  uint8_t imm, care;
  if (is_fail(x) ||
      !lut3_fit(target, mask, c->val[u], c->val[w], ref_value(c, x), &imm, &care))
    return FAILREF;
  return circ_add(c, mkref(u, 0), mkref(w, 0), x, dc_fill(imm, care, DC_SIMPLIFY, rng),
                  MAX_GATES);
}

static Ref add_two(Circ *c, const Two *pair, tt target, tt mask, Rng *rng) {
  Ref inner = add_fit(c, &pair->l1);
  return add_masked_join(c, pair->u, pair->w, inner, target, mask, rng);
}

typedef struct { Circ circuit; Ref root; uint64_t signature; } Closure;

/* A three-gate chain ends in LOP3(u,w,X), with X made by two gates.
 * Each mixed (u,w) cell constrains X to the target or its complement.
 * This searches whole masked functions, including overlapping rows. */
static int close_three(const Circ *c, tt target, tt care, Rng *rng, Closure *matches, int limit) {
  uint64_t start = g_checks;
  int n = c->n, offset = (int)rng_below(rng, (uint32_t)n), found = 0;
  /* Early, small pools are where the extra depth is essential. Later
   * pools offer far more shallow matches and cost much more to scan. */
  uint64_t budget = n <= NIN + 3 ? 10000000 : 550000;
  int64_t inner_budget = n <= NIN + 3 ? 200000 : TWO_CHECKS;
  for (int i = 0; i < n; i++) {
    int u = (offset + i) % n;
    for (int w = u; w < n; w++) {
      tt vu = c->val[u], vw = c->val[w];
      tt cells[4] = {care & ~vu & ~vw, care & ~vu & vw, care & vu & ~vw, care & vu & vw};
      int mixed[4], count = 0;
      tt need = 0;
      for (int q = 0; q < 4; q++) {
        tt ones = target & cells[q];
        if (ones && ones != cells[q]) {
          mixed[count++] = q;
          need |= cells[q];
        }
      }
      if (!count) continue;
      for (int pol = 0; pol < 1 << (count - 1); pol++) {
        tt want = target & need;
        for (int k = 1; k < count; k++) {
          if (!(pol & (1 << (k - 1)))) continue;
          want ^= cells[mixed[k]];
        }
        uint64_t spent = g_checks - start;
        if (spent >= budget) return found;
        int64_t left = (int64_t)(budget - spent);
        if (left > inner_budget) left = inner_budget;
        Two pairs[8];
        int count_pairs = find_twos(c, want, need, rng, left, DC_SIMPLIFY, pairs,
                                   limit > 1 ? 8 : 1);
        for (int k = 0; k < count_pairs; k++) {
          Closure branch = {.circuit = *c};
          Ref x = add_two(&branch.circuit, &pairs[k], want, need, rng);
          branch.root = add_masked_join(&branch.circuit, u, w, x, target, care, rng);
          if (is_fail(branch.root)) continue;
          if (limit > 1) {
            /* Use an otherwise unused output as a temporary root for the
             * newly synthesized function and its actual dependencies. */
            int output = 0;
            while (output < 4 && branch.circuit.out[output] >= 0) output++;
            if (output == 4) return found;
            branch.circuit.out[output] = branch.root.node;
            branch.signature = circ_sig(&branch.circuit);
            branch.circuit.out[output] = -1;
            int duplicate = 0;
            for (int m = 0; m < found; m++) duplicate |= matches[m].signature == branch.signature;
            if (duplicate) continue;
          }
          matches[found++] = branch;
          if (found == limit) return found;
        }
      }
    }
  }
  return found;
}

static Ref close_mask(Circ *c, tt target, tt care, Rng *rng, int gates) {
  Ref ref = find_existing(c, target, care);
  if (!is_fail(ref) || gates == 0) return ref;
  Fit fits[3];
  int count = find_lut(c, target, care, rng, 3, DC_SIMPLIFY, fits, NULL);
  if (count) return add_fit(c, &fits[rng_below(rng, (uint32_t)count)]);
  Two pair;
  if (gates >= 2 && find_two(c, target, care, rng, TWO_CHECKS, DC_SIMPLIFY, &pair))
    return add_two(c, &pair, target, care, rng);
  Closure match;
  if (gates >= 3 && close_three(c, target, care, rng, &match, 1)) {
    *c = match.circuit;
    return match.root;
  }
  return FAILREF;
}

/* Last resort. Each split fixes a primary input, so depth is at most six.
 * The one-gate closure handles all branches with three free primary inputs. */
static Ref shannon(Circ *c, tt target, tt care, Rng *rng, int gates) {
  Ref ref = close_mask(c, target, care, rng, gates);
  if (!is_fail(ref)) return ref;
  int offset = (int)rng_below(rng, NIN);
  for (int i = 0; i < NIN; i++) {
    int a = (offset + i) % NIN;
    tt low = care & ~INPUT[a], high = care & INPUT[a];
    if (!low || !high) continue;
    Ref b = shannon(c, target, low, rng, 2);
    Ref cc = shannon(c, target, high, rng, 2);
    return circ_add(c, mkref(a, 0), b, cc, 0xAC, MAX_GATES);
  }
  return FAILREF;
}

/* Reservoir over exact Fab pairs. After proposing gates, require the
 * pair to use at least one of the new signals to avoid retrying base pairs. */
static int split_pairs(const Circ *c, tt target, tt care, int min_rows, int base_n,
                       Rng *rng, Split splits[SPLITS]) {
  unsigned seen = 0;
  for (int a = 0; a < c->n; a++) {
    for (int flip = 0; flip < 2; flip++) {
      tt low = care & (flip ? c->val[a] : ~c->val[a]);
      if (low == care || popc(low) < min_rows) continue;
      for (int b = a >= base_n ? 0 : base_n; b < c->n; b++) {
        if (a == b) continue;
        tt diff = (target ^ c->val[b]) & low;
        if (diff && diff != low) continue;
        Split pair = {a, b, flip, diff != 0};
        unsigned slot = seen < SPLITS ? seen : rng_below(rng, seen + 1);
        if (slot < SPLITS) splits[slot] = pair;
        seen++;
      }
    }
  }
  return seen < SPLITS ? (int)seen : SPLITS;
}

/* Given a, solve for b on its first half with up to three gates. This is a
 * target-directed alternative to sampling prefix LUTs. */
static int guided_b(Circ *c, tt target, tt care, int min_rows, Rng *rng, Split *split, int gates) {
  int offset = (int)rng_below(rng, (uint32_t)(2 * c->n)), n = c->n;
  int checked = 0;
  for (int i = 0; i < 2 * n; i++) {
    int index = (offset + i) % (2 * n), a = index / 2, flip = index % 2;
    tt low = care & (flip ? c->val[a] : ~c->val[a]);
    if (low == care || popc(low) < min_rows) continue;
    if (gates >= 2 && checked++ == (gates == 3 ? 3 : 6)) break;
    Circ branch = *c;
    Ref b = close_mask(&branch, target, low, rng, gates);
    if (b.node >= n) {
      *c = branch;
      *split = (Split){a, b.node, flip, b.neg};
      return 1;
    }
  }
  return 0;
}

/* Propose up to d_ab gates. Prefer a dependency on the previous proposal
 * on half the draws, while still allowing independent a and b. */
static void prefix(Circ *c, int n, Rng *rng) {
  int end = c->n + n;
  for (int attempt = 0; c->n < end && attempt < 8 * n; attempt++) {
    int a = (int)rng_below(rng, (uint32_t)c->n);
    int b = (int)rng_below(rng, (uint32_t)c->n);
    int cc = (int)rng_below(rng, (uint32_t)c->n);
    if (c->n > end - n && attempt % 2 == 0) cc = c->n - 1;
    if (a == b || a == cc || b == cc) continue;
    uint8_t imm = (uint8_t)(rng_below(rng, 127) + 1);
    circ_add(c, mkref(a, 0), mkref(b, 0), mkref(cc, 0), imm, MAX_GATES);
  }
}

/* With b fixed, a must be one on every mismatch. For any operand
 * triple, the maximal exact first half is all cells without mismatches.
 * This derives candidate a LUTs without guessing their immediates. */
static int guided_a(Circ *c, tt target, int min_rows, Ref b, Rng *rng, Split *split) {
  tt mismatch = target ^ ref_value(c, b);
  int best = 0, ties = 0;
  Fit fit = {0};
  for (int i = 0; i < c->n; i++) {
    tt vi = c->val[i];
    for (int j = i + 1; j < c->n; j++) {
      tt vj = c->val[j];
      tt halves[4] = {~vi & ~vj, ~vi & vj, vi & ~vj, vi & vj};
      for (int k = j + 1; k < c->n; k++) {
        tt vk = c->val[k], low = 0;
        uint8_t imm = 0;
        for (int q = 0; q < 4; q++) {
          tt cells[2] = { halves[q] & ~vk, halves[q] & vk };
          for (int p = 0; p < 2; p++) {
            if (cells[p] & mismatch) imm |= (uint8_t)(1 << (2 * q + p));
            else low |= cells[p];
          }
        }
        int rows = popc(low);
        if (rows < min_rows || rows == 64) continue;
        int rank = rows + (int)rng_below(rng, 4);
        if (rank < best || (rank == best && rng_below(rng, (uint32_t)++ties))) continue;
        if (rank > best) ties = 1;
        best = rank;
        fit = (Fit){.a = (int16_t)i, .b = (int16_t)j, .c = (int16_t)k, .imm = imm};
      }
    }
  }
  if (!best) return 0;
  Ref a = add_fit(c, &fit);
  if (a.node < 0 || a.node == b.node) return 0;
  *split = (Split){a.node, b.node, a.neg, b.neg};
  return 1;
}

/* A bounded recursive finisher for the nested masked side. It may propose
 * additional selectors, but the outer BSL64 split stays fixed. */
static Ref close_nested(Circ *c, tt target, tt care, Rng *rng) {
  Opt options;
  opt_defaults(&options);
  options.max_gates = c->n - NIN + 4;
  if (options.max_gates > MAX_GATES) options.max_gates = MAX_GATES;
  options.two_gate_budget = 2 * TWO_CHECKS;
  options.k_sel = 8;
  options.k_pair = 16;
  Ctx ctx = {.o = &options, .rng = rng};
  return build(&ctx, c, target, care, 0, 0);
}

/* Finish Fabc with f(b,c). Each mixed b-cell requires c or ~c.
 * Fix the first mixed cell to c, since flipping c globally is equivalent. */
static Ref finish_split(Circ *c, tt target, tt care, Split split, Rng *rng, int depth) {
  Ref a = mkref(split.a, split.flip_a), b = mkref(split.b, split.flip_b);
  tt high = care & ref_value(c, a), vb = ref_value(c, b);
  tt cells[2] = {high & ~vb, high & vb};
  tt need = 0;
  uint8_t imm = 0x0C; /* a=0: b */
  int mixed[2], count = 0;
  for (int i = 0; i < 2; i++) {
    tt ones = target & cells[i];
    if (ones && ones != cells[i]) {
      mixed[count++] = i;
      need |= cells[i];
      imm |= (uint8_t)(2 << (4 + 2 * i)); /* a=1, b=i: c */
    } else if (ones) {
      imm |= (uint8_t)(3 << (4 + 2 * i));
    }
  }

  int start = count == 2 ? (int)rng_below(rng, 2) : 0;
  /* Try all relative polarities at the cheap depth before going deeper. */
  for (int trial = 0; trial < (count == 2 ? 2 : 1); trial++) {
    tt want = target & need;
    uint8_t gate = imm;
    if (start ^ trial) {
      want ^= cells[mixed[1]];
      gate ^= (uint8_t)(3 << (4 + 2 * mixed[1]));
    }
    Circ branch = *c;
    Ref cc = FAILREF;
    if (depth <= 3) {
      cc = close_mask(&branch, want, need, rng, depth);
    } else if (depth == 4) {
      Split inner[SPLITS];
      int n = split_pairs(&branch, want, need, (popc(need) + 1) / 2, 0, rng, inner);
      for (int i = 0; i < n && is_fail(cc); i++)
        cc = finish_split(&branch, want, need, inner[i], rng, 2);
    } else {
      cc = close_nested(&branch, want, need, rng);
    }
    Ref result = circ_add(&branch, a, b, cc, gate, MAX_GATES);
    if (!is_fail(result)) {
      *c = branch;
      return result;
    }
  }
  return FAILREF;
}

static Ref finish_pairs(Circ *c, tt target, const Split *pairs, int count, int depth, Rng *rng) {
  for (int d = 1; d <= depth; d++) {
    for (int i = 0; i < count && (d < 3 || i < 2); i++) {
      Ref result = finish_split(c, target, FULLTT, pairs[i], rng, d);
      if (!is_fail(result)) return result;
    }
  }
  return FAILREF;
}

static Ref finish_selector(Circ *c, tt target, int a, int min_rows, int gates, Rng *rng) {
  int start = (int)rng_below(rng, 2);
  for (int i = 0; i < 2; i++) {
    int flip = start ^ i;
    tt low = flip ? c->val[a] : ~c->val[a];
    if (popc(low) < min_rows || low == FULLTT) continue;
    Circ branch = *c;
    Ref b = close_mask(&branch, target, low, rng, gates);
    if (b.node < 0 || b.node == a) continue;
    Split pair = {a, b.node, flip, b.neg};
    Ref result = finish_pairs(&branch, target, &pair, 1, 5, rng);
    if (is_fail(result)) continue;
    *c = branch;
    return result;
  }
  return FAILREF;
}

static Ref extend(Circ *c, tt target, int step, int trial, Rng *rng, int *method) {
  static const int min_coverage[] = {24, 26, 28, 29, 32};
  int min_rows = min_coverage[(trial + step) % 5];
  *method = DIRECT;
  if (!trial) {
    Ref direct = close_mask(c, target, FULLTT, rng, step ? 2 : 1);
    if (!is_fail(direct)) return direct;
  }
  Split pairs[SPLITS];
  int n;
  int lane = trial % 7;
  if (lane == 1 || lane == 2) {
    n = guided_b(c, target, FULLTT, min_rows, rng, pairs, lane + 1);
  } else if (lane == 3 || lane == 4) {
    int base_n = c->n;
    prefix(c, lane == 3 ? 1 : 1 + (trial / 7) % 3, rng);
    int b = c->n == base_n ? (int)rng_below(rng, (uint32_t)base_n) : c->n - 1;
    Ref ref = mkref(b, (int)rng_below(rng, 2));
    n = guided_a(c, target, min_rows, ref, rng, pairs);
    if (!n) {
      ref.neg ^= 1;
      n = guided_a(c, target, min_rows, ref, rng, pairs);
    }
  } else if (lane == 6) {
    prefix(c, 1 + (trial / 7) % 2, rng);
    *method = SELECTOR;
    return finish_selector(c, target, c->n - 1, min_rows, step ? 2 : 3, rng);
  } else {
    int base_n = lane ? c->n : 0;
    if (lane) prefix(c, 1 + (trial / 7) % 4, rng);
    n = split_pairs(c, target, FULLTT, min_rows, base_n, rng, pairs);
  }
  *method = SELECTOR;
  return finish_pairs(c, target, pairs, n, 5, rng);
}

enum { BEAM_WIDTH = 6 };
typedef struct {
  Circ circuit;
  int methods[4], rank;
  uint64_t signature;
} Trace;

typedef struct { int count; Trace traces[BEAM_WIDTH]; } Beam;

static void retain(Beam *beam, const Trace *candidate, int limit) {
  int position = 0;
  for (int i = 0; i < beam->count; i++) {
    if (beam->traces[i].signature == candidate->signature) {
      if (beam->traces[i].rank <= candidate->rank) return;
      for (int j = i + 1; j < beam->count; j++) beam->traces[j - 1] = beam->traces[j];
      beam->count--;
      break;
    }
    if (beam->traces[i].rank <= candidate->rank) position++;
  }
  if (position == limit) return;
  if (beam->count < limit) beam->count++;
  for (int i = beam->count - 1; i > position; i--) beam->traces[i] = beam->traces[i - 1];
  beam->traces[position] = *candidate;
}

static void offer(Beam *beam, Trace *branch, Ref result, int output, tt target,
                   int step, Rng *rng) {
  Circ *c = &branch->circuit;
  if (circ_set_output(c, output, result, target, MAX_GATES)) return;
  circ_compact(c);
  /* Early beam admits distinct near-best pools. Rank the final circuit
   * by size, with the selector method breaking otherwise equal ranks. */
  if (step == 3) {
    int splits = 0;
    for (int i = 0; i < 4; i++) splits += branch->methods[i] == SELECTOR;
    branch->rank = 8 * (c->n - NIN) + 4 - splits;
  } else {
    branch->rank = 4 * (c->n - NIN) + (int)rng_below(rng, 6)
                   + (branch->methods[step] == SHANNON);
  }
  int limit = step == 3 ? 1 : step == 2 ? 4 : BEAM_WIDTH;
  if (beam->count == limit && branch->rank > beam->traces[limit - 1].rank) return;
  branch->signature = circ_sig(c);
  retain(beam, branch, limit);
}

static void offer_split(Beam *next, Trace *branch, Split split, int output, tt target,
                         int step, int depth, Rng *rng) {
  Ref result = finish_pairs(&branch->circuit, target, &split, 1, depth, rng);
  branch->methods[step] = SELECTOR;
  offer(next, branch, result, output, target, step, rng);
}

typedef struct { Fit a, b; tt low, value_b; } PrefixPair;
enum { PAIR_BUCKETS = 6, PAIRS_PER_BUCKET = 12, MAX_TRIPLES = 46 * 45 * 44 / 6 };

/* Enumerate two independent one-gate prefix functions by combining the
 * b-immediate constraints of selected a cells. An overlapping b entry
 * must require the same bit in all selected cells. Exhaust the initial
 * primary triples and stratify the larger pools by first-half coverage. */
static void two_lut_prefixes(Beam *next, const Trace *base, int output, tt target,
                              int step, int trials, Rng *rng) {
  const Circ *c = &base->circuit;
  Fit triples[MAX_TRIPLES];
  int nt = 0;
  for (int i = 0; i < c->n; i++)
    for (int j = i + 1; j < c->n; j++)
      for (int k = j + 1; k < c->n; k++)
        triples[nt++] = (Fit){.a = (int16_t)i, .b = (int16_t)j, .c = (int16_t)k};
  PrefixPair samples[PAIR_BUCKETS][PAIRS_PER_BUCKET];
  unsigned seen[PAIR_BUCKETS] = {0};
  int an = step && nt > trials ? trials : nt, bn = step && nt > 384 ? 384 : nt;
  int offset = step ? (int)rng_below(rng, (uint32_t)nt) : 0;
  for (int at = 0; at < an; at++) {
    Fit a = triples[(offset + at * nt / an) % nt];
    tt cells[8];
    for (int p = 0; p < 8; p++)
      cells[p] = lop3_eval(c->val[a.a], c->val[a.b], c->val[a.c], (uint8_t)(1 << p));
    int b_offset = step ? (int)rng_below(rng, (uint32_t)nt) : 0;
    for (int bt = 0; bt < bn; bt++) {
      Fit b = triples[(b_offset + bt * nt / bn) % nt];
      uint8_t wants[8], cares[8];
      unsigned eligible = 0;
      tt eligible_rows = 0;
      for (int p = 0; p < 8; p++)
        if (cells[p] && lut3_fit(target, cells[p], c->val[b.a], c->val[b.b], c->val[b.c],
                                 &wants[p], &cares[p])) {
          eligible |= 1u << p;
          eligible_rows |= cells[p];
        }
      if (popc(eligible_rows) < 24) continue;
      for (unsigned subset = eligible; subset; subset = (subset - 1) & eligible) {
        uint8_t want = 0, care = 0;
        tt low = 0;
        int conflict = 0;
        for (int p = 0; p < 8; p++) {
          if (!(subset & (1u << p))) continue;
          if ((want ^ wants[p]) & care & cares[p]) { conflict = 1; break; }
          want |= wants[p];
          care |= cares[p];
          low |= cells[p];
        }
        int rows = popc(low);
        if (conflict || rows < 24 || rows == 64) continue;
        a.imm = (uint8_t)~subset;
        b.imm = dc_fill(want, care, DC_SIMPLIFY, rng);
        if (step) {
          unsigned bucket = (unsigned)(rows - 24) / 4;
          if (bucket >= PAIR_BUCKETS) bucket = PAIR_BUCKETS - 1;
          tt vb = lop3_eval(c->val[b.a], c->val[b.b], c->val[b.c], b.imm);
          unsigned filled = seen[bucket] < PAIRS_PER_BUCKET ? seen[bucket] : PAIRS_PER_BUCKET;
          int duplicate = 0;
          for (unsigned p = 0; p < filled; p++)
            duplicate |= samples[bucket][p].low == low && samples[bucket][p].value_b == vb;
          if (duplicate) continue;
          unsigned slot = seen[bucket]++;
          if (slot >= PAIRS_PER_BUCKET) slot = rng_below(rng, slot + 1);
          if (slot < PAIRS_PER_BUCKET) samples[bucket][slot] = (PrefixPair){a, b, low, vb};
          continue;
        }
        if (lop3_support(a.imm) != 7 || lop3_support(b.imm) != 7) continue;
        Trace branch = *base;
        Ref va = add_fit(&branch.circuit, &a);
        Ref vb = add_fit(&branch.circuit, &b);
        if (va.node < 0 || vb.node < 0 || va.node == vb.node) continue;
        offer_split(next, &branch, (Split){va.node, vb.node, va.neg, vb.neg}, output, target,
                    step, 3, rng);
      }
    }
  }
  for (int bucket = PAIR_BUCKETS - 1; bucket >= 0; bucket--) {
    unsigned count = seen[bucket] < PAIRS_PER_BUCKET ? seen[bucket] : PAIRS_PER_BUCKET;
    for (unsigned k = 0; k < count; k++) {
      Trace branch = *base;
      const PrefixPair *pair = &samples[bucket][k];
      Ref a = add_fit(&branch.circuit, &pair->a), b = add_fit(&branch.circuit, &pair->b);
      if (a.node < 0 || b.node < 0 || a.node == b.node) continue;
      offer_split(next, &branch, (Split){a.node, b.node, a.neg, b.neg}, output, target,
                  step, k < 2 ? 5 : k < 4 ? 3 : 2, rng);
    }
  }
}

static void first_prefixes(Beam *next, const Trace *base, int output, tt target, Rng *rng) {
  int offset = (int)rng_below(rng, 2 * NIN);
  for (int i = 0; i < 2 * NIN; i++) {
    int index = (offset + i) % (2 * NIN), a = index / 2, flip = index % 2;
    Trace branch = *base;
    tt care = flip ? INPUT[a] : ~INPUT[a];
    Ref b = close_mask(&branch.circuit, target, care, rng, 2);
    if (!is_fail(b)) {
      if (b.node >= 0 && b.node != a)
        offer_split(next, &branch, (Split){a, b.node, flip, b.neg}, output, target, 0, 5, rng);
      continue;
    }
    Closure matches[32];
    int count = close_three(&base->circuit, target, care, rng, matches, 32);
    for (int j = 0; j < count; j++) {
      branch = *base;
      branch.circuit = matches[j].circuit;
      b = matches[j].root;
      if (b.node >= 0 && b.node != a)
        offer_split(next, &branch, (Split){a, b.node, flip, b.neg}, output, target, 0, 5, rng);
    }
  }
}

/* Once outputs have populated the base, sweep the primary selectors and a
 * rotating subset of live selectors. A first-half fit only earns retention
 * if its complementary half also closes. */
static void pool_prefixes(Beam *next, const Trace *base, int output, tt target,
                           int step, int trials, Rng *rng) {
  const Circ *c = &base->circuit;
  int signals = c->n - NIN;
  int count = trials < 2 * signals ? trials : 2 * signals;
  int offset = signals ? (int)rng_below(rng, (uint32_t)(2 * signals)) : 0;
  for (int i = 0; i < 2 * NIN + count; i++) {
    int index = i < 2 * NIN ? i : 2 * NIN + (offset + i - 2 * NIN) % (2 * signals);
    int a = index / 2, flip = index % 2;
    tt low = flip ? c->val[a] : ~c->val[a];
    int rows = popc(low);
    if (rows < 24 || rows == 64) continue;
    Fit fits[3];
    Two pairs[4];
    int nf = find_lut(c, target, low, rng, 3, DC_SIMPLIFY, fits, NULL);
    int np = nf ? 0 : find_twos(c, target, low, rng, 4 * TWO_CHECKS, DC_SIMPLIFY, pairs, 4);
    for (int k = 0; k < nf + np; k++) {
      Trace branch = *base;
      Ref b = nf ? add_fit(&branch.circuit, &fits[k]) :
        add_two(&branch.circuit, &pairs[k], target, low, rng);
      if (b.node < 0 || b.node == a) continue;
      int depth = k == 0 ? 5 : 3;
      offer_split(next, &branch, (Split){a, b.node, flip, b.neg}, output, target,
                  step, depth, rng);
    }
  }
}

static void grow_beam(Beam *next, const Beam *base, int output, tt target, int step,
                      int trials, Rng *rng) {
  next->count = 0;
  if (!step) first_prefixes(next, &base->traces[0], output, target, rng);
  for (int i = 0; i < base->count; i++) {
    if (step) pool_prefixes(next, &base->traces[i], output, target, step, trials, rng);
    two_lut_prefixes(next, &base->traces[i], output, target, step, trials, rng);
    for (int trial = 0; trial <= trials; trial++) {
      Trace branch = base->traces[i];
      Circ *c = &branch.circuit;
      int *method = &branch.methods[step];
      *method = SHANNON;
      Ref result = trial == trials ? shannon(c, target, FULLTT, rng, 1) :
        extend(c, target, step, trial, rng, method);
      offer(next, &branch, result, output, target, step, rng);
    }
  }
  /* A pool that had few exact first cones gets extra attempts with a
   * constructed selector and a directed b fit, up to four prefix LUTs. */
  if (!step && (next->count < 2 || next->traces[0].circuit.n - NIN >= 8)) {
    for (int i = 0; i < 4 + trials / 2; i++) {
      Trace branch = base->traces[0];
      Circ *c = &branch.circuit;
      prefix(c, 1, rng);
      if (c->n == NIN) continue;
      Ref result = finish_selector(c, target, c->n - 1, 24, 3, rng);
      branch.methods[0] = SELECTOR;
      offer(next, &branch, result, output, target, step, rng);
    }
  }
}

static double cpu_seconds(void) {
#ifdef _WIN32
  FILETIME create, exit, kernel, user;
  if (!GetProcessTimes(GetCurrentProcess(), &create, &exit, &kernel, &user)) return -1;
  ULARGE_INTEGER k = {.LowPart = kernel.dwLowDateTime, .HighPart = kernel.dwHighDateTime};
  ULARGE_INTEGER u = {.LowPart = user.dwLowDateTime, .HighPart = user.dwHighDateTime};
  return (k.QuadPart + u.QuadPart) / 10000000.0;
#else
  clock_t now = clock();
  return now == (clock_t)-1 ? -1 : (double)now / CLOCKS_PER_SEC;
#endif
}

static int parse_uint(const char *s, int base, uint64_t *value) {
  char *end;
  if (!*s || *s == '-') return 0;
  errno = 0;
  *value = strtoull(s, &end, base);
  return !errno && end != s && !*end;
}

int main(int argc, char **argv) {
  tt targets[4];
  uint64_t restarts, trials, seed, budget = 0;
  if ((argc != 8 && argc != 9) ||
      !parse_uint(argv[1], 10, &restarts) || restarts < 1 || restarts > 100000 ||
      !parse_uint(argv[2], 10, &trials) || trials < 1 || trials > 1000 ||
      !parse_uint(argv[3], 10, &seed) ||
      (argc == 9 && (!parse_uint(argv[8], 10, &budget) || budget < 1))) {
    fprintf(stderr, "usage: bsl64 RESTARTS_PER_ORDER TRIALS_PER_OUTPUT SEED Y0_HEX Y1_HEX Y2_HEX Y3_HEX [CPU_SECONDS]\n");
    return 2;
  }
  for (int i = 0; i < 4; i++)
    if (!parse_uint(argv[4 + i], 16, &targets[i])) return 2;

  tt_init();
  Rng rng;
  rng_seed(&rng, seed);
  double begin = cpu_seconds();
  double deadline = begin + (double)budget;
  uint64_t attempted = 0;
  unsigned complete = 0, first_pools = 0, first_selector_pools = 0;
  Beam root = {.count = 1};
  circ_init(&root.traces[0].circuit);
  for (unsigned restart = 0; restart < restarts; restart++) {
    for (int a = 0; a < 4; a++) {
      if (budget && cpu_seconds() >= deadline) goto finished;
      Beam first;
      grow_beam(&first, &root, a, targets[a], 0, (int)trials, &rng);
      first_pools += (unsigned)first.count;
      for (int i = 0; i < first.count; i++)
        first_selector_pools += first.traces[i].methods[0] == SELECTOR;
      for (int b = 0; b < 4; b++) {
        if (a == b) continue;
        if (budget && cpu_seconds() >= deadline) goto finished;
        Beam second;
        grow_beam(&second, &first, b, targets[b], 1, (int)trials, &rng);
        for (int cc = 0; cc < 4; cc++) {
          if (cc == a || cc == b) continue;
          if (budget && cpu_seconds() >= deadline) goto finished;
          attempted++;
          int last = 6 - a - b - cc;
          Beam third, final;
          grow_beam(&third, &second, cc, targets[cc], 2, (int)trials, &rng);
          grow_beam(&final, &third, last, targets[last], 3, (int)trials, &rng);
          if (!final.count) continue;
          const Trace *best = &final.traces[0];
          if (!circ_self_verify(&best->circuit, targets)) {
            fprintf(stderr, "trace failed verification\n");
            return 1;
          }
          complete++;
          printf("{\"kind\":\"circuit\",\"restart\":%u,\"order\":[%d,%d,%d,%d],"
                 "\"methods\":[%d,%d,%d,%d],\"circuit\":",
                 restart, a, b, cc, last,
                 best->methods[0], best->methods[1], best->methods[2], best->methods[3]);
          circ_json(&best->circuit, stdout);
          puts("}");
        }
      }
    }
  }
finished:;
  double end = cpu_seconds();
  if (begin < 0 || end < begin) {
    fprintf(stderr, "process CPU clock unavailable\n");
    return 1;
  }
  printf("{\"kind\":\"cost\",\"attempted\":%" PRIu64 ",\"complete\":%u,"
         "\"first_pools\":%u,\"first_selector_pools\":%u,"
         "\"closure_checks\":%" PRIu64 ",\"cpu_seconds\":%.6f}\n",
         attempted, complete, first_pools, first_selector_pools, g_checks, end - begin);
  return ferror(stdout) ? 1 : 0;
}
