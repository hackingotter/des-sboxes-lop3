/*
 * Copyright (c) 2026 hackingotter
 * SPDX-License-Identifier: MIT
 */

#define _POSIX_C_SOURCE 199309L
#include "search.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <time.h>
#endif

int use_cpu_clock = 0;
double now_s(void) {
  if (use_cpu_clock) return (double)clock() / CLOCKS_PER_SEC;
#ifdef _WIN32
  LARGE_INTEGER f, c;
  QueryPerformanceFrequency(&f);
  QueryPerformanceCounter(&c);
  return (double)c.QuadPart / (double)f.QuadPart;
#else
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
#endif
}

static void die_verify(const char *where) {
  fprintf(stderr, "lop3synth: self-verify failed in %s\n", where);
  exit(3);
}

/* ---------------------------------------------------------------- emit */

void emit_init(Emit *E, FILE *f, int box, uint64_t seed, const tt *targets, int slack, int stats_time) {
  memset(E, 0, sizeof *E);
  E->f = f; E->box = box; E->seed = seed; E->targets = targets; E->slack = slack;
  E->stats_time = stats_time; E->best_ctx = E->best_build = 1 << 30; E->t0 = now_s();
  E->cap = 1024;
  E->sigs = calloc(E->cap, sizeof(uint64_t));
}

static int sig_insert(Emit *E, uint64_t s) {
  if (s == 0) s = 1;
  if (2 * (E->nsig + 1) > E->cap) {
    size_t oc = E->cap;
    uint64_t *old = E->sigs;
    E->cap *= 2;
    E->sigs = calloc(E->cap, sizeof(uint64_t));
    E->nsig = 0;
    for (size_t i = 0; i < oc; i++)
      if (old[i]) sig_insert(E, old[i]);
    free(old);
  }
  size_t i = (size_t)(s * 0x9E3779B97F4A7C15ULL) & (E->cap - 1);
  while (E->sigs[i]) {
    if (E->sigs[i] == s) return 0;
    i = (i + 1) & (E->cap - 1);
  }
  E->sigs[i] = s;
  E->nsig++;
  return 1;
}

/* Emits C if within slack of the best and new; always self-verifies first. */
int emit_circ(Emit *E, const Circ *C, const char *phase) {
  if (!circ_self_verify(C, E->targets)) die_verify(phase);
  int g = circ_gates(C), fu = circ_fusable_count(C), ctx = 2 * g - fu;
  int is_build = !strcmp(phase, "build");
  if (ctx < E->best_ctx) E->best_ctx = ctx;
  if (is_build && ctx < E->best_build) E->best_build = ctx;
  if (ctx > (is_build ? E->best_build : E->best_ctx) + E->slack) return 0;
  uint64_t sig = circ_sig(C);
  if (!sig_insert(E, sig)) return 0;
  if (!E->f) return 1;
  fprintf(E->f, "{\"kind\":\"circuit\",\"box\":%d,\"seed\":%llu,\"iter\":%ld,\"phase\":\"%s\",\"t\":%.2f,"
          "\"gates\":%d,\"fusable\":%d,\"ctx\":%d,\"depth\":%d,\"sig\":\"%016llx\",\"circuit\":",
          E->box, (unsigned long long)E->seed, E->iter, phase, E->stats_time ? now_s() - E->t0 : 0.0,
          g, fu, ctx, circ_depth(C), (unsigned long long)sig);
  circ_json(C, E->f);
  fprintf(E->f, ",\"prefix_id\":%d", C->prefix_id);
  fputs("}\n", E->f);
  fflush(E->f);
  E->emitted++;
  return 1;
}

/* ---------------------------------------------------------------- beam */

typedef struct {
  int idx, live, reach1, reach2, ctx, depth;
  double f;
  uint64_t rnd, sig;
} Key;

static int g_final_step;
static int g_use_f;
static int cmp_key(const void *p, const void *q) {
  const Key *a = p, *b = q;
#define CMP(f) if (a->f != b->f) return a->f < b->f ? -1 : 1
  if (g_final_step) {
    CMP(ctx); CMP(depth);
  } else {
    if (g_use_f) CMP(f);
    CMP(live);
    if (a->reach1 != b->reach1) return a->reach1 > b->reach1 ? -1 : 1;
    if (a->reach2 != b->reach2) return a->reach2 > b->reach2 ? -1 : 1;
  }
  CMP(rnd); CMP(idx);
#undef CMP
  return 0;
}

static void reach(const Ctx *x, const Circ *C, const tt T[4], int *r1, int *r2) {
  *r1 = *r2 = 0;
  for (int k = 0; k < 4; k++) {
    if (C->out[k] >= 0) continue;
    if (!is_fail(find_existing(C, T[k], FULLTT)) || find_lut(C, T[k], FULLTT, NULL, 1, DC_ZERO, NULL, NULL)) {
      (*r1)++;
    } else if (x->o->reach2_budget > 0 && C->n <= x->o->two_gate_max_n) {
      Two t;
      *r2 += find_two(C, T[k], FULLTT, NULL, x->o->reach2_budget, DC_ZERO, &t);
    }
  }
}

/* Returns 0 ok, -1 build failure. Aborts on an inconsistent result. */
static int place_output(Ctx *x, Circ *C, const tt T[4], int k) {
  Ref r = build(x, C, T[k], FULLTT, 0, 0);
  x->builds++;
  if (is_fail(r)) return -1;
  if (r.node >= 0 && (C->val[r.node] ^ (r.neg ? FULLTT : 0)) != T[k]) die_verify("build");
  if (circ_set_output(C, k, r, T[k], x->o->max_gates) < 0) return -1;
  int complete = 1;
  for (int j = 0; j < 4; j++) complete &= C->out[j] >= 0;
  if (complete) C->prefix_keep = 0;
  circ_compact_keep(C, C->prefix_keep);
  return 0;
}

static int rollout_cost(Ctx *x, const Circ *C, const tt T[4], int n) {
  int best = 1 << 20;
  for (int i = 0; i < n; i++) {
    Circ c = *C;
    int rem[4], nr = 0, good = 1;
    for (int k = 0; k < 4; k++) if (c.out[k] < 0) rem[nr++] = k;
    for (int a = nr - 1; a > 0; a--) { int j = (int)rng_below(x->rng, (uint32_t)(a + 1)), t = rem[a]; rem[a] = rem[j]; rem[j] = t; }
    for (int a = 0; a < nr && good; a++) good = place_output(x, &c, T, rem[a]) == 0;
    if (good && circ_gates(&c) < best) best = circ_gates(&c);
  }
  return best;
}

static int past(double deadline) { return deadline < INFINITY && now_s() > deadline; }

int synth_once(Ctx *x, const tt T[4], Circ *finals, int maxf, double deadline) {
  const Opt *o = x->o;
  int B = o->beam < 1 ? 1 : o->beam, R = o->R < 1 ? 1 : o->R;
  int ob = o->out_branch < 1 ? 1 : o->out_branch > 4 ? 4 : o->out_branch;
  int maxk = B * ob * R;
  Circ *beam = malloc(sizeof(Circ) * (size_t)B), *kids = malloc(sizeof(Circ) * (size_t)maxk);
  Key *keys = malloc(sizeof(Key) * (size_t)maxk);
  uint64_t *bsig = malloc(sizeof(uint64_t) * (size_t)B);
  int nb = 1, res = 0;
  circ_init(&beam[0]);
  if (o->prefix_count) beam[0] = o->prefix_bank[rng_below(x->rng, (uint32_t)o->prefix_count)];
  for (int step = 0; step < 4; step++) {
    int nk = 0;
    for (int bi = 0; bi < nb; bi++) {
      int rem[4], nr = 0;
      for (int k = 0; k < 4; k++)
        if (beam[bi].out[k] < 0) rem[nr++] = k;
      for (int i = nr - 1; i > 0; i--) {
        int j = (int)rng_below(x->rng, (uint32_t)(i + 1)), t = rem[i];
        rem[i] = rem[j]; rem[j] = t;
      }
      if (nr > ob) nr = ob;
      for (int t = 0; t < nr; t++)
        for (int j = 0; j < R; j++) {
          kids[nk] = beam[bi];
          if (place_output(x, &kids[nk], T, rem[t]) < 0) continue;
          Key *kk = &keys[nk];
          kk->idx = nk;
          kk->live = kids[nk].n - NIN;
          kk->reach1 = kk->reach2 = 0;
          if (step < 3) reach(x, &kids[nk], T, &kk->reach1, &kk->reach2);
          kk->f = (step < 3 && o->rollouts > 0) ? rollout_cost(x, &kids[nk], T, o->rollouts) : kk->live;
          kk->ctx = step == 3 ? circ_ctx(&kids[nk]) : 0;
          kk->depth = step == 3 ? circ_depth(&kids[nk]) : 0;
          kk->rnd = rng_next(x->rng);
          kk->sig = circ_sig(&kids[nk]);
          nk++;
        }
      if (past(deadline)) break;
    }
    if (nk == 0) goto out;
    g_final_step = step == 3;
    g_use_f = o->rollouts > 0;
    qsort(keys, (size_t)nk, sizeof(Key), cmp_key);
    nb = 0;
    for (int i = 0; i < nk && nb < B; i++) {
      int dup = 0;
      for (int j = 0; j < nb; j++) dup |= bsig[j] == keys[i].sig;
      if (dup) continue;
      bsig[nb] = keys[i].sig;
      beam[nb++] = kids[keys[i].idx];
    }
    if (step < 3 && past(deadline)) goto out;
  }
  for (int i = 0; i < nb && res < maxf; i++) finals[res++] = beam[i];
out:
  free(beam); free(kids); free(keys); free(bsig);
  return res;
}

/* ---------------------------------------------------------------- LNS */

static int better(const Circ *a, int ca, const Circ *b, int cb) {
  if (ca != cb) return ca < cb;
  return circ_depth(a) < circ_depth(b);
}

void lns(Ctx *x, const tt T[4], const Circ *start, int iters, Emit *E, double deadline, Circ *best) {
  const Opt *o = x->o;
  Circ cur = *start, nw;
  *best = *start;
  int ccur = circ_ctx(&cur), cbest = ccur, stale = 0;
  for (int it = 0; it < iters; it++) {
    if (past(deadline)) break;
    nw = cur;
    uint32_t mv = rng_below(x->rng, 10);
    if (mv < 4) {                                   /* R1: private cone of one output */
      nw.out[rng_below(x->rng, 4)] = -1;
    } else if (mv < 8 && nw.n > NIN) {              /* R2: a gate and its fanout */
      uint8_t del[MAXN] = { 0 };
      int g = NIN + (int)rng_below(x->rng, (uint32_t)(nw.n - NIN));
      del[g] = 1;
      for (int i = g + 1; i < nw.n; i++) del[i] = del[nw.a[i]] | del[nw.b[i]] | del[nw.c[i]];
      for (int k = 0; k < 4; k++)
        if (nw.out[k] >= 0 && del[nw.out[k]]) nw.out[k] = -1;
    } else {                                        /* R3: private cones of two outputs */
      int k1 = (int)rng_below(x->rng, 4), k2 = (k1 + 1 + (int)rng_below(x->rng, 3)) % 4;
      nw.out[k1] = nw.out[k2] = -1;
    }
    circ_compact(&nw);
    Circ ruined = nw, tryc;
    int ok = 0, ctry = 0;
    for (int tr = 0; tr < (o->lns_tries < 1 ? 1 : o->lns_tries); tr++) {
      int rem[4], nr = 0, good = 1;
      tryc = ruined;
      for (int k = 0; k < 4; k++)
        if (tryc.out[k] < 0) rem[nr++] = k;
      for (int i = nr - 1; i > 0; i--) {
        int j = (int)rng_below(x->rng, (uint32_t)(i + 1)), t = rem[i];
        rem[i] = rem[j]; rem[j] = t;
      }
      for (int i = 0; i < nr && good; i++) good = place_output(x, &tryc, T, rem[i]) == 0;
      if (!good) continue;
      int ct = circ_ctx(&tryc);
      if (!ok || ct < ctry) { nw = tryc; ctry = ct; ok = 1; }
    }
    if (!ok) { stale++; continue; }
    if (!circ_self_verify(&nw, T)) die_verify("lns");
    int c = circ_ctx(&nw), delta = c - ccur;
    double tsa = o->sa_t0 > 0 ? o->sa_t0 * pow(0.05 / o->sa_t0, (double)it / (iters > 1 ? iters : 1)) : 0;
    int acc = delta <= 0 || (tsa > 0 && rng_unit(x->rng) < exp(-delta / tsa));
    if (acc) {
      cur = nw; ccur = c;
      emit_circ(E, &cur, "lns");
    }
    if (better(&nw, c, best, cbest)) { *best = nw; cbest = c; stale = 0; }
    else if (++stale > o->restart_after) { cur = *best; ccur = cbest; stale = 0; }
  }
}

/* Diagnostic: drop the outputs in `mask` from `start`, rebuild them n times
   (random order), and return the best total gate count; hist[g] counts results. */
int probe_drop(const Opt *o, const tt T[4], const Circ *start, int mask, long n, uint64_t seed, int *hist, Circ *best) {
  Rng rng;
  rng_seed(&rng, seed);
  Ctx x = { o, &rng, 0 };
  Circ base = *start;
  for (int k = 0; k < 4; k++) if (mask >> k & 1) base.out[k] = -1;
  circ_compact(&base);
  int bg = 1 << 30;
  for (long it = 0; it < n; it++) {
    Circ c = base;
    int rem[4], nr = 0, good = 1;
    for (int k = 0; k < 4; k++) if (c.out[k] < 0) rem[nr++] = k;
    for (int i = nr - 1; i > 0; i--) { int j = (int)rng_below(&rng, (uint32_t)(i + 1)), t = rem[i]; rem[i] = rem[j]; rem[j] = t; }
    for (int i = 0; i < nr && good; i++) good = place_output(&x, &c, T, rem[i]) == 0;
    if (!good) continue;
    if (!circ_self_verify(&c, T)) die_verify("probe");
    int g = circ_gates(&c);
    if (g < MAXN) hist[g]++;
    if (g < bg) { bg = g; *best = c; }
  }
  return bg;
}

/* ---------------------------------------------------------------- main loop */

static void stats_line(Emit *E, const Ctx *x, long iter, int final) {
  if (!E->f) return;
  fprintf(E->f, "{\"kind\":\"%s\",\"iter\":%ld,\"builds\":%llu,\"lut3_checks\":%llu,\"best_ctx\":%d,\"emitted\":%ld",
          final ? "done" : "stats", iter, (unsigned long long)x->builds, (unsigned long long)g_checks,
          E->best_ctx, E->emitted);
  if (final) fprintf(E->f, ",\"iters\":%ld", iter);
  if (E->stats_time) {
    double t = now_s() - E->t0;
    fprintf(E->f, ",\"t\":%.2f,\"checks_per_s\":%.0f,\"builds_per_s\":%.1f", t,
            t > 0 ? g_checks / t : 0.0, t > 0 ? x->builds / t : 0.0);
  }
  fputs("}\n", E->f);
  fflush(E->f);
}

static int cmp_ctx_circ(const void *p, const void *q) {
  const Circ *a = p, *b = q;
  int ca = circ_ctx(a), cb = circ_ctx(b);
  if (ca != cb) return ca < cb ? -1 : 1;
  int da = circ_depth(a), db = circ_depth(b);
  return (da > db) - (da < db);
}

int run_synth(const Opt *o, const tt T[4], uint64_t seed, Emit *E, long iters, double seconds, const Circ *init) {
  Rng rng;
  rng_seed(&rng, seed);
  Ctx x = { o, &rng, 0 };
  double deadline = seconds > 0 ? E->t0 + seconds : INFINITY;
  double next_stats = E->t0 + 10;
  int maxf = o->beam < 1 ? 1 : o->beam;
  Circ *finals = malloc(sizeof(Circ) * (size_t)maxf), cur, best;
  if (init) {
    cur = *init;
    emit_circ(E, &cur, "init");
  }
  long iter = 0;
  for (; iters < 0 || iter < iters; iter++) {
    if (past(deadline)) break;
    E->iter = iter;
    if (init) {
      lns(&x, T, &cur, o->lns_iters, E, deadline, &best);
      if (circ_ctx(&best) <= circ_ctx(&cur)) cur = best;
      emit_circ(E, &cur, "lns");
    } else {
      int nf = synth_once(&x, T, finals, maxf, deadline);
      qsort(finals, (size_t)nf, sizeof(Circ), cmp_ctx_circ);
      for (int i = 0; i < nf; i++) emit_circ(E, &finals[i], "build");
      for (int i = 0; i < nf && i < o->lns_from; i++) {
        lns(&x, T, &finals[i], o->lns_iters, E, deadline, &best);
        emit_circ(E, &best, "lns");
      }
    }
    if (iters >= 0) stats_line(E, &x, iter, 0);
    else if (now_s() >= next_stats) { stats_line(E, &x, iter, 0); next_stats += 10; }
  }
  stats_line(E, &x, iter, 1);
  free(finals);
  return 0;
}
