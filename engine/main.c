/*
 * Copyright (c) 2026 hackingotter
 * SPDX-License-Identifier: MIT
 */

/* lop3synth: from-scratch LOP3 S-box synthesizer.
 *   lop3synth synth --targets H0 H1 H2 H3 [--box N] --seed S (--seconds X | --iters N) [opts] [--out f]
 *   lop3synth selftest | inputs | bench [--seconds S] */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "search.h"

static int usage(void) {
  fprintf(stderr,
          "usage: lop3synth synth --targets H0 H1 H2 H3 [--box N] --seed S (--seconds X | --iters N)\n"
          "         [--beam 8] [--R 4] [--out-branch 4] [--temp 0.3] [--alpha 2] [--beta 1]\n"
          "         [--k-sel 4] [--k-pair 8] [--gate-depth 3] [--dc simplify|random|zero]\n"
          "         [--unary-pol random|all] [--two-gate 1] [--two-gate-max-n 36] [--two-gate-budget N]\n"
          "         [--reach2-budget N] [--collect 4] [--max-gates 40] [--lns-from 2] [--lns-iters 2000]\n"
          "         [--sa-t0 0.5] [--restart-after 300] [--slack 2] [--lns-tries 1] [--rollouts 0] [--prefix-bank file] [--cpu-seconds X] [--init file [--probe-drop MASK]] [--stats-time] [--out f]\n"
          "       lop3synth selftest | inputs | bench [--seconds 3]\n");
  return 2;
}

/* ---------------------------------------------------------------- selftest */

static int fails = 0;
#define CHECK(cond, ...) do { if (!(cond)) { fails++; if (fails < 20) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); } } } while (0)

static tt lop3_brute(tt a, tt b, tt c, uint8_t imm) {
  tt r = 0;
  for (int x = 0; x < 64; x++) {
    int p = (int)((a >> x & 1) << 2 | (b >> x & 1) << 1 | (c >> x & 1));
    r |= (tt)((imm >> p) & 1) << x;
  }
  return r;
}

static void random_circ(Circ *C, Rng *r, int gates) {
  circ_init(C);
  for (int g = 0; g < gates; g++) {
    int n = C->n;
    circ_append_raw(C, (int)rng_below(r, (uint32_t)n), (int)rng_below(r, (uint32_t)n),
                    (int)rng_below(r, (uint32_t)n), (uint8_t)rng_next(r));
  }
}

static int selftest(void) {
  Rng r;
  rng_seed(&r, 12345);
  /* lop3_eval, flip_operand, fix_operand, lop3_support vs brute force */
  for (int imm = 0; imm < 256; imm++) {
    for (int t = 0; t < 4; t++) {
      tt a = rng_next(&r), b = rng_next(&r), c = rng_next(&r);
      CHECK(lop3_eval(a, b, c, (uint8_t)imm) == lop3_brute(a, b, c, (uint8_t)imm), "lop3_eval imm %02x", imm);
      tt ops[3] = { a, b, c };
      for (int pos = 0; pos < 3; pos++) {
        tt f[3] = { a, b, c };
        f[pos] = ~ops[pos];
        CHECK(lop3_eval(a, b, c, flip_operand((uint8_t)imm, pos)) == lop3_brute(f[0], f[1], f[2], (uint8_t)imm),
              "flip_operand imm %02x pos %d", imm, pos);
        for (int v = 0; v < 2; v++) {
          f[pos] = v ? FULLTT : 0;
          CHECK(lop3_eval(a, b, c, fix_operand((uint8_t)imm, pos, v)) == lop3_brute(f[0], f[1], f[2], (uint8_t)imm),
                "fix_operand imm %02x", imm);
        }
      }
    }
    for (int pos = 0; pos < 3; pos++) {
      int m = 4 >> pos, dep = 0;
      for (int p = 0; p < 8; p++) dep |= ((imm >> p) & 1) != ((imm >> (p ^ m)) & 1);
      CHECK(((lop3_support((uint8_t)imm) >> pos) & 1) == dep, "lop3_support imm %02x pos %d", imm, pos);
    }
  }
  /* inputs */
  for (int i = 0; i < NIN; i++)
    for (int x = 0; x < 64; x++) CHECK((int)(INPUT[i] >> x & 1) == ((x >> (5 - i)) & 1), "INPUT %d", i);
  /* lut3_fit: planted always fits; non-fittable confirmed by brute force */
  for (int t = 0; t < 20000; t++) {
    tt x = rng_next(&r), y = rng_next(&r), z = rng_next(&r);
    if (t & 1) { x &= rng_next(&r); z |= rng_next(&r); }
    tt M = (t % 3 == 0) ? FULLTT : rng_next(&r) | rng_next(&r);
    uint8_t imm0 = (uint8_t)rng_next(&r), imm, care;
    tt T = (lop3_eval(x, y, z, imm0) & M) | (rng_next(&r) & ~M);
    int ok = lut3_fit(T, M, x, y, z, &imm, &care);
    CHECK(ok, "planted lut3_fit");
    for (int pol = 0; ok && pol < 3; pol++) {
      uint8_t f = dc_fill(imm, care, pol, &r);
      CHECK(((lop3_eval(x, y, z, f) ^ T) & M) == 0, "fit imm reproduces T on M (dc %d)", pol);
    }
    tt T2 = rng_next(&r);
    tt M2 = rng_next(&r) & rng_next(&r) & rng_next(&r);
    tt x2 = INPUT[rng_below(&r, 6)] ^ (rng_next(&r) & rng_next(&r));
    ok = lut3_fit(T2, M2, x2, y, z, &imm, &care);
    int brute = 0;
    for (int i = 0; i < 256; i++) brute |= ((lop3_eval(x2, y, z, (uint8_t)i) ^ T2) & M2) == 0;
    CHECK(ok == brute, "lut3_fit vs brute force");
    if (ok) CHECK(((lop3_eval(x2, y, z, imm) ^ T2) & M2) == 0, "fit verifies");
  }
  /* find_existing / find_lut on a circuit */
  for (int t = 0; t < 300; t++) {
    Circ C;
    random_circ(&C, &r, 10);
    int i = (int)rng_below(&r, (uint32_t)C.n), j = (int)rng_below(&r, (uint32_t)C.n), k = (int)rng_below(&r, (uint32_t)C.n);
    tt M = (t & 1) ? FULLTT : rng_next(&r) | rng_next(&r);
    tt T = lop3_eval(C.val[i], C.val[j], C.val[k], (uint8_t)rng_next(&r));
    Ref e = find_existing(&C, T, M);
    Fit fits[4];
    int nf = find_lut(&C, T, M, &r, 4, (int)rng_below(&r, 3), fits, NULL);
    CHECK(!is_fail(e) || nf > 0, "find_lut planted");
    for (int q = 0; q < nf; q++) {
      tt v = lop3_eval(C.val[fits[q].a], C.val[fits[q].b], C.val[fits[q].c], fits[q].imm);
      CHECK(((v ^ T) & M) == 0, "find_lut fit verifies");
    }
  }
  /* find_two on planted two-gate functions */
  int two_found = 0;
  for (int t = 0; t < 200; t++) {
    Circ C;
    random_circ(&C, &r, 8);
    int n = C.n;
    int x = (int)rng_below(&r, (uint32_t)n), y = (int)rng_below(&r, (uint32_t)n), z = (int)rng_below(&r, (uint32_t)n);
    int u = (int)rng_below(&r, (uint32_t)n), w = (int)rng_below(&r, (uint32_t)n);
    tt X = lop3_eval(C.val[x], C.val[y], C.val[z], (uint8_t)rng_next(&r));
    tt T = lop3_eval(C.val[u], C.val[w], X, (uint8_t)rng_next(&r));
    tt M = (t & 1) ? FULLTT : rng_next(&r) | rng_next(&r);
    Two two;
    int ok = find_two(&C, T, M, &r, INT64_MAX, DC_SIMPLIFY, &two);
    if (!ok) {
      CHECK(!is_fail(find_existing(&C, T, M)) || find_lut(&C, T, M, NULL, 1, 0, NULL, NULL), "find_two planted");
      continue;
    }
    two_found++;
    Circ D = C;
    Ref l1 = circ_add(&D, mkref(two.l1.a, 0), mkref(two.l1.b, 0), mkref(two.l1.c, 0), two.l1.imm, 1000);
    Ref l2 = circ_add(&D, mkref(two.u, 0), mkref(two.w, 0), l1, two.imm2, 1000);
    CHECK(!is_fail(l2) && l2.node >= 0, "find_two add");
    if (!is_fail(l2) && l2.node >= 0)
      CHECK((((D.val[l2.node] ^ (l2.neg ? FULLTT : 0)) ^ T) & M) == 0, "find_two verifies");
  }
  CHECK(two_found > 50, "find_two found only %d", two_found);
  /* circ_add folding (polarities and constants) */
  for (int t = 0; t < 3000; t++) {
    Circ C;
    random_circ(&C, &r, 6);
    Ref rf[3];
    tt v[3];
    for (int s = 0; s < 3; s++) {
      int kind = (int)rng_below(&r, 6);
      if (kind == 0) { rf[s] = CONSTREF(0); v[s] = 0; }
      else if (kind == 1) { rf[s] = CONSTREF(1); v[s] = FULLTT; }
      else {
        int nd = (int)rng_below(&r, (uint32_t)C.n), ng = (int)rng_below(&r, 2);
        rf[s] = mkref(nd, ng);
        v[s] = C.val[nd] ^ (ng ? FULLTT : 0);
      }
    }
    uint8_t imm = (uint8_t)rng_next(&r);
    tt want = lop3_eval(v[0], v[1], v[2], imm);
    Ref o = circ_add(&C, rf[0], rf[1], rf[2], imm, 1000);
    CHECK(!is_fail(o), "circ_add fail");
    tt got = o.node == REF_C0 ? 0 : o.node == REF_C1 ? FULLTT : C.val[o.node];
    if (o.node >= 0 && o.neg) got = ~got;
    CHECK(got == want, "circ_add folding");
    CHECK(circ_self_verify(&C, (tt[4]){ 0, 0, 0, 0 }) == 0, "self_verify must reject unset outputs");
  }
  /* polarity flip keeps every consumer's value; set_output; compact preserves outputs */
  for (int t = 0; t < 2000; t++) {
    Circ C;
    random_circ(&C, &r, 20);
    tt before[MAXN];
    memcpy(before, C.val, sizeof before);
    int node = NIN + (int)rng_below(&r, (uint32_t)(C.n - NIN));
    circ_flip_node(&C, node);
    tt sim[MAXN];
    for (int i = 0; i < C.n; i++)
      sim[i] = i < NIN ? INPUT[i] : lop3_eval(sim[C.a[i]], sim[C.b[i]], sim[C.c[i]], C.imm[i]);
    for (int i = 0; i < C.n; i++)
      CHECK(sim[i] == (i == node ? ~before[i] : before[i]) && sim[i] == C.val[i], "flip keeps values");
    tt T[4];
    for (int k = 0; k < 4; k++) {
      int nd = (int)rng_below(&r, (uint32_t)C.n), ng = (int)rng_below(&r, 2);
      T[k] = C.val[nd] ^ (ng ? FULLTT : 0);
      CHECK(circ_set_output(&C, k, mkref(nd, ng), T[k], 1000) == 0, "set_output");
    }
    CHECK(circ_self_verify(&C, T), "set_output values");
    int g = circ_gates(&C);
    circ_compact(&C);
    CHECK(circ_self_verify(&C, T), "compact preserves outputs");
    CHECK(C.n - NIN == g && circ_gates(&C) == g, "compact keeps exactly the live gates");
  }
  /* builder on random targets */
  {
    Opt o;
    opt_defaults(&o);
    o.max_gates = 120;
    Ctx x = { &o, &r, 0 };
    for (int t = 0; t < 40; t++) {
      Circ C;
      circ_init(&C);
      tt T[4];
      int ok = 1;
      for (int k = 0; k < 4; k++) {
        T[k] = rng_next(&r);
        Ref rf = build(&x, &C, T[k], FULLTT, 0, 0);
        CHECK(!is_fail(rf), "build random");
        if (is_fail(rf) || circ_set_output(&C, k, rf, T[k], o.max_gates) != 0) { ok = 0; break; }
        circ_compact(&C);
      }
      if (ok) CHECK(circ_self_verify(&C, T), "build verifies");
      /* masked build */
      Circ D;
      circ_init(&D);
      tt M = rng_next(&r) | rng_next(&r), U = rng_next(&r);
      Ref rf = build(&x, &D, U, M, 0, 0);
      CHECK(!is_fail(rf), "masked build");
      if (!is_fail(rf)) {
        tt v = rf.node == REF_C0 ? 0 : rf.node == REF_C1 ? FULLTT : D.val[rf.node] ^ (rf.neg ? FULLTT : 0);
        CHECK(((v ^ U) & M) == 0, "masked build value");
      }
    }
  }
  if (fails) { fprintf(stderr, "selftest: %d failures\n", fails); return 1; }
  printf("selftest ok\n");
  return 0;
}

/* ---------------------------------------------------------------- bench */

static int bench(double seconds) {
  Rng r;
  rng_seed(&r, 99);
  Circ C;
  random_circ(&C, &r, 24);
  uint64_t c0 = g_checks;
  double t0 = now_s(), t;
  long calls = 0;
  do {
    for (int i = 0; i < 64; i++) {
      tt T = rng_next(&r);
      find_lut(&C, T, FULLTT, NULL, 1, DC_ZERO, NULL, NULL);
      calls++;
    }
    t = now_s() - t0;
  } while (t < seconds);
  double cps = (g_checks - c0) / t;
  printf("{\"bench\":\"lut3\",\"pool\":%d,\"calls\":%ld,\"checks\":%llu,\"seconds\":%.2f,\"checks_per_s\":%.0f}\n",
         C.n, calls, (unsigned long long)(g_checks - c0), t, cps);
  Opt o;
  opt_defaults(&o);
  o.max_gates = 120;
  Ctx x = { &o, &r, 0 };
  long circs = 0, fails_b = 0;
  t0 = now_s();
  do {
    Circ D;
    circ_init(&D);
    int ok = 1;
    for (int k = 0; k < 4 && ok; k++) {
      tt T = rng_next(&r);
      Ref rf = build(&x, &D, T, FULLTT, 0, 0);
      ok = !is_fail(rf) && circ_set_output(&D, k, rf, T, o.max_gates) == 0;
      if (ok) circ_compact(&D);
    }
    circs++;
    fails_b += !ok;
    t = now_s() - t0;
  } while (t < seconds);
  printf("{\"bench\":\"build\",\"circuits\":%ld,\"fails\":%ld,\"seconds\":%.2f,\"circuits_per_s\":%.1f,\"outputs_per_s\":%.1f}\n",
         circs, fails_b, t, circs / t, 4 * circs / t);
  return 0;
}

/* ---------------------------------------------------------------- synth */

int main(int argc, char **argv) {
  extern int use_cpu_clock;
  tt_init();
  if (argc < 2) return usage();
  const char *cmd = argv[1];
  if (!strcmp(cmd, "selftest")) return selftest();
  if (!strcmp(cmd, "inputs")) {
    for (int i = 0; i < NIN; i++) printf("%016llx\n", (unsigned long long)INPUT[i]);
    return 0;
  }
  if (!strcmp(cmd, "bench")) {
    double s = 3;
    for (int i = 2; i + 1 < argc; i += 2)
      if (!strcmp(argv[i], "--seconds")) s = atof(argv[i + 1]);
    return bench(s);
  }
  if (strcmp(cmd, "synth")) return usage();

  Opt o;
  opt_defaults(&o);
  tt T[4];
  int have_t = 0, box = 0, stats_time = 0;
  uint64_t seed = 1;
  long iters = -1;
  double seconds = 0;
  const char *out = NULL, *init = NULL;
  int probe_mask = 0;
  const char *bank_path = NULL;
  for (int i = 2; i < argc; i++) {
    const char *a = argv[i];
#define ARG (i + 1 < argc ? argv[++i] : (exit(usage()), ""))
    if (!strcmp(a, "--targets")) {
      if (i + 4 >= argc) return usage();
      for (int k = 0; k < 4; k++) T[k] = strtoull(argv[++i], NULL, 16);
      have_t = 1;
    }
    else if (!strcmp(a, "--box")) box = atoi(ARG);
    else if (!strcmp(a, "--seed")) seed = strtoull(ARG, NULL, 10);
    else if (!strcmp(a, "--cpu-seconds")) { seconds = atof(ARG); use_cpu_clock = 1; }
    else if (!strcmp(a, "--seconds")) seconds = atof(ARG);
    else if (!strcmp(a, "--iters")) iters = atol(ARG);
    else if (!strcmp(a, "--beam")) o.beam = atoi(ARG);
    else if (!strcmp(a, "--R")) o.R = atoi(ARG);
    else if (!strcmp(a, "--out-branch")) o.out_branch = atoi(ARG);
    else if (!strcmp(a, "--temp")) o.temp = atof(ARG);
    else if (!strcmp(a, "--alpha")) o.alpha = atof(ARG);
    else if (!strcmp(a, "--beta")) o.beta = atof(ARG);
    else if (!strcmp(a, "--k-sel")) o.k_sel = atoi(ARG);
    else if (!strcmp(a, "--k-pair")) o.k_pair = atoi(ARG);
    else if (!strcmp(a, "--gate-depth")) o.gate_depth = atoi(ARG);
    else if (!strcmp(a, "--dc")) {
      const char *v = ARG;
      o.dc = !strcmp(v, "simplify") ? DC_SIMPLIFY : !strcmp(v, "random") ? DC_RANDOM : !strcmp(v, "zero") ? DC_ZERO : -1;
      if (o.dc < 0) return usage();
    }
    else if (!strcmp(a, "--unary-pol")) {
      const char *v = ARG;
      if (strcmp(v, "random") && strcmp(v, "all")) return usage();
      o.unary_all = !strcmp(v, "all");
    }
    else if (!strcmp(a, "--two-gate")) o.two_gate = atoi(ARG);
    else if (!strcmp(a, "--two-gate-max-n")) o.two_gate_max_n = atoi(ARG);
    else if (!strcmp(a, "--two-gate-budget")) o.two_gate_budget = atoll(ARG);
    else if (!strcmp(a, "--reach2-budget")) o.reach2_budget = atoll(ARG);
    else if (!strcmp(a, "--collect")) o.collect = atoi(ARG);
    else if (!strcmp(a, "--max-gates")) o.max_gates = atoi(ARG);
    else if (!strcmp(a, "--lns-from")) o.lns_from = atoi(ARG);
    else if (!strcmp(a, "--lns-iters")) o.lns_iters = atoi(ARG);
    else if (!strcmp(a, "--sa-t0")) o.sa_t0 = atof(ARG);
    else if (!strcmp(a, "--restart-after")) o.restart_after = atoi(ARG);
    else if (!strcmp(a, "--slack")) o.slack = atoi(ARG);
    else if (!strcmp(a, "--lns-tries")) o.lns_tries = atoi(ARG);
    else if (!strcmp(a, "--rollouts")) o.rollouts = atoi(ARG);
    else if (!strcmp(a, "--prefix-bank")) bank_path = ARG;
    else if (!strcmp(a, "--init")) init = ARG;
    else if (!strcmp(a, "--probe-drop")) probe_mask = atoi(ARG);
    else if (!strcmp(a, "--out")) out = ARG;
    else if (!strcmp(a, "--stats-time")) stats_time = 1;
    else { fprintf(stderr, "unknown option %s\n", a); return usage(); }
#undef ARG
  }
  if (!have_t || (iters < 0 && seconds <= 0)) return usage();
  if (o.k_sel > 32) o.k_sel = 32;
  if (o.k_pair > 32) o.k_pair = 32;
  if (o.max_gates > MAXN - NIN) o.max_gates = MAXN - NIN;
  if (iters >= 0 && !use_cpu_clock) seconds = 0; /* --iters alone is deterministic */
  else stats_time = 1;
  FILE *f = out ? fopen(out, "w") : stdout;
  if (!f) { perror(out); return 2; }
  Circ ci;
  if (init) {
    if (circ_load_text(&ci, init) != 0) { fprintf(stderr, "bad --init file %s\n", init); return 2; }
    tt Tv[4]; /* with --probe-drop, dropped outputs may compute anything */
    for (int k = 0; k < 4; k++) Tv[k] = (probe_mask >> k & 1) && ci.out[k] >= 0 && ci.out[k] < ci.n ? ci.val[ci.out[k]] : T[k];
    if (!circ_self_verify(&ci, Tv)) { fprintf(stderr, "--init circuit does not compute the targets\n"); return 2; }
    circ_compact(&ci);
  }
  if (probe_mask) {
    if (!init || iters < 0) return usage();
    int hist[MAXN] = { 0 };
    Circ b;
    int bg = probe_drop(&o, T, &ci, probe_mask, iters, seed, hist, &b);
    Circ base = ci;
    for (int k = 0; k < 4; k++) if (probe_mask >> k & 1) base.out[k] = -1;
    circ_compact(&base);
    printf("{\"start\":%d,\"kept\":%d,\"best\":%d,\"hist\":{", circ_gates(&ci), circ_gates(&base), bg);
    for (int g = 0, first = 1; g < MAXN; g++) if (hist[g]) { printf("%s\"%d\":%d", first ? "" : ",", g, hist[g]); first = 0; }
    printf("}}\n");
    return 0;
  }
  Circ *bank = NULL;
  if (bank_path) {
    if (init) return usage();
    FILE *bf = fopen(bank_path, "r");
    int count, gates;
    if (!bf || fscanf(bf, "%d %d", &count, &gates) != 2 || count < 1 || count > 4096 || gates < 1 || gates > 4) return usage();
    bank = calloc((size_t)count, sizeof(Circ));
    for (int j = 0; j < count; j++) {
      circ_init(&bank[j]); bank[j].prefix_id = j; bank[j].prefix_keep = gates;
      for (int g = 0; g < gates; g++) {
        int a, b, c, imm, n = bank[j].n;
        if (fscanf(bf, "%d %d %d %d", &a, &b, &c, &imm) != 4 || a < 0 || b < 0 || c < 0 || a >= n || b >= n || c >= n || imm < 0 || imm > 255) return usage();
        circ_append_raw(&bank[j], a, b, c, (uint8_t)imm);
      }
    }
    fclose(bf); o.prefix_bank = bank; o.prefix_count = count;
  }
  Emit E;
  emit_init(&E, f, box, seed, T, o.slack, stats_time);
  run_synth(&o, T, seed, &E, iters, seconds, init ? &ci : NULL);
  free(bank);
  if (out) fclose(f);
  return 0;
}
