/*
 * Copyright (c) 2026 hackingotter
 * SPDX-License-Identifier: MIT
 */

/* Regressions for the Table 6 first-output splits in S2 and S8. Include the
 * implementation to test the same masked closure used by the CLI. */
#include <assert.h>
#define main bsl64_cli
#include "bsl64/main.c"
#undef main

static void check_output(Circ *c, Ref result, tt target, int gates) {
  assert(!is_fail(result));
  assert(ref_value(c, result) == target);
  assert(circ_set_output(c, 0, result, target, MAX_GATES) == 0);
  circ_compact(c);
  assert(circ_gates(c) <= gates);
}

static void check_s2(tt target, Rng *rng) {
  Circ c;
  circ_init(&c);
  int b = circ_append_raw(&c, 4, 3, 0, 0x69); /* t0 */
  int a = circ_append_raw(&c, 5, 2, 1, 0xc1); /* t1 */
  assert(popc(c.val[a]) == 24);
  assert(((target ^ c.val[b]) & c.val[a]) == 0);
  Split pairs[SPLITS];
  assert(split_pairs(&c, target, FULLTT, 28, 0, rng, pairs) == 0);
  int n = split_pairs(&c, target, FULLTT, 24, 0, rng, pairs);
  int found = 0;
  for (int i = 0; i < n; i++)
    found |= pairs[i].a == a && pairs[i].b == b && pairs[i].flip_a && !pairs[i].flip_b;
  assert(found);
  Split split = {a, b, 1, 0};
  Ref result = finish_split(&c, target, FULLTT, split, rng, 3);
  check_output(&c, result, target, 6);

  /* Synthesize a selector from mismatches of the one-gate b. */
  circ_init(&c);
  b = circ_append_raw(&c, 4, 3, 0, 0x69);
  assert(guided_a(&c, target, 24, mkref(b, 0), rng, &split));
  tt low = ~ref_value(&c, mkref(split.a, split.flip_a));
  assert(popc(low) >= 24 && ((target ^ c.val[b]) & low) == 0);
}

static void check_s8(tt target, Rng *rng) {
  Circ c;
  circ_init(&c);
  tt low = ~INPUT[0];
  assert(is_fail(close_mask(&c, target, low, rng, 2)));
  Ref b = close_mask(&c, target, low, rng, 3);
  assert(!is_fail(b) && c.n == NIN + 3);
  assert(((ref_value(&c, b) ^ target) & low) == 0);

  /* The published completion specifically reuses the three-gate b
   * prefix, whose full function can vary among cofactor matches. */
  circ_init(&c);
  circ_append_raw(&c, 4, 3, 2, 0x56); /* t0 */
  circ_append_raw(&c, 4, 1, 6, 0x1b); /* t1 */
  int published_b = circ_append_raw(&c, 5, 3, 7, 0x96); /* t2 */
  assert(((c.val[published_b] ^ target) & low) == 0);
  Split split = {0, published_b, 0, 0};
  Ref result = finish_split(&c, target, FULLTT, split, rng, 3);
  check_output(&c, result, target, 7);
}

static void check_from_inputs(tt target, int gates) {
  Beam base = {.count = 1}, beam;
  circ_init(&base.traces[0].circuit);
  int matched = 0;
  for (int seed = 0; seed < 4 && !matched; seed++) {
    Rng rng;
    rng_seed(&rng, (uint64_t)seed);
    grow_beam(&beam, &base, 0, target, 0, 12, &rng);
    for (int i = 0; i < beam.count; i++) {
      const Trace *trace = &beam.traces[i];
      assert(trace->circuit.val[trace->circuit.out[0]] == target);
      for (int j = 0; j < i; j++) assert(trace->signature != beam.traces[j].signature);
      matched |= trace->methods[0] == SELECTOR && circ_gates(&trace->circuit) <= gates;
    }
  }
  assert(matched);
}

int main(int argc, char **argv) {
  tt s2, s8;
  assert(argc == 3 && parse_uint(argv[1], 16, &s2) && parse_uint(argv[2], 16, &s8));
  tt_init();
  Rng rng;
  rng_seed(&rng, 0x64);
  check_s2(s2, &rng);
  check_s8(s8, &rng);
  check_from_inputs(s2, 6);
  check_from_inputs(s8, 7);
  return 0;
}
