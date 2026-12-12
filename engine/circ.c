/*
 * Copyright (c) 2026 hackingotter
 * SPDX-License-Identifier: MIT
 */

#include "circ.h"
#include <stdlib.h>
#include <string.h>

tt INPUT[NIN];
static uint64_t g_ver = 1;

void tt_init(void) {
  for (int i = 0; i < NIN; i++) {
    tt m = 0;
    for (int x = 0; x < 64; x++)
      if ((x >> (5 - i)) & 1) m |= (tt)1 << x;
    INPUT[i] = m;
  }
}

void circ_touch(Circ *C) { C->ver = ++g_ver; }

void circ_init(Circ *C) {
  memset(C, 0, sizeof *C);
  C->prefix_id = -1;
  C->n = NIN;
  for (int i = 0; i < NIN; i++) {
    C->val[i] = INPUT[i];
    C->a[i] = C->b[i] = C->c[i] = (uint8_t)i;
    C->imm[i] = 0xF0;
  }
  for (int k = 0; k < 4; k++) C->out[k] = -1;
  circ_touch(C);
}

int circ_append_raw(Circ *C, int a, int b, int c, uint8_t imm) {
  if (C->n >= MAXN) return -1;
  int n = C->n++;
  C->a[n] = (uint8_t)a; C->b[n] = (uint8_t)b; C->c[n] = (uint8_t)c; C->imm[n] = imm;
  C->val[n] = lop3_eval(C->val[a], C->val[b], C->val[c], imm);
  int d = C->depth[a];
  if (C->depth[b] > d) d = C->depth[b];
  if (C->depth[c] > d) d = C->depth[c];
  C->depth[n] = (uint8_t)(d + 1);
  circ_touch(C);
  return n;
}

Ref circ_add(Circ *C, Ref x, Ref y, Ref z, uint8_t imm, int max_gates) {
  Ref r[3] = { x, y, z };
  for (int s = 0; s < 3; s++)
    if (is_fail(r[s])) return FAILREF;
  for (int s = 0; s < 3; s++) {
    if (r[s].node < 0) {
      imm = fix_operand(imm, s, (r[s].node == REF_C1) ^ r[s].neg);
      r[s] = mkref(REF_C0, 0);
    } else if (r[s].neg) {
      imm = flip_operand(imm, s);
      r[s].neg = 0;
    }
  }
  tt v[3];
  for (int s = 0; s < 3; s++) v[s] = r[s].node >= 0 ? C->val[r[s].node] : 0;
  tt val = lop3_eval(v[0], v[1], v[2], imm);
  if (val == 0) return CONSTREF(0);
  if (val == FULLTT) return CONSTREF(1);
  for (int i = 0; i < C->n; i++) {
    if (C->val[i] == val) return mkref(i, 0);
    if (C->val[i] == ~val) return mkref(i, 1);
  }
  if (C->n >= MAXN || C->n - NIN >= max_gates) return FAILREF;
  int sup = lop3_support(imm), first = -1;
  for (int s = 0; s < 3; s++)
    if (sup >> s & 1) { first = r[s].node; break; }
  if (first < 0) return FAILREF; /* unreachable: non-constant value */
  for (int s = 0; s < 3; s++)
    if (!(sup >> s & 1)) r[s].node = (int16_t)first;
  for (int s = 0; s < 3; s++)
    if (r[s].node < 0) return FAILREF; /* unreachable: const slots are independent */
  return mkref(circ_append_raw(C, r[0].node, r[1].node, r[2].node, imm), 0);
}

void circ_flip_node(Circ *C, int node) {
  C->val[node] = ~C->val[node];
  C->imm[node] ^= 0xFF;
  for (int i = node + 1; i < C->n; i++) {
    if (C->a[i] == node) C->imm[i] = flip_operand(C->imm[i], 0);
    if (C->b[i] == node) C->imm[i] = flip_operand(C->imm[i], 1);
    if (C->c[i] == node) C->imm[i] = flip_operand(C->imm[i], 2);
  }
  circ_touch(C);
}

int circ_set_output(Circ *C, int k, Ref r, tt target, int max_gates) {
  if (is_fail(r)) return -1;
  int budget_ok = C->n < MAXN && C->n - NIN < max_gates;
  if (r.node < 0) {
    if (!budget_ok) return -1;
    int v = (r.node == REF_C1) ^ r.neg;
    C->out[k] = (int16_t)circ_append_raw(C, 0, 0, 0, v ? 0xFF : 0x00);
    return C->val[C->out[k]] == target ? 0 : -1;
  }
  int node = r.node;
  if ((C->val[node] ^ (r.neg ? FULLTT : 0)) != target) return -1;
  if (r.neg) {
    int shared = node < NIN;
    for (int j = 0; j < 4; j++)
      if (j != k && C->out[j] == node) shared = 1;
    if (!shared) {
      circ_flip_node(C, node);
    } else {
      if (!budget_ok) return -1;
      node = circ_append_raw(C, node, node, node, 0x0F);
    }
  }
  C->out[k] = (int16_t)node;
  circ_touch(C);
  return 0;
}

int circ_live_mark(const Circ *C, uint8_t *live) {
  memset(live, 0, MAXN);
  for (int k = 0; k < 4; k++)
    if (C->out[k] >= 0) live[C->out[k]] = 1;
  int cnt = 0;
  for (int i = C->n - 1; i >= NIN; i--) {
    if (!live[i]) continue;
    cnt++;
    live[C->a[i]] = live[C->b[i]] = live[C->c[i]] = 1;
  }
  return cnt;
}

int circ_gates(const Circ *C) {
  uint8_t live[MAXN];
  return circ_live_mark(C, live);
}

void circ_compact_keep(Circ *C, int prefix) {
  uint8_t live[MAXN];
  int16_t map[MAXN];
  circ_live_mark(C, live);
  for (int i = NIN; i < NIN + prefix && i < C->n; i++) live[i] = 1;
  int m = NIN;
  for (int i = 0; i < NIN; i++) map[i] = (int16_t)i;
  for (int i = NIN; i < C->n; i++) {
    if (!live[i]) { map[i] = -1; continue; }
    C->a[m] = (uint8_t)map[C->a[i]]; C->b[m] = (uint8_t)map[C->b[i]]; C->c[m] = (uint8_t)map[C->c[i]];
    C->imm[m] = C->imm[i]; C->val[m] = C->val[i];
    int d = C->depth[C->a[m]];
    if (C->depth[C->b[m]] > d) d = C->depth[C->b[m]];
    if (C->depth[C->c[m]] > d) d = C->depth[C->c[m]];
    C->depth[m] = (uint8_t)(d + 1);
    map[i] = (int16_t)m++;
  }
  C->n = m;
  for (int k = 0; k < 4; k++)
    if (C->out[k] >= 0) C->out[k] = map[C->out[k]];
  circ_touch(C);
}

void circ_compact(Circ *C) { circ_compact_keep(C, 0); }

/* Distinct node ids the gate really depends on (Circuit.effective_operands). */
int circ_eff_ops(const Circ *C, int node, int *ops) {
  int sup = lop3_support(C->imm[node]), k = 0;
  int r[3] = { C->a[node], C->b[node], C->c[node] };
  for (int s = 0; s < 3; s++) {
    if (!(sup >> s & 1)) continue;
    int dup = 0;
    for (int j = 0; j < k; j++) dup |= ops[j] == r[s];
    if (!dup) ops[k++] = r[s];
  }
  return k;
}

/* Same semantics as Circuit.fusable_outputs()[k]. */
int circ_fusable(const Circ *C, int k) {
  int o = C->out[k];
  if (o < NIN) return 0;
  for (int j = 0; j < 4; j++)
    if (j != k && C->out[j] == o) return 0;
  uint8_t live[MAXN];
  circ_live_mark(C, live);
  for (int i = NIN; i < C->n; i++)
    if (live[i] && (C->a[i] == o || C->b[i] == o || C->c[i] == o)) return 0;
  int ops[3];
  return circ_eff_ops(C, o, ops) <= 2;
}

int circ_fusable_count(const Circ *C) {
  int f = 0;
  for (int k = 0; k < 4; k++) f += circ_fusable(C, k);
  return f;
}

int circ_depth(const Circ *C) {
  uint8_t d[MAXN] = { 0 };
  for (int i = NIN; i < C->n; i++) {
    int m = d[C->a[i]];
    if (d[C->b[i]] > m) m = d[C->b[i]];
    if (d[C->c[i]] > m) m = d[C->c[i]];
    d[i] = (uint8_t)(m + 1);
  }
  int best = 0;
  for (int k = 0; k < 4; k++)
    if (C->out[k] >= 0 && d[C->out[k]] > best) best = d[C->out[k]];
  return best;
}

static int cmp_tt(const void *x, const void *y) {
  tt a = *(const tt *)x, b = *(const tt *)y;
  return a < b ? -1 : a > b;
}

uint64_t circ_sig(const Circ *C) {
  uint8_t live[MAXN];
  tt v[MAXN];
  int m = 0;
  circ_live_mark(C, live);
  for (int i = NIN; i < C->n; i++)
    if (live[i]) v[m++] = canon(C->val[i]);
  qsort(v, (size_t)m, sizeof(tt), cmp_tt);
  uint64_t h = 0xcbf29ce484222325ULL;
  for (int i = 0; i < m; i++)
    for (int byte = 0; byte < 8; byte++) {
      h ^= (v[i] >> (8 * byte)) & 0xFF;
      h *= 0x100000001b3ULL;
    }
  return h;
}

/* Re-simulate from the gate list only; checks topology, stored values and outputs. */
int circ_self_verify(const Circ *C, const tt targets[4]) {
  tt sim[MAXN];
  if (C->n < NIN || C->n > MAXN) return 0;
  for (int i = 0; i < NIN; i++) sim[i] = INPUT[i];
  for (int i = NIN; i < C->n; i++) {
    if (C->a[i] >= i || C->b[i] >= i || C->c[i] >= i) return 0;
    sim[i] = lop3_eval(sim[C->a[i]], sim[C->b[i]], sim[C->c[i]], C->imm[i]);
    if (sim[i] != C->val[i]) return 0;
  }
  for (int k = 0; k < 4; k++) {
    if (C->out[k] < 0 || C->out[k] >= C->n) return 0;
    if (sim[C->out[k]] != targets[k]) return 0;
  }
  return 1;
}

void circ_json(const Circ *C, FILE *f) {
  fputs("{\"nodes\":[", f);
  for (int i = NIN; i < C->n; i++)
    fprintf(f, "%s[%d,%d,%d,%d]", i > NIN ? "," : "", C->a[i], C->b[i], C->c[i], C->imm[i]);
  fputs("],\"outputs\":[", f);
  for (int k = 0; k < 4; k++) {
    if (C->out[k] < 0) fprintf(f, "%snull", k ? "," : "");
    else fprintf(f, "%s%d", k ? "," : "", C->out[k]);
  }
  fputs("]}", f);
}

/* Text format: line 1 "outputs o0 o1 o2 o3", then one "a b c imm" line per gate
 * (imm decimal or 0x-hex). Node ids follow the Circuit convention. */
int circ_load_text(Circ *C, const char *path) {
  FILE *f = fopen(path, "r");
  if (!f) return -1;
  char line[256];
  int outs[4], ok = 0;
  circ_init(C);
  if (fgets(line, sizeof line, f) &&
      sscanf(line, " outputs %d %d %d %d", &outs[0], &outs[1], &outs[2], &outs[3]) == 4) {
    ok = 1;
    while (fgets(line, sizeof line, f)) {
      char *p = line, *e;
      long v[4];
      int cnt = 0;
      for (; cnt < 4; cnt++) {
        v[cnt] = strtol(p, &e, 0);
        if (e == p) break;
        p = e;
      }
      if (cnt == 0) continue;
      if (cnt != 4 || v[3] < 0 || v[3] > 255) { ok = 0; break; }
      int n = C->n;
      if (v[0] < 0 || v[0] >= n || v[1] < 0 || v[1] >= n || v[2] < 0 || v[2] >= n) { ok = 0; break; }
      if (circ_append_raw(C, (int)v[0], (int)v[1], (int)v[2], (uint8_t)v[3]) < 0) { ok = 0; break; }
    }
    for (int k = 0; ok && k < 4; k++) {
      if (outs[k] < 0 || outs[k] >= C->n) ok = 0;
      else C->out[k] = (int16_t)outs[k];
    }
  }
  fclose(f);
  return ok ? 0 : -1;
}
