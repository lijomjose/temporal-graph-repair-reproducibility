/* Independent oracle for Appendix A, Theorem 2 and the refined cap (Section 4.3).
 *
 * Written for the Stage 8 audit. It shares no code with the paper's Python implementation.
 *
 * Encoding (as experiments/2026-12-support/check_support.py): the unordered pairs (u,v), u<v, are
 * taken in lexicographic order; pair i is base-4 digit i of a code. Digit 0 = no assertion,
 * 1 = u before v, 2 = v before u, 3 = u equals v.
 *
 * Two oracles of feasibility are used:
 *   exhaustive mode: finite-rank semantics. A labelling is feasible iff some assignment of ranks
 *     0..n-1 to the n events satisfies it (n ranks always suffice). This uses no graph theory.
 *   list mode (larger graphs): union-find on equalities, then a topological sort of the strict
 *     arcs between classes; a strict arc inside a class is a contradiction.
 *
 * From feasibility of every subset it derives, by brute force:
 *   support   = union of the inclusion-minimal infeasible subsets (minimal conflicts);
 *   histogram = number of nonredundant repairs (complements of maximal feasible subsets) per size.
 * Separately it computes the paper's structural quantities with its own code: strongly connected
 * components of the expanded digraph (equalities as two arcs), vertex-biconnected blocks of the
 * internal assertions, active blocks (those holding a strict assertion), the active-block union and
 * the cycle-rank cap sum(m_B - n_B + 1). It checks:
 *   A: support == union of active blocks            (Appendix A)
 *   T: every nonredundant repair deletes <= cap      (Theorem 2)
 *
 * Usage:
 *   oracle exhaustive N [SAMPLE_EVERY [SAMPLE_FILE]]   all 4^(N(N-1)/2) labellings, N <= 6
 *       Check A on every labelling. Check T and write "code support maxdel hist" for every labelling
 *       when N <= 5, or for every SAMPLE_EVERY-th labelling (deterministic stride) when N = 6.
 *   oracle list                                        graphs on stdin, one per line:
 *       "n k u1 v1 t1 ... uk vk tk" (t = 0 strict u->v, 1 equality), k <= 22, n <= 16.
 *       Writes "support maxdel hist active_union cap" per graph.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

#define MAXN 16
#define MAXE 24

typedef struct { int u, v, eq; } Edge;   /* strict: u before v; eq: u = v */

/* ---------- structural side (the paper's quantities, reimplemented) ---------- */
static int disc[MAXN], low[MAXN], timer_; static int stk[MAXE], sp;
static int adjv[MAXN][MAXE], adje[MAXN][MAXE], deg[MAXN];
static uint32_t blocks[MAXE]; static int nblocks;
static int internal_[MAXE];

static void dfs(int u, int pe) {
    disc[u] = low[u] = ++timer_;
    for (int i = 0; i < deg[u]; i++) {
        int v = adjv[u][i], e = adje[u][i];
        if (e == pe) continue;
        if (!disc[v]) {
            stk[sp++] = e; dfs(v, e);
            if (low[v] < low[u]) low[u] = low[v];
            if (low[v] >= disc[u]) {          /* pop one block (a bridge gives a singleton) */
                uint32_t b = 0; int x;
                do { x = stk[--sp]; b |= 1u << x; } while (x != e);
                blocks[nblocks++] = b;
            }
        } else if (disc[v] < disc[u]) {
            stk[sp++] = e;
            if (disc[v] < low[u]) low[u] = disc[v];
        }
    }
}

/* returns union of active blocks; *cap = sum over active blocks of m_B - n_B + 1;
   *coarse = number of assertions internal to an SCC that holds an internal strict assertion */
static uint32_t structure(int n, int m, const Edge *e, int *cap, int *coarse) {
    uint32_t reach[MAXN];
    for (int u = 0; u < n; u++) reach[u] = 1u << u;
    for (int i = 0; i < m; i++) { reach[e[i].u] |= 1u << e[i].v; if (e[i].eq) reach[e[i].v] |= 1u << e[i].u; }
    for (int k = 0; k < n; k++) for (int u = 0; u < n; u++) if (reach[u] >> k & 1) reach[u] |= reach[k];
    int comp[MAXN];
    for (int u = 0; u < n; u++) { comp[u] = u; for (int v = 0; v < u; v++) if ((reach[u] >> v & 1) && (reach[v] >> u & 1)) { comp[u] = comp[v]; break; } }
    uint32_t hot = 0;  /* SCC representatives with an internal strict assertion */
    for (int u = 0; u < n; u++) deg[u] = 0;
    for (int i = 0; i < m; i++) {
        internal_[i] = comp[e[i].u] == comp[e[i].v];
        if (internal_[i]) {
            adjv[e[i].u][deg[e[i].u]] = e[i].v; adje[e[i].u][deg[e[i].u]++] = i;
            adjv[e[i].v][deg[e[i].v]] = e[i].u; adje[e[i].v][deg[e[i].v]++] = i;
            if (!e[i].eq) hot |= 1u << comp[e[i].u];
        }
    }
    *coarse = 0;
    for (int i = 0; i < m; i++) if (internal_[i] && (hot >> comp[e[i].u] & 1)) (*coarse)++;
    memset(disc, 0, sizeof disc); timer_ = 0; sp = 0; nblocks = 0;
    for (int u = 0; u < n; u++) if (!disc[u] && deg[u]) dfs(u, -1);
    uint32_t act = 0; *cap = 0;
    for (int b = 0; b < nblocks; b++) {
        int strict = 0, mb = 0; uint32_t vs = 0;
        for (int i = 0; i < m; i++) if (blocks[b] >> i & 1) { mb++; vs |= 1u << e[i].u | 1u << e[i].v; if (!e[i].eq) strict = 1; }
        if (strict) { act |= blocks[b]; *cap += mb - __builtin_popcount(vs) + 1; }
    }
    return act;
}

/* ---------- brute force over subsets, given feasibility of each subset ---------- */
static uint8_t *F;  /* F[s] = subset s feasible */

static void brute(int m, uint32_t *support, int *maxdel, long long *hist) {
    uint32_t S = 1u << m; *support = 0; *maxdel = -1;
    for (int d = 0; d <= m; d++) hist[d] = 0;
    for (uint32_t s = 0; s < S; s++) {
        if (F[s]) {
            int maximal = 1;
            for (int j = 0; j < m && maximal; j++) if (!(s >> j & 1) && F[s | 1u << j]) maximal = 0;
            if (maximal) { int d = m - __builtin_popcount(s); hist[d]++; if (d > *maxdel) *maxdel = d; }
        } else {
            int minimal = 1;
            for (int j = 0; j < m && minimal; j++) if ((s >> j & 1) && !F[s & ~(1u << j)]) minimal = 0;
            if (minimal) *support |= s;
        }
    }
}

static void print_hist(FILE *f, int m, const long long *hist) {
    int first = 1;
    for (int d = 0; d <= m; d++) if (hist[d]) { fprintf(f, "%s%d:%lld", first ? "" : ",", d, hist[d]); first = 0; }
}

/* ---------- list mode: union-find + topological sort ---------- */
static int uf[MAXN];
static int find_(int x) { while (uf[x] != x) x = uf[x] = uf[uf[x]]; return x; }
static int feasible_list(int n, int m, const Edge *e, uint32_t s) {
    for (int u = 0; u < n; u++) uf[u] = u;
    for (int i = 0; i < m; i++) if ((s >> i & 1) && e[i].eq) { int a = find_(e[i].u), b = find_(e[i].v); if (a != b) uf[a] = b; }
    int indeg[MAXN] = {0}; uint32_t out[MAXN] = {0};
    for (int i = 0; i < m; i++) if ((s >> i & 1) && !e[i].eq) {
        int a = find_(e[i].u), b = find_(e[i].v);
        if (a == b) return 0;
        if (!(out[a] >> b & 1)) { out[a] |= 1u << b; indeg[b]++; }
    }
    int q[MAXN], h = 0, t = 0, seen = 0, roots = 0;
    for (int u = 0; u < n; u++) if (find_(u) == u) { roots++; if (!indeg[u]) q[t++] = u; }
    while (h < t) { int a = q[h++]; seen++; for (int b = 0; b < n; b++) if ((out[a] >> b & 1) && !--indeg[b]) q[t++] = b; }
    return seen == roots;
}

static int list_mode(void) {
    int n, k; long long graphs = 0, badA = 0, badT = 0;
    F = malloc(1u << 22);
    while (scanf("%d %d", &n, &k) == 2) {
        if (n > MAXN || k > 22) { fprintf(stderr, "graph too large\n"); return 2; }
        Edge e[MAXE];
        for (int i = 0; i < k; i++) if (scanf("%d %d %d", &e[i].u, &e[i].v, &e[i].eq) != 3) return 2;
        for (uint32_t s = 0; s < (1u << k); s++) F[s] = feasible_list(n, k, e, s);
        uint32_t sup; int mx, cap, coarse; long long hist[MAXE + 1];
        brute(k, &sup, &mx, hist);
        uint32_t act = structure(n, k, e, &cap, &coarse);
        printf("%u %d ", sup, mx); print_hist(stdout, k, hist); printf(" %u %d\n", act, cap);
        graphs++; badA += sup != act; badT += mx > cap;
    }
    fprintf(stderr, "list: graphs %lld, Appendix-A mismatches %lld, Theorem-2 violations %lld\n", graphs, badA, badT);
    return (badA || badT) ? 1 : 0;
}

/* ---------- exhaustive mode: finite-rank truth table ---------- */
static int exhaustive(int n, long long every, const char *sample_path) {
    int m = n * (n - 1) / 2, pu[MAXE], pv[MAXE], i = 0;
    for (int u = 0; u < n; u++) for (int v = u + 1; v < n; v++) { pu[i] = u; pv[i] = v; i++; }
    uint64_t size = 1ull << (2 * m), p4[MAXE + 1];
    p4[0] = 1; for (int j = 1; j <= m; j++) p4[j] = p4[j - 1] * 4;
    uint8_t *feas = calloc(size, 1); uint16_t *mask = calloc(size, 2);
    if (!feas || !mask) { fprintf(stderr, "out of memory\n"); return 2; }
    /* ranks */
    int t[MAXN] = {0};
    for (;;) {
        uint64_t c = 0;
        for (int j = 0; j < m; j++) c += (uint64_t)(t[pu[j]] < t[pv[j]] ? 1 : t[pu[j]] > t[pv[j]] ? 2 : 3) * p4[j];
        feas[c] = 1;
        int a = 0; while (a < n && ++t[a] == n) t[a++] = 0;
        if (a == n) break;
    }
    /* feasible is closed downward: a labelling with digit j absent is feasible if any filled digit is */
    for (int j = 0; j < m; j++)
        for (uint64_t base = 0; base < size; base += p4[j + 1])
            for (uint64_t lo = 0; lo < p4[j]; lo++) {
                uint64_t c = base + lo;
                feas[c] |= feas[c + p4[j]] | feas[c + 2 * p4[j]] | feas[c + 3 * p4[j]];
            }
    /* minimal infeasible: infeasible, and dropping any present assertion makes it feasible */
    long long infeasible = 0, minimal = 0;
    for (uint64_t c = 0; c < size; c++) {
        if (feas[c]) continue;
        infeasible++;
        int ok = 1; uint16_t bits = 0;
        for (int j = 0; j < m && ok; j++) { int d = (int)(c >> (2 * j) & 3); if (d) { bits |= 1u << j; if (!feas[c - d * p4[j]]) ok = 0; } }
        if (ok) { mask[c] = bits; minimal++; }
    }
    /* support of c = OR of present-bit masks over minimal sub-labellings (digits 0 or equal to c's) */
    for (int j = 0; j < m; j++)
        for (uint64_t base = 0; base < size; base += p4[j + 1])
            for (uint64_t lo = 0; lo < p4[j]; lo++) {
                uint64_t c = base + lo; uint16_t z = mask[c];
                mask[c + p4[j]] |= z; mask[c + 2 * p4[j]] |= z; mask[c + 3 * p4[j]] |= z;
            }
    FILE *out = sample_path ? fopen(sample_path, "w") : NULL;
    F = malloc(1u << m);
    long long graphs = 0, mem = 0, extras = 0, badA = 0, sampled = 0, badT = 0, attained = 0;
    long long nrep = 0;
    for (uint64_t c = 0; c < size; c++) {
        Edge e[MAXE]; int k = 0, posn[MAXE];
        for (int j = 0; j < m; j++) {
            int d = (int)(c >> (2 * j) & 3); if (!d) continue;
            posn[k] = j;
            e[k].u = d == 2 ? pv[j] : pu[j]; e[k].v = d == 2 ? pu[j] : pv[j]; e[k].eq = d == 3; k++;
        }
        int cap, coarse; uint32_t act = structure(n, k, e, &cap, &coarse);
        uint32_t sup = 0; for (int x = 0; x < k; x++) if (mask[c] >> posn[x] & 1) sup |= 1u << x;
        graphs++; mem += __builtin_popcount(sup); extras += coarse > __builtin_popcount(sup);
        if (sup != act) { if (badA < 5) fprintf(stderr, "A mismatch code %llu\n", (unsigned long long)c); badA++; }
        if (n <= 5 || c % every == 0) {
            for (uint32_t s = 0; s < (1u << k); s++) {
                uint64_t sc = 0;
                for (int x = 0; x < k; x++) if (s >> x & 1) sc += ((c >> (2 * posn[x])) & 3) * p4[posn[x]];
                F[s] = feas[sc];
            }
            uint32_t sup2; int mx; long long hist[MAXE + 1];
            brute(k, &sup2, &mx, hist);
            if (sup2 != sup) { fprintf(stderr, "support disagreement at %llu\n", (unsigned long long)c); return 3; }
            sampled++; badT += mx > cap; attained += mx == cap;
            for (int d = 0; d <= k; d++) nrep += hist[d];
            if (out) { fprintf(out, "%llu %u %d ", (unsigned long long)c, sup, mx); print_hist(out, k, hist); fputc('\n', out); }
        }
    }
    if (out) fclose(out);
    printf("{\"n\": %d, \"graphs\": %lld, \"infeasible\": %lld, \"minimal_infeasible\": %lld, "
           "\"graphs_strictly_better_than_conflicting_scc\": %lld, \"support_memberships\": %lld, "
           "\"appendix_a_mismatches\": %lld, \"theorem2_graphs_checked\": %lld, \"nonredundant_repairs\": %lld, "
           "\"theorem2_violations\": %lld, \"cap_attained\": %lld}\n",
           n, graphs, infeasible, minimal, extras, mem, badA, sampled, nrep, badT, attained);
    return (badA || badT) ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc >= 3 && !strcmp(argv[1], "exhaustive")) {
        int n = atoi(argv[2]); if (n < 2 || n > 6) { fprintf(stderr, "N must be 2..6\n"); return 2; }
        long long every = argc >= 4 ? atoll(argv[3]) : 1; if (every < 1) every = 1;
        return exhaustive(n, every, argc >= 5 ? argv[4] : NULL);
    }
    if (argc == 2 && !strcmp(argv[1], "list")) return list_mode();
    fprintf(stderr, "usage: oracle exhaustive N [SAMPLE_EVERY [FILE]] | oracle list\n"); return 2;
}
