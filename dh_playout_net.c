/* DoubleHearts: plays sampled deals to the end of the frame with a small policy network for all four seats.
 *
 * Used by dh_ai_v3.py, which also describes the network's inputs (`features`); test_dh_ai_v3.py compares the two.
 * dh_playout.c is the older version with a hand-written rule.
 *
 * A card is (suit * 13 + rank - 2) * 3 + times exposed, suits C D S H = 0..3; its face is that number / 3.
 * KD kind: 1 10C, 2 JD, 4 QS, 8 heart with a value, 16 hearts 2-4. UV value. BAN: may not be discarded in the first round.
 */
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#define SU(c) ((c) / 39)
#define AL(c) ((c) / 3)
#define EX(c) ((c) % 3)
#define RK(c) (AL(c) % 13 + 2)
#define MAX1 256 /* largest layers */
#define MAX2 128
/* Where each group of inputs starts. */
enum { I_HAND = 0, I_UNSEEN = 52, I_TABLE = 104, I_VOID = 156, I_WINNER = 168, I_PLAYS = 172, I_LED = 176, I_WON = 180,
       I_SCORE = 200, I_EXPOSED = 204, I_CARDS = 208, I_FIRST = 209, N_IN = 214 };
/* How a play is made; the output weights of a card depend on it. */
enum { LEAD = 0, WIN = 53, LOSE = 106, N_OUT = 159 };
static int KD[156], BAN[156];
static double UV[156];
void init(void) {
    for (int c = 0; c < 156; c++) {
        int s = SU(c), r = RK(c), e = EX(c);
        KD[c] = s == 0 && r == 10 ? 1 : s == 1 && r == 11 ? 2 : s == 2 && r == 12 ? 4 : s == 3 ? (r > 4 ? 8 : 16) : 0;
        BAN[c] = KD[c] == 2 || KD[c] == 4 || KD[c] == 8;
        int v = KD[c] == 1 ? 50 : KD[c] == 2 ? 100 : KD[c] == 4 ? -100 : KD[c] == 8 ? -(10 + (r >= 11 ? 10 * (r - 10) : 0)) : 0;
        UV[c] = v * (1 << e);
    }
}
/* The weights are stored by input, so that every loop adds a multiple of one row to a vector. */
typedef struct {
    int n1, n2;
    float a[N_IN][MAX1], a0[MAX1], b[MAX1][MAX2], b0[MAX2], card[N_OUT][MAX2 + 1], pair[N_OUT][MAX2 + 1];
} Net;
Net *net_new(int n1, int n2, const float *a, const float *a0, const float *b, const float *b0, const float *card, const float *pair) {
    if (n1 > MAX1 || n2 > MAX2)
        return NULL;
    Net *w = calloc(1, sizeof *w);
    if (!w)
        return NULL;
    w->n1 = n1;
    w->n2 = n2;
    memcpy(w->a0, a0, sizeof(float) * n1);
    memcpy(w->b0, b0, sizeof(float) * n2);
    for (int i = 0; i < n1; i++)
        for (int j = 0; j < N_IN; j++)
            w->a[j][i] = a[i * N_IN + j];
    for (int i = 0; i < n2; i++)
        for (int j = 0; j < n1; j++)
            w->b[j][i] = b[i * n1 + j];
    for (int i = 0; i < N_OUT; i++) {
        memcpy(w->card[i], card + i * (n2 + 1), sizeof(float) * (n2 + 1));
        memcpy(w->pair[i], pair + i * (n2 + 1), sizeof(float) * (n2 + 1));
    }
    return w;
}
void net_free(Net *w) { free(w); }
static inline void add(float *restrict y, const float *restrict x, float k, int n) {
    for (int i = 0; i < n; i++)
        y[i] += k * x[i];
}
/* y += sum of k[j] * rows[j]: four rows at a time, so that y is loaded and stored less often */
static inline void add_rows(float *restrict y, const float *const *rows, const float *k, int m, int n) {
    int j = 0;
    for (; j + 4 <= m; j += 4) {
        const float *restrict a = rows[j], *restrict b = rows[j + 1], *restrict c = rows[j + 2], *restrict d = rows[j + 3];
        float p = k[j], q = k[j + 1], r = k[j + 2], s = k[j + 3];
        for (int i = 0; i < n; i++)
            y[i] += p * a[i] + q * b[i] + r * c[i] + s * d[i];
    }
    for (; j < m; j++)
        add(y, rows[j], k[j], n);
}
static inline float dot(const float *restrict a, const float *restrict b, int n) {
    float s[8] = {0}, r = 0;
    int i = 0;
    for (; i + 8 <= n; i += 8)
        for (int j = 0; j < 8; j++)
            s[j] += a[i + j] * b[i + j];
    for (int j = 0; j < 8; j++)
        r += s[j];
    for (; i < n; i++)
        r += a[i] * b[i];
    return r;
}
typedef struct {
    int n, c[30];
} Hand;
typedef struct {
    int n, c[2];
} Play;
typedef struct {
    double exp, get, scale;
    int hearts, scored;
} Rules;
typedef struct {
    Hand h[4];
    int others[4], doublers[4], top_doubler[4], hearts[4], voids[4]; /* cards won; voids: bit per suit */
    double heart_sum[4], other_sum[4], pig_sum[4], doubler_sum[4];
    int pigs[4], sheep[4], heart_value[4], exposed[4];               /* exposed: QS, JD, 10C, hearts */
    float own[4][MAX1], all[MAX1]; /* first layer: each hand as own instead of unseen cards; all hands as unseen cards */
} State;
static int winner(const Play *t, int n, int leader) {
    int led = SU(t[0].c[0]), best = RK(t[0].c[0]), who = 0;
    if (t[0].n == 1) {
        for (int i = 1; i < n; i++)
            if (SU(t[i].c[0]) == led && RK(t[i].c[0]) > best) {
                best = RK(t[i].c[0]);
                who = i;
            }
        return (leader + who) & 3;
    }
    if (AL(t[0].c[0]) != AL(t[0].c[1]))
        return leader & 3;
    for (int i = 1, paired = 1; i < n; i++) {
        int a = t[i].c[0], b = t[i].c[1];
        if (SU(a) != led || SU(b) != led)
            continue;
        int hi = RK(a) > RK(b) ? RK(a) : RK(b), pair = RK(a) == RK(b);
        if ((hi > best && paired == pair) || (led != 1 && paired && !pair)) {
            best = hi;
            who = i;
            paired = pair;
        }
    }
    return (leader + who) & 3;
}
static void see_hands(State *s, const Net *w) {
    memset(s->own, 0, sizeof s->own);
    memset(s->all, 0, sizeof s->all);
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < s->h[i].n; j++) {
            int c = s->h[i].c[j], f = AL(c), k = KD[c], x = k == 4 ? 0 : k == 2 ? 1 : k == 1 ? 2 : k >= 8 ? 3 : -1;
            add(s->own[i], w->a[I_HAND + f], 1, w->n1);
            add(s->own[i], w->a[I_UNSEEN + f], -1, w->n1);
            add(s->all, w->a[I_UNSEEN + f], 1, w->n1);
            if (x >= 0 && EX(c) > s->exposed[x])
                s->exposed[x] = EX(c);
        }
}
static void remove_card(State *s, const Net *w, int seat, int c) {
    Hand *h = &s->h[seat];
    int i = 0, f = AL(c);
    while (h->c[i] != c)
        i++;
    memmove(h->c + i, h->c + i + 1, sizeof(int) * (h->n - i - 1));
    h->n--;
    add(s->own[seat], w->a[I_HAND + f], -1, w->n1);
    add(s->own[seat], w->a[I_UNSEEN + f], 1, w->n1);
    add(s->all, w->a[I_UNSEEN + f], -1, w->n1);
}
static _Thread_local struct {
    int on, n, c[600][2];
    float v[600];
} LIST; /* every play with its score, for network_scores */
/* The network's play for `seat`, from what this seat knows. */
#define USE(row, k) (rows[m] = (row), ks[m++] = (k))
static Play choose(const State *s, const Net *w, int seat, const Play *t, int nt, int leader, int first, const Rules *g, float *value) {
    float y[MAX1], z[MAX2 + 1], ks[MAX1];
    const float *rows[MAX1];
    int m = 0;
    int n1 = w->n1, n2 = w->n2, led = -1, top = 0;
    const Hand *h = &s->h[seat];
    for (int i = 0; i < n1; i++)
        y[i] = w->a0[i] + s->own[seat][i] + s->all[i];
    if (nt) {
        led = SU(t[0].c[0]);
        for (int i = 0; i < nt; i++)
            for (int j = 0; j < t[i].n; j++) {
                int c = t[i].c[j];
                USE(w->a[I_TABLE + AL(c)], 1);
                if (SU(c) == led && RK(c) > top)
                    top = RK(c);
            }
        USE(w->a[I_WINNER + ((winner(t, nt, leader) - seat) & 3)], 1);
        USE(w->a[I_LED + led], 1);
    }
    USE(w->a[I_PLAYS + nt], 1);
    for (int k = 1; k < 4; k++)
        for (int u = 0; u < 4; u++)
            if (s->voids[(seat + k) & 3] >> u & 1)
                USE(w->a[I_VOID + 4 * (k - 1) + u], 1);
    for (int k = 0; k < 4; k++) {
        int q = (seat + k) & 3, won = I_WON + 5 * k;
        if (s->pigs[q])
            USE(w->a[won], s->pigs[q]);
        if (s->sheep[q])
            USE(w->a[won + 1], s->sheep[q]);
        if (s->doublers[q])
            USE(w->a[won + 2], s->doublers[q]);
        if (s->hearts[q]) {
            USE(w->a[won + 3], s->hearts[q] > 10 ? 10 : s->hearts[q]); /* inputs are kept within +-10 */
            USE(w->a[won + 4], s->heart_value[q] / 100.f);
        }
        if (s->pigs[q] + s->sheep[q] + s->hearts[q]) {
            double v = -s->heart_value[q] * (double)(1 << s->exposed[3]) - 100. * s->pigs[q] * (1 << s->exposed[0]) +
                       100. * s->sheep[q] * (1 << s->exposed[1]);
            if (s->doublers[q])
                v *= 1 + g->exp * s->exposed[2] + g->get * s->doublers[q];
            v /= 100;
            USE(w->a[I_SCORE + k], v > 10 ? 10 : v < -10 ? -10 : v);
        }
        if (s->exposed[k])
            USE(w->a[I_EXPOSED + k], s->exposed[k]);
    }
    USE(w->a[I_CARDS], h->n / 26.f);
    if (first)
        USE(w->a[I_FIRST], 1);
    add_rows(y, rows, ks, m, n1);
    memcpy(z, w->b0, sizeof(float) * n2);
    m = 0;
    for (int i = 0; i < n1; i++)
        if (y[i] > 0) {
            rows[m] = w->b[i];
            ks[m++] = y[i];
        }
    add_rows(z, rows, ks, m, n2);
    for (int i = 0; i < n2; i++)
        if (z[i] < 0)
            z[i] = 0;
    z[n2++] = 1; /* constant */
    int count[52] = {0}, code[52], face[30], n = 0, follow = 0;
    for (int i = 0; i < h->n; i++) {
        int f = AL(h->c[i]);
        if (!count[f]++) {
            face[n++] = f;
            code[f] = h->c[i];
        }
        follow += nt && SU(h->c[i]) == led;
    }
    Play best = {1, {h->c[0], 0}};
    float bv = -1e30f;
#define CARD(m, f) dot(w->card[(m) + (f)], z, n2)
#define PAIR(m, f) (2 * CARD(m, f) + dot(w->pair[(m) + (f)], z, n2))
#define TRY(k, x, y, value_)                                                                                                       \
    do {                                                                                                                           \
        float v_ = (value_);                                                                                                       \
        if (LIST.on && LIST.n < 600) {                                                                                             \
            LIST.c[LIST.n][0] = code[x];                                                                                           \
            LIST.c[LIST.n][1] = (k) == 2 ? code[y] : -1;                                                                           \
            LIST.v[LIST.n++] = v_;                                                                                                 \
        }                                                                                                                          \
        if (v_ > bv) {                                                                                                             \
            bv = v_;                                                                                                               \
            best = (Play){k, {code[x], (k) == 2 ? code[y] : 0}};                                                                   \
        }                                                                                                                          \
    } while (0)
    if (!nt) {
        for (int i = 0; i < n; i++) {
            int f = face[i];
            TRY(1, f, f, CARD(LEAD, f));
            if (count[f] == 2)
                TRY(2, f, f, PAIR(LEAD, f));
        }
    } else if (t[0].n == 1) {
        int allowed = 0; /* first round: cards that may be discarded */
        if (!follow && first)
            for (int i = 0; i < n; i++)
                allowed += !BAN[code[face[i]]];
        for (int i = 0; i < n; i++) {
            int f = face[i];
            if (follow ? f / 13 != led : (allowed && BAN[code[f]]))
                continue;
            TRY(1, f, f, CARD(follow && f % 13 + 2 > top ? WIN : LOSE, f));
        }
    } else {
        float v[52];
        int owed = 0; /* a pair must be followed with a pair */
        for (int i = 0; i < n; i++) {
            v[face[i]] = CARD(LOSE, face[i]);
            owed |= follow >= 2 && face[i] / 13 == led && count[face[i]] == 2;
        }
        for (int i = 0; i < n; i++) {
            int f = face[i];
            if (owed) {
                if (f / 13 == led && count[f] == 2)
                    TRY(2, f, f, PAIR(f % 13 + 2 > top ? WIN : LOSE, f));
                continue;
            }
            for (int j = i; j < n; j++) {
                int e = face[j];
                if ((e == f && count[f] < 2) || (f / 13 == led) + (e / 13 == led) != (follow > 2 ? 2 : follow))
                    continue;
                int banned = first && ((f / 13 != led && BAN[code[f]]) || (e / 13 != led && BAN[code[e]]));
                TRY(2, f, e, v[f] + v[e] + (e == f ? dot(w->pair[LOSE + f], z, n2) : 0) - (banned ? 1e6f : 0));
            }
        }
    }
    if (value)
        *value = bv;
    return best;
}
static void put(State *s, const Net *w, int seat, Play p, Play *t, int *nt) {
    int led = SU((*nt ? t[0] : p).c[0]);
    for (int j = 0; j < p.n; j++) {
        remove_card(s, w, seat, p.c[j]);
        if (SU(p.c[j]) != led)
            s->voids[seat] |= 1 << led;
    }
    t[(*nt)++] = p;
}
static void take(State *s, const Play *t, int who, const Rules *g) {
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < t[i].n; j++) {
            int c = t[i].c[j], k = KD[c];
            double v = UV[c] * g->scale;
            if (!k)
                continue;
            if (k == 1) {
                s->doublers[who]++;
                s->doubler_sum[who] += v;
                if (EX(c) > s->top_doubler[who])
                    s->top_doubler[who] = EX(c);
                continue;
            }
            s->others[who]++;
            if (k >= 8) {
                s->hearts[who]++;
                s->heart_sum[who] += v;
                if (k == 8)
                    s->heart_value[who] += 10 + (RK(c) >= 11 ? 10 * (RK(c) - 10) : 0);
            } else {
                s->other_sum[who] += v;
                if (k == 2)
                    s->sheep[who]++;
                else {
                    s->pigs[who]++;
                    s->pig_sum[who] += v;
                }
            }
        }
}
static void results(const State *s, const Rules *g, double *o) {
    for (int i = 0; i < 4; i++) {
        if (!s->others[i]) {
            o[i] = s->doubler_sum[i];
            continue;
        }
        int all = s->hearts[i] == g->hearts;
        double hearts = all ? -s->heart_sum[i] : s->heart_sum[i], other = s->other_sum[i];
        if (all && s->others[i] + s->doublers[i] == g->scored)
            other -= 2 * s->pig_sum[i];
        o[i] = (hearts + other) * (s->doublers[i] ? 1 + s->top_doubler[i] * g->exp + s->doublers[i] * g->get : 1.0);
    }
}
/* counts 9 x 4: others, doublers, top exposure of a doubler, hearts, voids, pigs, sheep, plain heart value, exposed;
 * sums 4 x 4: hearts, others, pigs, doublers; hands 4 x 30 cards, filled up with -1 */
static void start(State *s, const Net *w, const int *hands, const int *counts, const double *sums) {
    memset(s, 0, offsetof(State, own));
    int *to[9] = {s->others, s->doublers, s->top_doubler, s->hearts, s->voids, s->pigs, s->sheep, s->heart_value, s->exposed};
    for (int i = 0; i < 9; i++)
        memcpy(to[i], counts + 4 * i, 4 * sizeof(int));
    memcpy(s->heart_sum, sums, 4 * sizeof(double));
    memcpy(s->other_sum, sums + 4, 4 * sizeof(double));
    memcpy(s->pig_sum, sums + 8, 4 * sizeof(double));
    memcpy(s->doubler_sum, sums + 12, 4 * sizeof(double));
    for (int i = 0; i < 4; i++)
        for (const int *q = hands + 30 * i; s->h[i].n < 30 && q[s->h[i].n] >= 0; s->h[i].n++)
            s->h[i].c[s->h[i].n] = q[s->h[i].n];
    see_hands(s, w);
}
static int read_trick(Play *t, const int *trick, int n) {
    for (int i = 0; i < n; i++)
        t[i] = (Play){trick[2 * i + 1] >= 0 ? 2 : 1, {trick[2 * i], trick[2 * i + 1]}};
    return n;
}
/* Seat `actor` makes `play`, then the network plays each of the `deals` to the end.
 * out: a seat's points minus a sixth of the others' for `seat`, + 45 for breaking up somebody's collection of all hearts (`block`). */
void rollouts(const Net *w, int deals, const int *hands, const int *counts, const double *sums, const double *rules, int actor, int seat,
              int leader0, int first, int n0, const int *trick, const int *play, int block, double *out) {
    Rules g = {rules[0], rules[1], rules[2], (int)rules[3], (int)rules[4]};
    State s;
    for (int d = 0; d < deals; d++) {
        start(&s, w, hands + 120 * d, counts, sums);
        int before = s.hearts[seat], leader = leader0, fr = first, cur = actor;
        Play t[4], p;
        int nt = read_trick(t, trick, n0);
        read_trick(&p, play, 1);
        put(&s, w, cur, p, t, &nt);
        for (;;) {
            while (nt < 4) {
                cur = (cur + 1) & 3;
                put(&s, w, cur, choose(&s, w, cur, t, nt, leader, fr, &g, 0), t, &nt);
            }
            cur = leader = winner(t, 4, leader);
            take(&s, t, leader, &g);
            if (!s.h[leader].n)
                break;
            nt = fr = 0;
            put(&s, w, cur, choose(&s, w, cur, t, 0, leader, 0, &g, 0), t, &nt);
        }
        double o[4];
        results(&s, &g, o);
        out[d] = o[seat] - (o[0] + o[1] + o[2] + o[3] - o[seat]) / 6.0 + (block && s.hearts[seat] && !before ? 45.0 : 0.0);
    }
}
/* The network's own play for `seat`; returns its score. */
float network_play(const Net *w, const int *hands, const int *counts, const double *rules, int seat, int leader, int first, int n0,
                   const int *trick, int *out) {
    Rules g = {rules[0], rules[1], rules[2], (int)rules[3], (int)rules[4]};
    double sums[16] = {0};
    State s;
    Play t[4];
    float v;
    start(&s, w, hands, counts, sums);
    Play p = choose(&s, w, seat, t, read_trick(t, trick, n0), leader, first, &g, &v);
    out[0] = p.c[0];
    out[1] = p.n == 2 ? p.c[1] : -1;
    return v;
}
/* The network's score of every play of `seat`: two cards each (-1: no second card). Returns how many plays there are. */
int network_scores(const Net *w, const int *hands, const int *counts, const double *rules, int seat, int leader, int first, int n0,
                   const int *trick, int *cards, float *scores) {
    int out[2];
    LIST.on = 1;
    LIST.n = 0;
    network_play(w, hands, counts, rules, seat, leader, first, n0, trick, out);
    LIST.on = 0;
    memcpy(cards, LIST.c, 2 * sizeof(int) * LIST.n);
    memcpy(scores, LIST.v, sizeof(float) * LIST.n);
    return LIST.n;
}
