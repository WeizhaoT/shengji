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
/* The second part of a network that looks at every play by itself (dh_ai_v5.py): the sum of what is known about the play's cards, facts about
 * the table and the first part's outputs go through two more layers. Without it, a play's score is linear in the first part's outputs. */
#define MAX3 128
#define MAX4 64
enum { CARD_FACTS = 28, TABLE_FACTS = 61 };
typedef struct {
    int n3, n4;
    float how[3][MAX3], pair[MAX3], two[MAX3], card[CARD_FACTS][MAX3], taking[CARD_FACTS][MAX3], table[TABLE_FACTS][MAX3], state[MAX2][MAX3];
    float face[N_OUT][MAX3], c0[MAX3], d[MAX3][MAX4], d0[MAX4], e[MAX4], e0;
} Second;
/* The weights are stored by input, so that every loop adds a multiple of one row to a vector. */
typedef struct {
    int n1, n2;
    Second *second;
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
void net_free(Net *w) {
    free(w->second);
    free(w);
}
/* c: n3 rows of 5 + 2 * CARD_FACTS + TABLE_FACTS + n2 + faces inputs; card: N_OUT rows of `faces` numbers that stand for a card */
int net_second(Net *w, int n3, int n4, int faces, const float *c, const float *c0, const float *d, const float *d0, const float *e, float e0,
               const float *card) {
    Second *q = n3 > MAX3 || n4 > MAX4 ? NULL : calloc(1, sizeof *q);
    if (!q)
        return 0;
    int n = 5 + 2 * CARD_FACTS + TABLE_FACTS + w->n2 + faces;
    for (int i = 0; i < n3; i++) {
        const float *r = c + i * n;
        for (int j = 0; j < 3; j++)
            q->how[j][i] = *r++;
        q->pair[i] = *r++;
        q->two[i] = *r++;
        for (int j = 0; j < CARD_FACTS; j++)
            q->card[j][i] = *r++;
        for (int j = 0; j < CARD_FACTS; j++)
            q->taking[j][i] = *r++;
        for (int j = 0; j < TABLE_FACTS; j++)
            q->table[j][i] = *r++;
        for (int j = 0; j < w->n2; j++)
            q->state[j][i] = *r++;
        for (int f = 0; f < N_OUT; f++)
            for (int j = 0; j < faces; j++)
                q->face[f][i] += card[f * faces + j] * r[j];
        for (int j = 0; j < n4; j++)
            q->d[i][j] = d[j * n3 + i];
    }
    memcpy(q->c0, c0, sizeof(float) * n3);
    memcpy(q->d0, d0, sizeof(float) * n4);
    memcpy(q->e, e, sizeof(float) * n4);
    q->e0 = e0;
    q->n3 = n3;
    q->n4 = n4;
    w->second = q;
    return 1;
}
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
    int left[52];                                                    /* cards in all hands, by face */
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
            s->left[f]++;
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
    s->left[f]--;
    add(s->own[seat], w->a[I_HAND + f], -1, w->n1);
    add(s->own[seat], w->a[I_UNSEEN + f], 1, w->n1);
    add(s->all, w->a[I_UNSEEN + f], -1, w->n1);
}
static _Thread_local struct {
    int on, n, c[600][2];
    float v[600];
} LIST; /* every play with its score, for network_scores */
/* ---- the second part */
typedef struct {
    float base[MAX3], of[3][52][MAX3]; /* what the first layer gets from the table, and from a card for each way of playing it */
    unsigned char ready[3][52];
    int own[52], unseen[52], table[52], voids[4];
} View;
static const float HEART[13] = {0, 0, 0, .2f, .2f, .2f, .2f, .2f, .2f, .4f, .6f, .8f, 1};
static void look(View *v, const State *s, const Second *q, const float *z, int n2, int seat, const Play *t, int nt, int leader, int first,
                 const float *won, const float *score) {
    float ks[TABLE_FACTS + MAX2], x[TABLE_FACTS] = {0};
    const float *rows[TABLE_FACTS + MAX2];
    int m = 0, k = 0;
    memset(v->ready, 0, sizeof v->ready);
    memset(v->own, 0, sizeof v->own);
    memset(v->table, 0, sizeof v->table);
    for (int i = 0; i < s->h[seat].n; i++)
        v->own[AL(s->h[seat].c[i])]++;
    for (int f = 0; f < 52; f++)
        v->unseen[f] = s->left[f] - v->own[f];
    for (int i = 0; i < nt; i++)
        for (int j = 0; j < t[i].n; j++)
            v->table[AL(t[i].c[j])]++;
    for (int i = 1; i < 4; i++)
        v->voids[i] = s->voids[(seat + i) & 3];
    const int *of[3] = {v->table, v->unseen, v->own};
    for (int i = 0; i < 3; i++, k += 5) {
        const int *c = of[i];
        x[k] = c[36];
        x[k + 1] = c[22];
        x[k + 2] = c[8];
        for (int r = 0; r < 13; r++) {
            x[k + 3] += c[39 + r] / 4.f;
            x[k + 4] += c[39 + r] * HEART[r];
        }
    }
    for (int i = 0; i < 4; i++)
        x[k++] = score[i] / 2;
    for (int i = 0; i < 20; i++)
        x[k++] = won[i];
    for (int i = 0; i < 4; i++)
        x[k++] = s->exposed[i];
    x[k++] = s->h[seat].n / 26.f;
    x[k++] = first;
    if (nt) {
        x[k + ((winner(t, nt, leader) - seat) & 3)] = 1;
        x[k + 8 + SU(t[0].c[0])] = 1;
    }
    x[k + 4 + nt] = x[k + 12 + nt] = 1;
    for (int i = 0; i < TABLE_FACTS; i++)
        if (x[i]) {
            rows[m] = q->table[i];
            ks[m++] = x[i];
        }
    for (int i = 0; i < n2; i++)
        if (z[i]) {
            rows[m] = q->state[i];
            ks[m++] = z[i];
        }
    memcpy(v->base, q->c0, sizeof(float) * q->n3);
    add_rows(v->base, rows, ks, m, q->n3);
}
static const float *card_part(View *v, const Second *q, int how, int f) {
    float *y = v->of[how][f];
    if (v->ready[how][f])
        return y;
    v->ready[how][f] = 1;
    int u = f / 13, r = f % 13, hi[3] = {0}, lo[3] = {0};
    const int *of[3] = {v->unseen + 13 * u, v->own + 13 * u, v->table + 13 * u};
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < r; j++)
            lo[i] += of[i][j];
        for (int j = r + 1; j < 13; j++)
            hi[i] += of[i][j];
    }
    int un = hi[0] + lo[0] + of[0][r], own = hi[1] + lo[1] + of[1][r];
    float x[CARD_FACTS] = {hi[0] / 4.f, lo[0] / 4.f, of[0][r] / 4.f, hi[1] / 4.f, lo[1] / 4.f, own / 4.f, hi[2] / 4.f, (hi[2] + lo[2] + of[2][r]) / 4.f,
                           r / 8.f, !hi[0], !un, own == 1, !lo[1], f == 36, f == 22, f == 8, u == 3, u == 2 && r > 10, u == 1 && r > 9,
                           u == 0 && r > 8, u == 3 ? HEART[r] : 0};
    x[21 + u] = 1;
    for (int i = 1; i < 4; i++)
        x[24 + i] = v->voids[i] >> u & 1;
    const float *rows[2 * CARD_FACTS];
    float ks[2 * CARD_FACTS];
    int m = 0;
    for (int i = 0; i < CARD_FACTS; i++)
        if (x[i]) {
            rows[m] = q->card[i];
            ks[m++] = x[i];
            if (how == 1) {
                rows[m] = q->taking[i];
                ks[m++] = x[i];
            }
        }
    memcpy(y, q->face[53 * how + f], sizeof(float) * q->n3);
    add_rows(y, rows, ks, m, q->n3);
    return y;
}
/* The score of playing f (and g, if it is a face). */
static float second_score(View *v, const Second *q, int how, int f, int g) {
    const float *a = card_part(v, q, how, f), *b = g >= 0 ? card_part(v, q, how, g) : NULL, *rows[MAX3];
    float y[MAX3], z[MAX4], ks[MAX3], sum = 0;
    int n3 = q->n3, n4 = q->n4, m = 0;
    for (int i = 0; i < n3; i++)
        y[i] = v->base[i] + q->how[how][i] + a[i];
    if (b)
        for (int i = 0; i < n3; i++)
            y[i] += b[i] + q->two[i];
    if (f == g)
        add(y, q->pair, 1, n3);
    for (int i = 0; i < n3; i++)
        if (y[i] > 0) {
            rows[m] = q->d[i];
            ks[m++] = y[i];
        }
    memcpy(z, q->d0, sizeof(float) * n4);
    add_rows(z, rows, ks, m, n4);
    for (int i = 0; i < n4; i++)
        sum += (z[i] > 0 ? z[i] : 0) * q->e[i];
    return 3 * (sum + q->e0);
}
/* The network's play for `seat`, from what this seat knows. */
#define USE(row, k) (rows[m] = (row), ks[m++] = (k))
static Play choose(const State *s, const Net *w, int seat, const Play *t, int nt, int leader, int first, const Rules *g, float *value) {
    float y[MAX1], z[MAX2 + 1], ks[MAX1], won_x[20] = {0}, score_x[4] = {0};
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
            USE(w->a[won], won_x[5 * k] = s->pigs[q]);
        if (s->sheep[q])
            USE(w->a[won + 1], won_x[5 * k + 1] = s->sheep[q]);
        if (s->doublers[q])
            USE(w->a[won + 2], won_x[5 * k + 2] = s->doublers[q]);
        if (s->hearts[q]) {
            USE(w->a[won + 3], won_x[5 * k + 3] = s->hearts[q] > 10 ? 10 : s->hearts[q]); /* inputs are kept within +-10 */
            USE(w->a[won + 4], won_x[5 * k + 4] = s->heart_value[q] / 100.f);
        }
        if (s->pigs[q] + s->sheep[q] + s->hearts[q]) {
            double v = -s->heart_value[q] * (double)(1 << s->exposed[3]) - 100. * s->pigs[q] * (1 << s->exposed[0]) +
                       100. * s->sheep[q] * (1 << s->exposed[1]);
            if (s->doublers[q])
                v *= 1 + g->exp * s->exposed[2] + g->get * s->doublers[q];
            v /= 100;
            USE(w->a[I_SCORE + k], score_x[k] = v > 10 ? 10 : v < -10 ? -10 : v);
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
    const Second *q2 = w->second;
    View view;
    if (q2)
        look(&view, s, q2, z, n2, seat, t, nt, leader, first, won_x, score_x);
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
#define CARD(m, f) (q2 ? second_score(&view, q2, (m) / 53, f, -1) : dot(w->card[(m) + (f)], z, n2))
#define PAIR(m, f) (q2 ? second_score(&view, q2, (m) / 53, f, f) : 2 * dot(w->card[(m) + (f)], z, n2) + dot(w->pair[(m) + (f)], z, n2))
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
            v[face[i]] = q2 ? 0 : CARD(LOSE, face[i]);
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
                TRY(2, f, e, (q2 ? second_score(&view, q2, 2, f, e) : v[f] + v[e] + (e == f ? dot(w->pair[LOSE + f], z, n2) : 0)) - (banned ? 1e6f : 0));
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
