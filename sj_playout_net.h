/* The small network of sj_playout_net.c. sj_playout_v10.c includes this file in its middle, where V, Mv, St and the rule are known.
 *
 * Input x (NX numbers, training/sj_playout_net.py): hand, cards outside it, table | voids | winning seat, plays on the table, suit led,
 * points on the table | dealer, cards in hand, score. A card is one of 69 slots; the side suits are interchangeable blocks.
 *   h1 = relu(A x + a), h2 = relu(B h1 + b), and a play scores
 *   sum over its cards of E[mode][slot].h2 + sum over its pairs of P[mode][slot].h2 + T[mode][kind].h2
 *   mode: 0 lead, 1 wins the trick so far, 2 does not. kind: 0 single, 1 pair, 2 only pairs, 3 other.
 * The part of A x that comes from the hands is kept up to date card by card, which makes a playout about three times as fast.
 */
#define NX 250
#define NS 69
static int NH1, NH2;
static float WA[NX][MAX1], BA[MAX1], WB[MAX1][MAX2], BB[MAX2], WE[3][NS][MAX2 + 1], WP[3][NS][MAX2 + 1], WT[3][4][MAX2 + 1];
static _Thread_local int SLOT[54], DEALER, N_KITTY;
static _Thread_local short KITTY[40];

/* 1: loaded. Weights as PyTorch stores them: one row for every output. */
int set_net(int h1, int h2, const float *a, const float *a0, const float *b, const float *b0, const float *e, const float *p, const float *t) {
    if (h1 > MAX1 || h2 > MAX2 || h1 < 1 || h2 < 1)
        return 0;
    NH1 = h1;
    NH2 = h2;
    for (int i = 0; i < h1; i++) {
        BA[i] = a0[i];
        for (int j = 0; j < NX; j++)
            WA[j][i] = a[i * NX + j];
    }
    for (int i = 0; i < h2; i++) {
        BB[i] = b0[i];
        for (int j = 0; j < h1; j++)
            WB[j][i] = b[i * h1 + j];
    }
    for (int m = 0; m < 3; m++) {
        for (int c = 0; c < NS; c++) {
            memcpy(WE[m][c], e + (m * NS + c) * (h2 + 1), (h2 + 1) * sizeof(float));
            memcpy(WP[m][c], p + (m * NS + c) * (h2 + 1), (h2 + 1) * sizeof(float));
        }
        for (int k = 0; k < 4; k++)
            memcpy(WT[m][k], t + (m * 4 + k) * (h2 + 1), (h2 + 1) * sizeof(float));
    }
    return 1;
}
/* The buried cards of the sampled deal that this thread plays next: the dealer knows them. */
void set_deal(int dealer, const short *kitty, int n) {
    DEALER = dealer;
    N_KITTY = n > 40 ? 40 : n;
    memcpy(KITTY, kitty, 2 * N_KITTY);
}

static inline void axpy(float *restrict y, const float *restrict x, float k, int n) {
    for (int i = 0; i < n; i++)
        y[i] += k * x[i];
}
static inline float dot(const float *restrict a, const float *restrict b, int n) {
    float s[8] = {0}, r = 0;
    int i = 0;
    for (; i + 8 <= n; i += 8)
        for (int j = 0; j < 8; j++)
            s[j] += a[i + j] * b[i + j];
    for (; i < n; i++)
        r += a[i] * b[i];
    return r + s[0] + s[1] + s[2] + s[3] + s[4] + s[5] + s[6] + s[7];
}

static void net_start(St *s) {
    int suited = 0;
    for (int i = 0; i < 52; i++)
        suited |= !ES[i] && OR[i] < 12;
    for (int i = 0; i < 52; i++)
        SLOT[i] = ES[i] ? 17 + 13 * (ES[i] - 1) + i % 13 : OR[i] < 12 ? i % 13 : suited && OR[i] == 12 ? 13 : 14;
    SLOT[52] = 15;
    SLOT[53] = 16;
    memset(s->own, 0, sizeof s->own);
    memset(s->all, 0, sizeof s->all);
    memset(s->buried, 0, sizeof s->buried);
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < s->h[i].n; j++) {
            int a = SLOT[s->h[i].c[j]];
            axpy(s->own[i], WA[a], 1, NH1);
            axpy(s->own[i], WA[NS + a], -1, NH1);
            axpy(s->all, WA[NS + a], 1, NH1);
        }
    for (int j = 0; j < N_KITTY; j++)
        axpy(s->buried, WA[NS + SLOT[KITTY[j]]], 1, NH1);
    axpy(s->all, s->buried, 1, NH1);
}
static void net_remove(St *s, int seat, int card) {
    int a = SLOT[card];
    axpy(s->own[seat], WA[a], -1, NH1);
    axpy(s->own[seat], WA[NS + a], 1, NH1);
    axpy(s->all, WA[NS + a], -1, NH1);
}

/* h2 of the position, with a 1 behind it. */
static void net_hidden(const St *s, int seat, const Mv *t, int nt, int score, int led, int we, int win, float *z) {
    float y[MAX1];
    for (int i = 0; i < NH1; i++)
        y[i] = BA[i] + s->own[seat][i] + s->all[i] - (seat == DEALER ? s->buried[i] : 0);
    if (nt) {
        int points = 0;
        for (int i = 0; i < nt; i++)
            for (int j = 0; j < t[i].n; j++) {
                axpy(y, WA[138 + SLOT[t[i].c[j]]], 1, NH1);
                points += PT[t[i].c[j]];
            }
        axpy(y, WA[222 + ((win - seat) & 3)], 1, NH1);
        axpy(y, WA[230 + led], 1, NH1);
        axpy(y, WA[235], points / 10.f, NH1);
        if (t[0].n == 2) {
            axpy(y, WA[236], 1, NH1);
            axpy(y, WA[237], 1, NH1);
        }
    }
    axpy(y, WA[226 + nt], 1, NH1);
    for (int k = 0; k < 3; k++)
        for (int e = 0; e < 5; e++)
            if (s->vo[(seat + k + 1) & 3] >> e & 1)
                axpy(y, WA[207 + 5 * k + e], 1, NH1);
    int stage = score <= 0 ? 0 : score / 40 + 1;
    axpy(y, WA[238 + ((DEALER - seat) & 3)], 1, NH1);
    axpy(y, WA[242], s->h[seat].n / 25.f, NH1);
    axpy(y, WA[243], score / 80.f, NH1);
    axpy(y, WA[244 + (stage > 5 ? 5 : stage)], 1, NH1);
    memcpy(z, BB, NH2 * sizeof(float));
    for (int i = 0; i < NH1; i++)
        if (y[i] > 0)
            axpy(z, WB[i], y[i], NH2);
    for (int i = 0; i < NH2; i++)
        if (z[i] < 0)
            z[i] = 0;
    z[NH2] = 1;
}

/* The network's play. 0: it was not trained for this (a throw or a tractor to answer), so the rule plays. */
static int net_pick(const St *s, int seat, const Mv *t, int nt, int score, Mv *o, float *value) {
    const V *h = &s->h[seat];
    if (nt && (t[0].n > 2 || (t[0].n == 2 && t[0].c[0] != t[0].c[1])))
        return 0;
    int n = NH2 + 1, led = -1, we = -1, wo = -1, win = 0, cnt[54] = {0}, al[40], na = 0, in = 0;
    if (nt) {
        win = winner(t, nt);
        led = ES[t[0].c[0]];
        for (int i = 0; i < nt; i++)
            if (t[i].s == win) {
                we = ES[t[i].c[0]];
                wo = OR[t[i].c[0]];
            }
    }
    float z[MAX2 + 1], v[54], p[54], best = -1e30f;
    net_hidden(s, seat, t, nt, score, led, we, win, z);
    for (int i = 0; i < h->n; i++) {
        int a = h->c[i];
        if (!cnt[a]++)
            al[na++] = a;
        in += ES[a] == led;
    }
#define CARD(m, a) dot(WE[m][SLOT[a]], z, n)
#define PAIR(m, a) dot(WP[m][SLOT[a]], z, n)
#define KIND(m, k) dot(WT[m][k], z, n)
#define BETTER(x) ((x) > best && (best = (x), 1))
    if (!nt) {
        short side[5][40], tc[40], q[20];
        int m[5] = {0};
        float kind[4] = {KIND(0, 0), KIND(0, 1), KIND(0, 2), KIND(0, 3)};
        for (int i = 0; i < na; i++) {
            int a = al[i];
            v[a] = CARD(0, a);
            if (BETTER(v[a] + kind[0]))
                one(o, a);
            if (cnt[a] == 2) {
                p[a] = 2 * v[a] + PAIR(0, a);
                if (BETTER(p[a] + kind[1]))
                    two(o, a);
            }
        }
        for (int i = 0; i < h->n; i++)
            side[ES[h->c[i]]][m[ES[h->c[i]]]++] = h->c[i];
        for (int e = 0; e < 5; e++) {
            int k = m[e] > 3 ? tractor(q, pairs(side[e], m[e], q), tc) : 0;
            float x = kind[2];
            for (int i = 0; i < k; i += 2)
                x += p[tc[i]];
            if (k && BETTER(x)) {
                o->n = k;
                memcpy(o->c, tc, 2 * k);
            }
            if (m[e] < 2)
                continue;
            /* everything in the suit that nobody can beat, thrown together */
            int mine[20] = {0}, top1 = -1, top2 = -1, parts = 0, np = 0;
            Mv w;
            w.n = 0;
            x = 0;
            for (int i = 0; i < m[e]; i++)
                mine[OR[side[e][i]]]++;
            for (int r = 15; r >= 0 && top2 < 0; r--) {
                int out = s->left[e][r] - mine[r];
                if (out && top1 < 0)
                    top1 = r;
                if (out >= 2)
                    top2 = r;
            }
            for (int i = 0; i < na; i++) {
                int a = al[i];
                if (ES[a] != e)
                    continue;
                if (cnt[a] == 2 && OR[a] >= top2) {
                    w.c[w.n++] = a;
                    w.c[w.n++] = a;
                    x += p[a];
                    np++;
                    parts++;
                } else if (OR[a] >= top1) {
                    w.c[w.n++] = a;
                    x += v[a];
                    parts++;
                }
            }
            if (parts > 1 && BETTER(x + kind[2 * np == w.n ? 2 : 3])) {
                o->n = w.n;
                memcpy(o->c, w.c, 2 * w.n);
            }
        }
    } else if (t[0].n == 1) {
        float kind[3] = {0, KIND(1, 0), KIND(2, 0)};
        for (int i = 0; i < na; i++) {
            int a = al[i], m = (!ES[a] && we) || (ES[a] == we && OR[a] > wo) ? 1 : 2;
            if ((!in || ES[a] == led) && BETTER(CARD(m, a) + kind[m]))
                one(o, a);
        }
    } else {
        int owed = 0;
        for (int i = 0; i < na; i++) {
            v[al[i]] = CARD(2, al[i]);
            owed |= cnt[al[i]] == 2 && ES[al[i]] == led;
        }
        for (int i = 0; i < na; i++) { /* pairs: of the suit led, or any when void */
            int a = al[i], m = (!ES[a] && we) || (ES[a] == we && OR[a] > wo) ? 1 : 2;
            if (cnt[a] == 2 && in != 1 && (!in || ES[a] == led) && BETTER(2 * CARD(m, a) + PAIR(m, a) + KIND(m, 1)))
                two(o, a);
        }
        if (!owed) { /* the two best different cards; cards of the suit led come first */
            int x = -1, y = -1;
            for (int g = 0; g < 2; g++) {
                int must = g < in, b = -1;
                for (int i = 0; i < na; i++) {
                    int a = al[i];
                    if (a == x || (must && ES[a] != led) || (!must && in == 1 && ES[a] == led))
                        continue;
                    if (b < 0 || v[a] > v[b])
                        b = a;
                }
                if (g)
                    y = b;
                else
                    x = b;
            }
            if (x >= 0 && y >= 0 && BETTER(v[x] + v[y] + KIND(2, 3))) {
                o->n = 2;
                o->c[0] = x;
                o->c[1] = y;
            }
        }
    }
    if (value)
        *value = best;
    return best > -1e29f;
}
