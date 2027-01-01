/* Shengji: plays chosen by three small networks (leads, answers to one card, answers to a pair), learned from searched positions by
 * training/sj_nets.py. They see the facts listed here and in sj_tables.h, not the cards, and have 64 and 32 units. */
/* ---- answers to a pair: BS facts about the state, BP about the two cards ---- */
enum { BS = 25, BP = 22, BF = BS + BP, BK = 9, BMAX = 128 };
/* kinds: 3 * plays on the table before mine (0..2) + 0 a pair of the suit, 1 anything that cannot win, 2 ruffing with a pair */
typedef struct {
    int n, kind[BMAX];
    short card[BMAX][2];
    float state[BS], of_play[BMAX][BP];
} Doubles;
/* Every pair, or else: the cards worth thinking about (per suit the two lowest without points and those with points), two at a time. */
static void double_plays(const St *s, int seat, const Mv *t, int nt, int dt, int kp, int score, Doubles *l) {
    const V *h = &s->h[seat];
    int ls = ES[t[0].c[0]], nh = h->n, dl = (seat & 1) == dt, bh = 3 - nt, nv = bh ? s->vo[(seat + 1) & 3] : 0, pv = bh > 1 ? s->vo[(seat + 2) & 3] : 0;
    int cc[54] = {0}, n[5] = {0}, mine[5][20] = {{0}}, win = 0, left = 0, pts = 0, na = 0, k = 0;
    short al[40];
    for (int i = 0; i < nh; i++) {
        int a = h->c[i], e = ES[a];
        n[e]++;
        mine[e][OR[a]]++;
        if (!cc[a]++) {
            int j = na++; /* by order */
            for (; j && OR[al[j - 1]] > OR[a]; j--)
                al[j] = al[j - 1];
            al[j] = a;
        }
        win += e && OR[a] >= s->top[e];
    }
    for (int a = 0; a < 54; a++)
        left += PT[a] * s->rem[a];
    int w0 = winner(t, nt), we = ls, wo = 0;
    for (int i = 0; i < nt; i++) {
        pts += PT[t[i].c[0]] + PT[t[i].c[1]];
        if (t[i].s == w0)
            we = ES[t[i].c[0]], wo = OR[t[i].c[0]];
    }
    int up1[5][20], up2[5][20];
    for (int e = 0; e < 5; e++) {
        int c1 = 0, c2 = 0;
        for (int r = 16; r >= 0; r--) {
            int q = s->left[e][r] - mine[e][r];
            up1[e][r] = c1;
            up2[e][r] = c2;
            c1 += q;
            c2 += q >= 2;
        }
    }
    int ours = (w0 & 1) == (seat & 1), ruff1 = bh && ls && (nv >> ls & 1) && !(nv & 1), ruffp = bh > 1 && ls && (pv >> ls & 1) && !(pv & 1);
    int higher = up2[we][wo], safe = !bh || (!higher && !(ruff1 && we)), own_pairs = 0;
    for (int i = 0; i < na; i++)
        own_pairs += ES[al[i]] == ls && cc[al[i]] == 2;
    float early = nh / 25.f, late = 1 - early;
    float st[BS] = {early, early * early, dl, kp / 20.f, kp / 20.f * late, score / 100.f, dl * score / 100.f, pts / 10.f, !ls, ours, ours && safe, wo / 12.f,
                    ls && !we, higher > 4 ? 1 : higher / 4.f, ruff1, ruffp, n[0] / 10.f, (s->out[0] - n[0]) / 25.f, n[ls] / 8.f, (s->out[ls] - n[ls]) / 20.f,
                    win / 4.f, left / 100.f, ours * pts / 10.f, bh && (nv & 1), own_pairs / 2.f};
    memcpy(l->state, st, sizeof st);
#define PUT(x, y, what)                                                                                                \
    if (k < BMAX) {                                                                                                    \
        l->card[k][0] = x;                                                                                             \
        l->card[k][1] = y;                                                                                             \
        l->kind[k++] = 3 * (nt - 1) + (what);                                                                          \
    }
    if (own_pairs) {
        for (int i = 0; i < na; i++)
            if (ES[al[i]] == ls && cc[al[i]] == 2)
                PUT(al[i], al[i], 0)
    } else {
        short few[40], must = -1;
        int m = 0, plain[5] = {0};
        for (int i = 0; i < na; i++) {
            int a = al[i], e = ES[a];
            if (n[ls] == 1 && e == ls)
                must = a;
            else if ((n[ls] >= 2) == (e == ls) && m < 13 && (PT[a] || plain[e]++ < 2 || n[ls] == 2))
                few[m++] = a;
        }
        if (must >= 0) {
            for (int i = 0; i < m; i++)
                PUT(must, few[i], 1)
        } else {
            if (ls && !n[ls])
                for (int i = 0; i < na; i++)
                    if (!ES[al[i]] && cc[al[i]] == 2)
                        PUT(al[i], al[i], 2)
            for (int i = 0; i < m; i++)
                for (int j = i; j < m; j++)
                    if (i != j || (cc[few[i]] == 2 && (ES[few[i]] || !ls)))
                        PUT(few[i], few[j], 1)
        }
    }
#undef PUT
    for (int j = 0; j < k; j++) {
        int kind = l->kind[j] % 3, a = l->card[j][0], b = l->card[j][1], e = ES[a], r = OR[a], w = 0, holds = 0, above = 0;
        if (kind != 1) {
            above = up2[e][r];
            w = (!e && we) || (e == we && r > wo);
            holds = w && (!bh || (!above && !(ruff1 && e)));
        }
        int p = PT[a] + PT[b], used[5] = {0}, broken = 0, masters = 0, emptied = 0, big = 0, trumps = 0;
        float side = 0, trump = 0;
        for (int i = 0; i < 2; i++) {
            int c = i ? b : a, f = ES[c];
            used[f]++;
            broken += cc[c] == 2 && a != b;
            masters += f && !up1[f][OR[c]];
            big += !f && OR[c] >= 12;
            trumps += !f;
            if (f)
                side += OR[c] / 12.f;
            else
                trump += OR[c] / 12.f;
        }
        for (int f = 1; f < 5; f++)
            emptied += used[f] && used[f] == n[f];
        float x[BP] = {p / 10.f, w, holds, above > 4 ? 1 : above / 4.f, w * pts / 10.f, w * p / 10.f, holds * p / 10.f, ours * p / 10.f, (ours && safe) * p / 10.f,
                       a == b, broken / 2.f, masters / 2.f, masters * early, emptied, emptied && n[0], big / 2.f, trumps / 2.f, side, trump, e != ES[b],
                       p * (score - 80) / 1000.f, trump * late};
        memcpy(l->of_play[j], x, sizeof x);
    }
    l->n = k;
}

#ifdef MANY /* version 18 (sj_playout_many.c) */
/* ---- answers to a tractor or a throw by a hand with too few cards of the suit: MS facts about the state, MP about the cards ---- */
enum { MS = 28, MP = 26, MF = MS + MP, MK = 9, MMAX = 48 };
/* kinds: 3 * plays on the table before mine (0..2) + 0 some cards of the suit, 1 none, 2 none and all trumps */
typedef struct {
    int n, size, kind[MMAX];
    short card[MMAX][40];
    float state[MS], of_play[MMAX][MP];
    /* what the facts need */
    int cc[54], own[5], above[54], held, win, we, pts, ours, bh, ls;
} Many;
static void many_state(const St *s, int seat, const Mv *t, int nt, int dt, int kp, int score, Many *l) {
    const V *h = &s->h[seat];
    const Mv *L = t;
    int ls = ES[L->c[0]], nh = h->n, need = L->n, dl = (seat & 1) == dt, bh = 3 - nt, nv = bh ? s->vo[(seat + 1) & 3] : 0, pv = bh > 1 ? s->vo[(seat + 2) & 3] : 0;
    int mine[5][20] = {{0}}, out[5][20], w0 = winner(t, nt), pts = 0, we = ls, ours = (w0 & 1) == (seat & 1), lp = 0, tp = 0, win = 0, suits = 0;
    memset(l->cc, 0, sizeof l->cc);
    memset(l->own, 0, sizeof l->own);
    for (int i = 0; i < nh; i++) {
        int a = h->c[i];
        l->own[ES[a]]++;
        mine[ES[a]][OR[a]]++;
        tp += ++l->cc[a] == 2 && !ES[a];
    }
    for (int e = 0; e < 5; e++)
        for (int r = 19, c = 0; r >= 0; r--) {
            out[e][r] = c; /* higher cards that others may hold */
            c += s->left[e][r] - mine[e][r];
        }
    for (int i = 0; i < nh; i++) {
        int a = h->c[i];
        l->above[a] = out[ES[a]][OR[a]];
        win += ES[a] && !l->above[a];
    }
    for (int i = 0; i < nt; i++) {
        for (int j = 0; j < t[i].n; j++)
            pts += PT[t[i].c[j]];
        if (t[i].s == w0)
            we = ES[t[i].c[0]];
    }
    for (int i = 0; i < need; i++)
        for (int j = 0; j < i; j++)
            lp += L->c[i] == L->c[j];
    for (int e = 1; e < 5; e++)
        suits += l->own[e] > 0;
    int k = l->own[ls], ruff1 = bh && ls && (nv >> ls & 1) && !(nv & 1), ruffp = bh > 1 && ls && (pv >> ls & 1) && !(pv & 1);
    float early = nh / 25.f, late = 1 - early;
    float st[MS] = {early, early * early, dl, kp / 20.f, kp / 20.f * late, score / 100.f, dl * score / 100.f, pts / 10.f, !ls, ours, ours && !bh, ours && !we && ls,
                    bh == 1, bh == 2, ruff1, ruffp, need / 6.f, lp / 2.f, k / (float)need, (need - k) / 6.f, l->own[0] / 10.f, tp / 2.f,
                    (s->out[0] - l->own[0]) / 25.f, (s->out[ls] - k) / 20.f, win / 4.f, need == nh, suits / 4.f, bh && (nv & 1)};
    memcpy(l->state, st, sizeof st);
    l->size = need;
    l->held = k;
    l->win = w0;
    l->we = we;
    l->pts = pts;
    l->ours = ours;
    l->bh = bh;
    l->ls = ls;
    l->n = 0;
}
static void many_facts(const Mv *t, int nt, int seat, int nh, int score, Many *l, int j) {
    const short *c = l->card[j];
    int p = 0, in[54] = {0}, used[5] = {0}, broken = 0, kept = 0, masters = 0, big = 0, high = 0, tens = 0, fives = 0, emptied = 0, trumps, b = 0;
    float side = 0, trump = 0, early = nh / 25.f;
    for (int i = 0; i < l->size; i++) {
        int a = c[i], e = ES[a], r = OR[a];
        p += PT[a];
        tens += PT[a] == 10;
        fives += PT[a] == 5;
        used[e]++;
        if (l->cc[a] == 2) {
            if (++in[a] == 2)
                kept++, broken--;
            else
                broken++;
        }
        masters += e && !l->above[a];
        big += !e && r >= 12;
        high += e && r >= 11;
        if (e)
            side += r;
        else
            trump += r;
    }
    for (int e = 1; e < 5; e++)
        emptied += e != l->ls && used[e] && used[e] == l->own[e];
    trumps = l->ls ? used[0] : 0;
    if (l->ls && used[0] == l->size) { /* only all trumps can win */
        Mv x[4];
        for (int i = 0; i < nt; i++) {
            x[i].s = t[i].s;
            x[i].n = t[i].n;
            memcpy(x[i].c, t[i].c, 2 * t[i].n);
        }
        x[nt].s = seat;
        x[nt].n = l->size;
        memcpy(x[nt].c, c, 2 * l->size);
        b = winner(x, nt + 1) == seat;
    }
    float x[MP] = {p / 10.f, b, b * l->pts / 10.f, b * p / 10.f, b && !l->bh, l->ours * p / 10.f, !l->ours * p / 10.f, (l->ours && !l->bh) * p / 10.f, (l->ours && !l->we) * p / 10.f,
                   broken / 2.f, kept / 2.f, masters / 2.f, masters * early, emptied, l->own[0] ? emptied : 0, big / 2.f, trumps / 4.f, side / 24, trump / 24,
                   p * (score - 80) / 1000.f, b && l->ours, tens / 2.f, fives / 2.f, high / 2.f, !b * trumps / 4.f, b * trumps / 4.f};
    memcpy(l->of_play[j], x, sizeof x);
    l->kind[j] = 3 * (nt - 1) + (l->held ? 0 : trumps == l->size ? 2 : 1);
}
/* The cards of the suit, and with them: the cheapest cards by several ideas of their price, in each side suit first or anywhere; or ruffs. */
static void many_plays(const St *s, int seat, const Mv *t, int nt, int dt, int kp, int score, Many *l) {
    const V *h = &s->h[seat];
    static const float POINTS[] = {-2, -2, 0, 0, 3, 3}, PAIRS[] = {0, 8, 0, 8, 0, 8};
    short fixed[40], pool[40];
    int nf = 0, np = 0;
    unsigned seen[MMAX];
    many_state(s, seat, t, nt, dt, kp, score, l);
    int free = l->size - l->held;
    for (int i = 0; i < h->n; i++)
        if (ES[h->c[i]] == l->ls)
            fixed[nf++] = h->c[i];
        else
            pool[np++] = h->c[i];
#define ADD()                                                                                                          \
    do {                                                                                                               \
        unsigned z = 0;                                                                                                \
        int old = 0;                                                                                                   \
        for (int i_ = nf; i_ < l->size; i_++)                                                                          \
            z += (l->card[l->n][i_] + 7u) * 2654435761u ^ (l->card[l->n][i_] * 40503u << 7);                           \
        for (int i_ = 0; i_ < l->n; i_++)                                                                              \
            old |= seen[i_] == z;                                                                                      \
        if (!old && l->n < MMAX - 1)                                                                                   \
            seen[l->n++] = z;                                                                                          \
    } while (0)
    for (int q = 0; q < (int)(sizeof POINTS / sizeof *POINTS); q++) {
        float price[40];
        short by[40];
        for (int i = 0; i < np; i++) { /* cheapest first */
            int a = pool[i], j = i;
            float v = 40 * !ES[a] + OR[a] - POINTS[q] * PT[a] + PAIRS[q] * (l->cc[a] > 1);
            for (; j && price[j - 1] > v; j--)
                price[j] = price[j - 1], by[j] = by[j - 1];
            price[j] = v;
            by[j] = a;
        }
        for (int e = 0; e < 5; e++) {
            if (e && (!l->own[e] || e == l->ls))
                continue;
            short *c = l->card[l->n];
            int k = nf;
            memcpy(c, fixed, 2 * nf);
            if (e)
                for (int i = 0; i < np && k < l->size; i++)
                    if (ES[by[i]] == e)
                        c[k++] = by[i];
            for (int i = 0; i < np && k < l->size; i++)
                if (!e || ES[by[i]] != e)
                    c[k++] = by[i];
            ADD();
        }
    }
    if (!nf && l->ls && l->own[0] >= free) { /* ruffs */
        short tr[40], tpair[20], lpair[20], run[40];
        int n = 0, key[54], lp = pairs(t[0].c, l->size, lpair), m;
        for (int i = 0; i < np; i++)
            if (!ES[pool[i]])
                tr[n++] = pool[i];
        for (int a = 0; a < 54; a++)
            key[a] = (PT[a] > 0) * 2 + OR[a];
        isort(tr, n, key);
        m = pairs(tr, n, tpair);
        int line = lp > 1 && tractor(lpair, lp, run) == 2 * lp;
        if (!lp)
            for (int top = free - 1; top < n; top++) { /* the lowest, with ever higher ones at the top */
                if (top > free - 1 && tr[top] == tr[top - 1])
                    continue;
                short *c = l->card[l->n];
                memcpy(c, tr, 2 * (free - 1));
                c[free - 1] = tr[top];
                ADD();
            }
        else
            for (int from = 0; from + lp <= m; from++) {
                int ok = 1, k = 0, left[54] = {0};
                for (int i = 1; line && i < lp; i++)
                    ok &= OR[tpair[from + i]] == OR[tpair[from + i - 1]] + 1;
                if (!ok)
                    continue;
                short *c = l->card[l->n];
                for (int i = 0; i < lp; i++) {
                    c[k++] = tpair[from + i];
                    c[k++] = tpair[from + i];
                    left[tpair[from + i]] = 2;
                }
                for (int i = 0; i < n && k < l->size; i++)
                    if (left[tr[i]])
                        left[tr[i]]--;
                    else
                        c[k++] = tr[i];
                ADD();
            }
    }
#undef ADD
    for (int j = 0; j < l->n; j++)
        many_facts(t, nt, seat, h->n, score, l, j);
}
#endif

/* ---- the networks ---- */
enum { H1 = 64, H2 = 32 };
#include "sj_nets_weights.h" /* N1 [input][H1], N1B, N2 [H1][H2], N2B, N3 [H2] for leads; A for one card; P for a pair; inputs: facts, kinds */
#ifdef MANY
#include "sj_many_weights.h" /* M, for answers to more cards */
#endif
/* h += x * w, four inputs at a time: twice as fast as skipping the zeros */
#define LAYER(name, to)                                                                                                \
    static inline __attribute__((always_inline)) void name(float *restrict h, const float (*restrict w)[to], const float *restrict x, int n) { \
        int i = 0;                                                                                                     \
        for (; i + 4 <= n; i += 4)                                                                                     \
            for (int j = 0; j < to; j++)                                                                               \
                h[j] += x[i] * w[i][j] + x[i + 1] * w[i + 1][j] + x[i + 2] * w[i + 2][j] + x[i + 3] * w[i + 3][j];     \
        for (; i < n; i++)                                                                                             \
            for (int j = 0; j < to; j++)                                                                               \
                h[j] += x[i] * w[i][j];                                                                                \
    }
LAYER(add_facts, H1)
LAYER(second, H2)
static inline __attribute__((always_inline)) float rest(float *h, const float (*w2)[H2], const float *b2, const float *w3) {
    float g[H2], v[4] = {0};
    for (int i = 0; i < H1; i++)
        h[i] = h[i] > 0 ? h[i] : 0;
    memcpy(g, b2, sizeof g);
    second(g, w2, h, H1);
    for (int j = 0; j < H2; j++)
        g[j] = (g[j] > 0 ? g[j] : 0) * w3[j];
    for (int j = 0; j < H2; j += 4)
        for (int i = 0; i < 4; i++)
            v[i] += g[j + i];
    return v[0] + v[1] + v[2] + v[3];
}
/* The best of n plays; `score`: room for all their scores, or 0. SUIT: facts about the play's suit, in between the two others. */
#define BEST(name, List, N, NS, NU, NP, SUIT)                                                                          \
    static int name(const List *l, float *score) {                                                                     \
        float st[H1], su[H1], h[H1], top = -1e30f;                                                                     \
        int best = 0;                                                                                                  \
        memcpy(st, N##1B, sizeof st);                                                                                  \
        add_facts(st, N##1, l->state, NS);                                                                             \
        memcpy(su, st, sizeof su);                                                                                     \
        for (int k = 0; k < l->n; k++) {                                                                               \
            SUIT(N##1 + NS, NU)                                                                                        \
            const float *of_kind = N##1[NS + NU + NP + l->kind[k]];                                                    \
            for (int i = 0; i < H1; i++)                                                                               \
                h[i] = su[i] + of_kind[i];                                                                             \
            add_facts(h, N##1 + NS + NU, l->of_play[k], NP);                                                           \
            float v = rest(h, N##2, N##2B, N##3);                                                                      \
            if (score)                                                                                                 \
                score[k] = v;                                                                                          \
            if (v > top) {                                                                                             \
                top = v;                                                                                               \
                best = k;                                                                                              \
            }                                                                                                          \
        }                                                                                                              \
        return best;                                                                                                   \
    }
#define BY_SUIT(w, n)                                                                                                  \
    if (!k || l->suit[k] != l->suit[k - 1]) {                                                                          \
        memcpy(su, st, sizeof su);                                                                                     \
        add_facts(su, w, l->of_suit[l->suit[k]], n);                                                                   \
    }
#define NO_SUIT(w, n)
BEST(best_lead, Leads, N, SF, UF, PF, BY_SUIT)
BEST(best_answer, Answers, A, FS, FU, FP, BY_SUIT)
BEST(best_double, Doubles, P, BS, 0, BP, NO_SUIT)
#ifdef MANY
BEST(best_many, Many, M, MS, 0, MP, NO_SUIT)
#endif
/* 0: the older rule plays (a tractor or a throw to answer; with MANY only if the hand has enough cards of the suit) */
static int table_pick(const St *s, int seat, const Mv *t, int nt, int dt, int kp, int score, Mv *o) {
    if (!nt) {
        Leads l;
        lead_plays(s, seat, dt, kp, score, &l);
        int k = l.n > 1 ? best_lead(&l, 0) : 0;
        o->n = l.play[k].n;
        memcpy(o->c, l.play[k].c, 2 * o->n);
    } else if (t[0].n == 1) {
        Answers l;
        answer_plays(s, seat, t, nt, dt, kp, score, &l);
        one(o, l.card[l.n > 1 ? best_answer(&l, 0) : 0]);
    } else if (t[0].n == 2 && t[0].c[0] == t[0].c[1]) {
        Doubles l;
        double_plays(s, seat, t, nt, dt, kp, score, &l);
        if (!l.n)
            return 0;
        int k = l.n > 1 ? best_double(&l, 0) : 0;
        o->n = 2;
        memcpy(o->c, l.card[k], sizeof l.card[k]);
    } else {
#ifndef MANY
        return 0;
#else
        int held = 0;
        for (int i = 0; i < s->h[seat].n; i++)
            held += ES[s->h[seat].c[i]] == ES[t[0].c[0]];
        if (held >= t[0].n)
            return 0;
        Many l;
        many_plays(s, seat, t, nt, dt, kp, score, &l);
        int k = l.n > 1 ? best_many(&l, 0) : 0;
        o->n = l.size;
        memcpy(o->c, l.card[k], 2 * l.size);
#endif
    }
    return 1;
}
