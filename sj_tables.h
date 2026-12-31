/* Shengji: plays chosen by tables of weights that were learned from searched positions (training/sj_tables.py), for leads and for answers to
 * one card. A play's score is the sum of the weights of the facts about it and of the weights of their products. Three groups of facts:
 * about the state, about the suit, about the play itself. A seat uses only what it may know: its hand, the cards still out, the voids shown. */
/* ---- leads: SF facts about the state, UF about the suit, PF about the play ---- */
enum { SF = 21, UF = 13, PF = 20, LF = SF + UF + PF, LK = 7, LMAX = 60 };
/* kinds: trump single, trump pair, trump tractor or throw; side single, side pair, side tractor, side throw */
typedef struct {
    int n, kind[LMAX], suit[LMAX];
    Mv play[LMAX];
    float state[SF], of_suit[5][UF], of_play[LMAX][PF];
} Leads;
static void lead_plays(const St *s, int seat, int dt, int kp, int score, Leads *l) {
    const V *h = &s->h[seat];
    int nx = s->vo[(seat + 1) & 3], pv = s->vo[(seat + 3) & 3], pa = s->vo[(seat + 2) & 3], nh = h->n, dl = (seat & 1) == dt, k = 0;
    short b[5][40];
    int n[5] = {0}, cc[54] = {0}, mine[5][20] = {{0}}, ptout[5] = {0}, win = 0, empty = 0, own_pt = 0, left_pt = 0, big = 0, tp = 0, longest = 0;
    for (int i = 0; i < nh; i++) {
        int a = h->c[i], e = ES[a];
        cc[a]++;
        b[e][n[e]++] = a;
        mine[e][OR[a]]++;
        win += e && OR[a] >= s->top[e];
        own_pt += PT[a];
        big += !e && OR[a] >= 12;
        tp += !e && cc[a] == 2;
    }
    for (int a = 0; a < 54; a++)
        ptout[ES[a]] += PT[a] * (s->rem[a] - cc[a]);
    for (int e = 0; e < 5; e++)
        left_pt += ptout[e];
    for (int e = 1; e < 5; e++) {
        empty += !n[e];
        if (n[e] > longest)
            longest = n[e];
    }
    int ut = s->out[0] - n[0];
    float early = nh / 25.f, late = 1 - early;
    float st[SF] = {1, early, early * early, dl, kp / 20.f, kp / 20.f * late, n[0] / 10.f, ut / 25.f, win / 4.f, dl * early,
                    !ut || ((nx & 1) && (pv & 1)), empty / 2.f,
                    score / 100.f, dl * score / 100.f, (left_pt + own_pt) / 100.f, own_pt / 30.f, big / 4.f, tp / 2.f, pa & 1,
                    (nx & 1) != (pv & 1), score / 100.f * late};
    memcpy(l->state, st, sizeof st);
    for (int e = 0; e < 5; e++) {
        int m = n[e];
        if (!m)
            continue;
        int bit = 1 << e, u = s->out[e] - m, lowest = 99, has_top = 0, up1[20], up2[20], c1 = 0, c2 = 0;
        for (int r = 16; r >= 0; r--) { /* higher cards and higher pairs the others may hold */
            up1[r] = c1;
            up2[r] = c2;
            int q = s->left[e][r] - mine[e][r];
            c1 += q;
            c2 += q >= 2;
        }
        int tops = 0, minept = 0, second = 0; /* cards nobody can beat, my points, mine beaten by one card only */
        for (int i = 0; i < m; i++) {
            int a = b[e][i];
            tops += !up1[OR[a]];
            minept += PT[a];
            second |= up1[OR[a]] == 1;
        }
        short p[20];
        int np = m >= 2 ? pairs(b[e], m, p) : 0, first = k;
        for (int i = 0; i < m; i++) {
            int a = b[e][i], seen = 0;
            if (OR[a] < lowest)
                lowest = OR[a];
            has_top |= !up1[OR[a]];
            for (int j = 0; j < i; j++)
                seen |= b[e][j] == a;
            if (!seen && k < LMAX) {
                one(&l->play[k], a);
                l->kind[k++] = e ? 3 : 0;
            }
        }
        for (int i = 0; i < np && k < LMAX; i++) {
            two(&l->play[k], p[i]);
            l->kind[k++] = e ? 4 : 1;
        }
        if (np >= 2 && k < LMAX) {
            int q = tractor(p, np, l->play[k].c);
            if (q) {
                l->play[k].n = q;
                l->kind[k++] = e ? 5 : 2;
            }
        }
        if (m > 1 && k < LMAX) { /* everything nobody can beat */
            int ns = 0, parts = 0;
            short *c = l->play[k].c;
            for (int i = first; i < k && l->play[i].n == 1; i++) {
                int a = l->play[i].c[0];
                if (cc[a] == 2 && !up2[OR[a]]) {
                    c[ns++] = a;
                    c[ns++] = a;
                    parts++;
                } else if (!up1[OR[a]]) {
                    c[ns++] = a;
                    parts++;
                }
            }
            if (parts > 1) {
                l->play[k].n = ns;
                l->kind[k++] = e ? 6 : 2;
            }
        }
        int r1 = e && (nx & bit) && !(nx & 1), r2 = e && (pv & bit) && !(pv & 1), rp = e && (pa & bit) && !(pa & 1);
        float of_suit[UF] = {m / 8.f, u / 20.f, r1 || r2, r1 && r2, rp, np / 2.f, ptout[e] / 20.f,
                             e ? (float)n[0] / (n[0] + ut / 3.f + 1) : (float)m / (m + u / 3.f + 1),
                             m == longest, u < 6, tops / 3.f, minept / 20.f, second};
        memcpy(l->of_suit[e], of_suit, sizeof of_suit);
        for (int j = first; j < k; j++) {
            const Mv *o = &l->play[j];
            int len = o->n, hi = 0, lo = 99, pt = 0, kind = l->kind[j], same = kind == 1 || kind == 4 || kind == 5;
            for (int i = 0; i < len; i++) {
                int a = o->c[i];
                pt += PT[a];
                if (OR[a] > hi)
                    hi = OR[a];
                if (OR[a] < lo)
                    lo = OR[a];
            }
            int over = 0;
            for (int i = 0; i < m; i++)
                over += OR[b[e][i]] > hi;
            int above = same ? up2[hi] : len == 1 ? up1[hi] : 0, sure = !above;
            float f[PF] = {hi / 12.f, pt / 10.f, above > 6 ? 1 : above / 6.f, sure, above == 1, above == 2, len == 1 && cc[o->c[0]] == 2,
                           lo == lowest, len == m, len / 4.f, dl * pt / 10.f, sure * early, sure * pt / 10.f, has_top && !sure,
                           rp * pt / 10.f, sure * u / 20.f, (m - len) / 8.f, (float)over / (m + 1), len == 1 && s->rem[o->c[0]] - cc[o->c[0]] > 0,
                           pt * score / 1000.f};
            memcpy(l->of_play[j], f, sizeof f);
            l->suit[j] = e;
        }
    }
    l->n = k;
}

/* ---- answers to one card: FS facts about the state, FU about the card's suit, FP about the card ---- */
enum { FS = 26, FU = 8, FP = 18, FF = FS + FU + FP, FK = 9, FQ = 6, FMAX = 40 };
/* kinds: 3 * plays on the table before mine (0..2) + 0 following suit, 1 discarding, 2 ruffing */
typedef struct {
    int n, one_suit, kind[FMAX], suit[FMAX];
    short card[FMAX];
    float state[FS], of_suit[5][FU], of_play[FMAX][FP];
} Answers;
static void answer_plays(const St *s, int seat, const Mv *t, int nt, int dt, int kp, int score, Answers *l) {
    const V *h = &s->h[seat];
    int ls = ES[t[0].c[0]], nh = h->n, dl = (seat & 1) == dt, bh = 3 - nt, nv = bh ? s->vo[(seat + 1) & 3] : 0, pv = bh > 1 ? s->vo[(seat + 2) & 3] : 0;
    int cc[54] = {0}, n[5] = {0}, mine[5][20] = {{0}}, np[5] = {0}, win = 0, left = 0, cw = t[0].s, we = ls, wo = OR[t[0].c[0]], pts = 0;
    short al[FMAX];
    int na = 0;
    for (int i = 0; i < nh; i++) {
        int a = h->c[i], e = ES[a];
        n[e]++;
        mine[e][OR[a]]++;
        if (!cc[a]++)
            al[na++] = a;
        else
            np[e]++;
        win += e && OR[a] >= s->top[e];
    }
    for (int a = 0; a < 54; a++)
        left += PT[a] * s->rem[a];
    for (int i = 0; i < nt; i++) {
        int a = t[i].c[0], e = ES[a], r = OR[a];
        pts += PT[a];
        if ((we && !e) || (e == we && r > wo))
            cw = t[i].s, we = e, wo = r;
    }
    int up[5][20], voided = !n[ls], ours = (cw & 1) == (seat & 1);
    for (int e = 0; e < 5; e++) {
        int c = 0;
        for (int r = 16; r >= 0; r--) {
            up[e][r] = c;
            c += s->left[e][r] - mine[e][r];
        }
    }
    int ruff1 = bh && ls && (nv >> ls & 1) && !(nv & 1), ruffp = bh > 1 && ls && (pv >> ls & 1) && !(pv & 1);
    int higher = up[we][wo], safe = !bh || (!higher && !(ruff1 && we));
    float early = nh / 25.f, late = 1 - early;
    float st[FS] = {1, early, early * early, dl, kp / 20.f, kp / 20.f * late, score / 100.f, dl * score / 100.f, pts / 10.f, !ls, ours, ours && safe,
                    wo / 12.f, ls && !we, higher > 6 ? 1 : higher / 6.f, ruff1, ruffp, n[0] / 10.f, (s->out[0] - n[0]) / 25.f, n[ls] / 8.f,
                    (s->out[ls] - n[ls]) / 20.f, win / 4.f, left / 100.f, ours * pts / 10.f, bh && (nv & 1), voided};
    memcpy(l->state, st, sizeof st);
    int k = 0, cheap[5], top_win = 99;
    for (int e = 0; e < 5; e++) {
        cheap[e] = 999;
        if (!n[e] || (!voided && e != ls))
            continue;
        int bit = 1 << e, has_top = 0;
        for (int i = 0; i < na; i++)
            if (ES[al[i]] == e)
                has_top |= !up[e][OR[al[i]]];
        float u[FU] = {n[e] / 8.f, !e, (s->out[e] - n[e]) / 20.f, has_top, n[e] == 1, np[e] / 2.f,
                       e && ((s->vo[(seat + 1) & 3] | s->vo[(seat + 3) & 3]) & bit), e && (s->vo[(seat + 2) & 3] & bit)};
        memcpy(l->of_suit[e], u, sizeof u);
    }
    for (int i = 0; i < na; i++) {
        int a = al[i], e = ES[a], r = OR[a], key = (PT[a] > 0) * 100 + r;
        if (!voided && e != ls)
            continue;
        if (key < cheap[e])
            cheap[e] = key;
        if (((!e && we) || (e == we && r > wo)) && r < top_win)
            top_win = r;
    }
    for (int i = 0; i < na && k < FMAX; i++) {
        int a = al[i], e = ES[a], r = OR[a], p = PT[a];
        if (!voided && e != ls)
            continue;
        int w = (!e && we) || (e == we && r > wo), above = up[e][r], holds = w && (!bh || (!above && !(ruff1 && e))), master = !above;
        float ab = above > 6 ? 1 : above / 6.f;
        float f[FP] = {r / 12.f, p / 10.f, w, holds, w * ab, ab, master, cc[a] == 2, (p > 0) * 100 + r == cheap[e], w && r == top_win, ours * p / 10.f,
                       (ours && safe) * p / 10.f, w * pts / 10.f, !e && r >= 12, w * r / 12.f, master * early, holds * p / 10.f, w * p / 10.f};
        memcpy(l->of_play[k], f, sizeof f);
        l->card[k] = a;
        l->suit[k] = e;
        l->kind[k++] = 3 * (nt - 1) + (!voided ? 0 : e || !ls ? 1 : 2);
    }
    l->one_suit = !voided;
    l->n = k;
}

#ifdef NETS /* networks take the place of the tables */
#include "sj_nets.h"
#else
/* ---- weights ---- */
#include "sj_tables_weights.h" /* LW, AW: of the facts; LQ, AQ: of their products (column >= row) */
#define ADD(to, q, x, m)                                                                                               \
    for (int j_ = 0; j_ < (m); j_++)                                                                                   \
        (to)[j_] += (x) * (q)[j_];
static inline __attribute__((always_inline)) float own_score(const float *Q, int dim, int at, int m, const float *w1, const float *w2, const float *f) {
    float v = 0;
    for (int i = 0; i < m; i++) {
        if (f[i] == 0)
            continue;
        float r = w1[i] + w2[i];
        const float *q = Q + (at + i) * dim + at;
        for (int j = 0; j < m; j++) /* zero below the diagonal */
            r += q[j] * f[j];
        v += r * f[i];
    }
    return v;
}
static const float NOTHING[LF + FF];
static void lead_by_table(const St *s, int seat, int dt, int kp, int score, Mv *o) {
    Leads l;
    float sum[2], more[2][LF], top = -1e30f, c = 0, w[PF]; /* the state's own score and what it adds to the weights of the other facts */
    int best = 0, last = -1;
    lead_plays(s, seat, dt, kp, score, &l);
    for (int g = 0; g < 2; g++) {
        memset(more[g], 0, sizeof more[g]);
        sum[g] = own_score(&LQ[g][0][0], LF, 0, SF, NOTHING, NOTHING, l.state);
        for (int i = 0; i < SF; i++)
            if (l.state[i] != 0)
                ADD(more[g] + SF, LQ[g][i] + SF, l.state[i], UF + PF)
    }
    for (int k = 0; k < l.n; k++) {
        int e = l.suit[k], g = e > 0;
        const float *u = l.of_suit[e], *f = l.of_play[k], *W = LW[l.kind[k]];
        if (e != last) { /* the same for the suit */
            last = e;
            c = sum[g] + own_score(&LQ[g][0][0], LF, SF, UF, more[g] + SF, NOTHING, u);
            memcpy(w, more[g] + SF + UF, sizeof w);
            for (int i = 0; i < UF; i++)
                ADD(w, LQ[g][SF + i] + SF + UF, u[i], PF)
        }
        float v = c + own_score(&LQ[g][0][0], LF, SF + UF, PF, W + SF + UF, w, f);
        for (int i = 0; i < SF; i++)
            v += W[i] * l.state[i];
        for (int i = 0; i < UF; i++)
            v += W[SF + i] * u[i];
        if (v > top) {
            top = v;
            best = k;
        }
    }
    o->n = l.play[best].n;
    memcpy(o->c, l.play[best].c, 2 * o->n);
}
static void answer_by_table(const St *s, int seat, const Mv *t, int nt, int dt, int kp, int score, Mv *o) {
    Answers l;
    float more[1][FU + FP], c = 0, w[FP], top = -1e30f; /* what the state adds to the weights of the other facts */
    int best = 0, last = -1;
    answer_plays(s, seat, t, nt, dt, kp, score, &l);
    int g = 2 * (nt - 1) + !l.one_suit;
    const float(*Q)[FF] = AQ[g];
    memset(more, 0, sizeof more);
    for (int i = 0; i < FS && l.n > 1; i++)
        if (l.state[i] != 0)
            ADD(more[0], Q[i] + FS, l.state[i], FU + FP)
    for (int k = 0; k < l.n && l.n > 1; k++) {
        int e = l.suit[k];
        const float *u = l.of_suit[e], *f = l.of_play[k], *W = AW[l.kind[k]];
        if (e != last) {
            last = e;
            c = l.one_suit ? 0 : own_score(&Q[0][0], FF, FS, FU, more[0], NOTHING, u);
            memcpy(w, more[0] + FU, sizeof w);
            for (int i = 0; i < FU; i++)
                if (u[i] != 0)
                    ADD(w, Q[FS + i] + FS + FU, u[i], FP)
        }
        float v = c + own_score(&Q[0][0], FF, FS + FU, FP, W + FS + FU, w, f);
        if (!l.one_suit) { /* otherwise the same for all candidates */
            for (int i = 0; i < FS; i++)
                v += W[i] * l.state[i];
            for (int i = 0; i < FU; i++)
                v += W[FS + i] * u[i];
        }
        if (v > top) {
            top = v;
            best = k;
        }
    }
    one(o, l.card[best]);
}
/* 0: the older rule plays (more than one card to answer) */
static int table_pick(const St *s, int seat, const Mv *t, int nt, int dt, int kp, int score, Mv *o) {
    if (!nt)
        lead_by_table(s, seat, dt, kp, score, o);
    else if (t[0].n == 1)
        answer_by_table(s, seat, t, nt, dt, kp, score, o);
    else
        return 0;
    return 1;
}
#endif
