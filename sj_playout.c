/* Shengji: plays a sampled deal to the end of the hand with the fast rule of shengji_ai_v8.py.
 *
 * shengji_ai_v8.py holds the same rule in Python (_rollout_pick_v8, _simulate_from_root_v8), which is the easier one to
 * read. Change both together: test_sj_kernel.py compares them.
 *
 * A card is its index in v4._build_alias_tables (0..53). P: PARAMS in the order of the enum. vo: bit masks of the suits
 * a seat is known to lack. rem: copies of each face not yet played. top: highest order left in each suit.
 */
#include <string.h>
typedef struct {
    int n;
    short c[40];
} V;
typedef struct {
    int n;
    int s;
    short c[40];
} Mv;
typedef struct {
    V h[4];
    int vo[4], top[5], rem[54];
} St;
/* Rare cases with three cards or more are decided by Python: kind 0 trick winner, 1 pairs owed (own pairs, led pairs).
 */
typedef int (*CB)(int kind, int nt, const int *seats, const int *lens, const short *cards, short *out);
/* Everything that depends on the trump: effective suit (0 trump), order in it, points and "is an ace" of each face. */
typedef struct {
    int es[54], ord[54], pts[54], ace[54];
    CB cb;
} Trump;
static _Thread_local const Trump *G;
#define ES G->es
#define OR G->ord
#define PT G->pts
#define AC G->ace
#define cb G->cb
enum {
    q_low,
    q_ord,
    q_master,
    q_ruff,
    q_partner,
    tempo,
    future,
    c_trump,
    c_tr_ord,
    c_level,
    c_sj,
    c_bj,
    c_ord,
    c_master,
    c_pair,
    c_short,
    late_,
    l_tractor,
    l_pair,
    l_pair_master,
    l_pair_ord,
    l_pair_trump,
    l_master,
    l_master_pts,
    l_low,
    l_low_ord,
    l_low_pts,
    l_low_len,
    l_partner_ruff,
    l_risk,
    l_trump,
    l_trump_dealer,
    l_trump_len,
    l_trump_master,
    l_keep_last
};
static int winner(const Mv *t, int n) {
    const Mv *L = t;
    if (L->n == 1 || (L->n == 2 && L->c[0] == L->c[1])) {
        int ws = L->s, we = ES[L->c[0]], wo = OR[L->c[0]];
        for (int i = 1; i < n; i++) {
            if (L->n == 2 && t[i].c[0] != t[i].c[1])
                continue;
            int a = t[i].c[0], e = ES[a], o = OR[a];
            if (we && !e) {
                ws = t[i].s;
                we = 0;
                wo = o;
            } else if (e == we && o > wo) {
                ws = t[i].s;
                wo = o;
            }
        }
        return ws;
    }
    int se[4], le[4];
    short cs[160];
    int k = 0;
    for (int i = 0; i < n; i++) {
        se[i] = t[i].s;
        le[i] = t[i].n;
        memcpy(cs + k, t[i].c, 2 * t[i].n);
        k += t[i].n;
    }
    return cb(0, n, se, le, cs, 0);
}
/* pairs sorted by (order, face) */
static int pairs(const short *c, int n, short *out) {
    int cnt[54] = {0}, m = 0;
    for (int i = 0; i < n; i++)
        if (++cnt[c[i]] == 2) {
            int a = c[i], j = m++;
            while (j > 0 && (OR[out[j - 1]] > OR[a] || (OR[out[j - 1]] == OR[a] && out[j - 1] > a))) {
                out[j] = out[j - 1];
                j--;
            }
            out[j] = a;
        }
    return m;
}
static int tractor(const short *p, int m, short *out) {
    if (m < 2)
        return 0;
    short b[16], c[16];
    int nb = 0, nc = 1, po = OR[p[0]];
    c[0] = p[0];
    for (int i = 1; i < m; i++) {
        int o = OR[p[i]];
        if (o == po)
            continue;
        if (o == po + 1)
            c[nc++] = p[i];
        else {
            if (nc > nb) {
                memcpy(b, c, 2 * nc);
                nb = nc;
            }
            c[0] = p[i];
            nc = 1;
        }
        po = o;
    }
    if (nc > nb) {
        memcpy(b, c, 2 * nc);
        nb = nc;
    }
    if (nb < 2)
        return 0;
    for (int i = 0; i < nb; i++)
        out[2 * i] = out[2 * i + 1] = b[i];
    return 2 * nb;
}
static void one(Mv *o, int c) {
    o->n = 1;
    o->c[0] = c;
}
static void two(Mv *o, int c) {
    o->n = 2;
    o->c[0] = o->c[1] = c;
}
static void isort(short *a, int n, const int *key) {
    for (int i = 1; i < n; i++) {
        short c = a[i];
        int k = key[c], j = i;
        while (j > 0 && key[a[j - 1]] > k) {
            a[j] = a[j - 1];
            j--;
        }
        a[j] = c;
    }
}
/* following two or more cards: the same as shengji_ai_v4._rollout_pick_i */
static void multi(const St *s, int seat, const Mv *t, int nt, Mv *o) {
    const V *h = &s->h[seat];
    const Mv *L = t;
    int need = L->n, ls = ES[L->c[0]];
    short in[40], ou[40];
    int ni = 0, no = 0, key[54];
    for (int i = 0; i < h->n; i++)
        if (ES[h->c[i]] == ls)
            in[ni++] = h->c[i];
        else
            ou[no++] = h->c[i];
    if (ni <= need) {
        int rem = need - ni;
        o->n = 0;
        if (!rem) {
            memcpy(o->c, in, 2 * ni);
            o->n = ni;
            return;
        }
        int pw = (winner(t, nt) & 1) == (seat & 1);
        if (!ni && !pw) {
            short tr[40];
            int n = 0;
            for (int i = 0; i < no; i++)
                if (!ES[ou[i]])
                    tr[n++] = ou[i];
            if (n >= need) {
                Mv tt[4];
                memcpy(tt, t, sizeof(Mv) * nt);
                Mv *c = &tt[nt];
                c->s = seat;
                if (need == 2 && L->c[0] == L->c[1]) {
                    short p[20];
                    int m = pairs(tr, n, p);
                    for (int i = 0; i < m; i++) {
                        two(c, p[i]);
                        if ((winner(tt, nt + 1) & 1) == (seat & 1)) {
                            *o = *c;
                            return;
                        }
                    }
                } else {
                    short p[20];
                    if (!pairs(L->c, need, p)) {
                        isort(tr, n, OR);
                        c->n = need;
                        memcpy(c->c, tr, 2 * need);
                        if ((winner(tt, nt + 1) & 1) == (seat & 1)) {
                            *o = *c;
                            return;
                        }
                    }
                }
            }
        }
        if (pw && nt == 3) {
            for (int a = 0; a < 54; a++)
                key[a] = (ES[a] ? 0 : 1) * 1000000 - PT[a] * 1000 + OR[a];
        } else {
            int cnt[54] = {0};
            for (int i = 0; i < no; i++)
                cnt[ou[i]]++;
            for (int a = 0; a < 54; a++)
                key[a] = (ES[a] ? 0 : 1) * 10000 + (PT[a] ? 1 : 0) * 1000 + (AC[a] ? 1 : 0) * 500 +
                         (cnt[a] >= 2) * 100 + OR[a];
        }
        isort(ou, no, key);
        memcpy(o->c, in, 2 * ni);
        memcpy(o->c + ni, ou, 2 * rem);
        o->n = need;
        return;
    }
    short p[20], lp[20];
    int m = pairs(in, ni, p), lm = pairs(L->c, need, lp);
    for (int a = 0; a < 54; a++)
        key[a] = (PT[a] ? 1 : 0) * 100 + OR[a];
    isort(in, ni, key);
    if (lm && m) {
        int req = lm < m ? lm : m;
        short pk[20];
        int np = 0;
        if (req >= 2) {
            int se[2] = {0, 0}, le[2] = {m, lm};
            short cs[40];
            memcpy(cs, p, 2 * m);
            memcpy(cs + m, lp, 2 * lm);
            np = cb(1, 2, se, le, cs, pk);
        } else
            pk[np++] = p[0];
        o->n = 0;
        for (int i = 0; i < np; i++) {
            o->c[o->n++] = pk[i];
            o->c[o->n++] = pk[i];
            for (int z = 0; z < 2; z++) {
                int j = 0;
                while (in[j] != pk[i])
                    j++;
                memmove(in + j, in + j + 1, 2 * (ni - j - 1));
                ni--;
            }
        }
        int r = need - o->n;
        if (r < 0)
            r = ni + r;
        for (int i = 0; i < r && i < ni; i++)
            o->c[o->n++] = in[i];
        return;
    }
    memcpy(o->c, in, 2 * need);
    o->n = need;
}
static void pick(const St *s, int seat, const Mv *t, int nt, int dt, int kp, const double *P, Mv *o) {
    const V *h = &s->h[seat];
    const int *top = s->top;
    int v1 = s->vo[(seat + 1) & 3], v2 = s->vo[(seat + 3) & 3], nh = h->n;
    if (!nt) {
        int vp = s->vo[(seat + 2) & 3], ot = !((v1 & 1) && (v2 & 1)), dl = (seat & 1) == dt;
        short b[5][40];
        int n[5] = {0};
        for (int i = 0; i < nh; i++) {
            int a = h->c[i];
            b[ES[a]][n[ES[a]]++] = a;
        }
        double bv = -1e18;
        for (int e = 0; e < 5; e++) {
            int m = n[e];
            if (!m)
                continue;
            int bit = 1 << e, tp = top[e];
            double base = 0;
            if (!e)
                base = P[l_trump] + (dl ? P[l_trump_dealer] : 0) + P[l_trump_len] * m;
            else if (ot && (((v1 & bit) && !(v1 & 1)) || ((v2 & bit) && !(v2 & 1))))
                base = P[l_risk];
            int hi = b[e][0], lo = hi, lk = (PT[lo] > 0) * 100 + OR[lo];
            for (int i = 0; i < m; i++) {
                int a = b[e][i], k = (PT[a] > 0) * 100 + OR[a];
                if (OR[a] > OR[hi])
                    hi = a;
                if (k < lk) {
                    lk = k;
                    lo = a;
                }
            }
            if (m >= 2) {
                short p[20];
                int np = pairs(b[e], m, p);
                if (np) {
                    if (np >= 2) {
                        short tc[40];
                        int k = tractor(p, np, tc);
                        if (k) {
                            double v = base + P[l_tractor] + k;
                            if (v > bv) {
                                bv = v;
                                o->n = k;
                                memcpy(o->c, tc, 2 * k);
                            }
                        }
                    }
                    int po = OR[p[np - 1]];
                    double v = base + P[l_pair] + P[l_pair_ord] * po / 12.0;
                    if (po >= tp)
                        v += P[l_pair_master];
                    if (!e)
                        v += P[l_pair_trump];
                    if (v > bv) {
                        bv = v;
                        two(o, p[np - 1]);
                    }
                }
            }
            if (OR[hi] >= tp) {
                double v = base + (e ? P[l_master] : P[l_trump_master]) + P[l_master_pts] * PT[hi];
                if (!e && nh > 1 && nh <= 4 && kp >= 10)
                    v -= P[l_keep_last];
                if (v > bv) {
                    bv = v;
                    one(o, hi);
                }
            }
            double v = base + P[l_low] + P[l_low_ord] * OR[lo] / 12.0 + P[l_low_pts] * PT[lo] + P[l_low_len] * m;
            if (e && (vp & bit) && !(vp & 1))
                v += P[l_partner_ruff];
            if (v > bv) {
                bv = v;
                one(o, lo);
            }
        }
        return;
    }
    if (t[0].n > 1) {
        multi(s, seat, t, nt, o);
        return;
    }
    int ls = ES[t[0].c[0]];
    short in[40];
    int ni = 0;
    for (int i = 0; i < nh; i++)
        if (ES[h->c[i]] == ls)
            in[ni++] = h->c[i];
    if (ni == 1) {
        one(o, in[0]);
        return;
    }
    int vd = !ni;
    if (vd) {
        memcpy(in, h->c, 2 * nh);
        ni = nh;
    }
    int cw = t[0].s, we = ls, wo = OR[t[0].c[0]], pts = 0;
    for (int i = 0; i < nt; i++) {
        int a = t[i].c[0], e = ES[a], r = OR[a];
        pts += PT[a];
        if ((we && !e) || (e == we && r > wo)) {
            cw = t[i].s;
            we = e;
            wo = r;
        }
    }
    int ours = (cw & 1) == (seat & 1), bh = 3 - nt, bit = 1 << ls, rf = bh && ls && (v1 & bit) && !(v1 & 1),
        pb = bh >= 2;
#define SURV(e, r)                                                                                                     \
    (!bh ? 1.0                                                                                                         \
         : (((r) >= top[e] ? P[q_master] : P[q_low] + P[q_ord] * (r) / (double)(top[e] ? top[e] : 1)) *                \
            ((rf && (e)) ? P[q_ruff] : 1.0)))
    double held = ours ? SURV(we, wo) : 0;
    if (!ours && pb)
        held = P[q_partner];
    else if (ours && pb)
        held += (1 - held) * P[q_partner];
    double stake = pts + P[tempo] + (bh ? P[future] : 0), lt = nh <= 5 ? P[late_] : 1.0;
    if (nh <= 4)
        stake += kp * 0.5;
    int cnt[5] = {0}, cc[54] = {0};
    for (int i = 0; i < ni; i++) {
        cc[in[i]]++;
        if (vd)
            cnt[ES[in[i]]]++;
    }
    int bc = in[0], seen = -1;
    double bv = -1e18;
    for (int i = 0; i < ni; i++) {
        int a = in[i];
        if (a == seen)
            continue;
        seen = a;
        int e = ES[a], r = OR[a], p = PT[a];
        double w;
        if ((!e && we) || (e == we && r > wo)) {
            w = SURV(e, r);
            if (pb)
                w += (1 - w) * P[q_partner];
            if (ours && w < held)
                w = held;
        } else
            w = held;
        double pr;
        if (!e)
            pr = P[c_trump] * (ls ? 1 : 0) + (r == 15   ? P[c_bj]
                                              : r == 14 ? P[c_sj]
                                              : r >= 12 ? P[c_level]
                                                        : P[c_tr_ord] * r / 12.0);
        else {
            pr = P[c_ord] * r / 12.0 + (r >= top[e] ? P[c_master] : 0);
            if (vd)
                pr += P[c_short] * cnt[e];
        }
        if (cc[a] > 1)
            pr += P[c_pair];
        double v = w * stake + (2 * w - 1) * p - pr * lt;
        if (v > bv) {
            bv = v;
            bc = a;
        }
    }
    one(o, bc);
}
static void consume(St *s, int seat, const Mv *m) {
    V *h = &s->h[seat];
    for (int i = 0; i < m->n; i++) {
        int a = m->c[i], j = 0;
        while (h->c[j] != a)
            j++;
        memmove(h->c + j, h->c + j + 1, 2 * (h->n - j - 1));
        h->n--;
        if (--s->rem[a] == 0) {
            int e = ES[a];
            if (OR[a] >= s->top[e]) {
                int b = -1;
                for (int x = 0; x < 54; x++)
                    if (ES[x] == e && s->rem[x] > 0 && OR[x] > b)
                        b = OR[x];
                s->top[e] = b;
            }
        }
    }
}
/* Seat `seat` plays `root` (or, with nroot 0, what the rule plays); then the rule plays to the end.
 Returns the defenders' points; the last lead goes to `last` (for the kitty multiplier, done by the caller). */
int playout(const Trump *trump, const short *hands, const int *nhand, const int *nt0, const int *tseat, const int *tlen,
            const short *tcards, const short *root, int nroot, const int *vo, const int *rem, const int *top, int ds,
            int seat, int dt, int kp, const double *P, short *last, int *nlast, int *lw) {
    G = trump;
    St s;
    const short *q = hands;
    for (int i = 0; i < 4; i++) {
        s.h[i].n = nhand[i];
        memcpy(s.h[i].c, q, 2 * nhand[i]);
        q += nhand[i];
        s.vo[i] = vo[i];
    }
    memcpy(s.rem, rem, sizeof s.rem);
    memcpy(s.top, top, sizeof s.top);
    Mv t[4];
    int nt = *nt0;
    q = tcards;
    for (int i = 0; i < nt; i++) {
        t[i].s = tseat[i];
        t[i].n = tlen[i];
        memcpy(t[i].c, q, 2 * tlen[i]);
        q += tlen[i];
    }
    int cur = seat, first = nroot > 0;
    *lw = seat;
    *nlast = 0;
    while (s.h[cur].n) {
        Mv *m = &t[nt];
        if (first) {
            m->n = nroot;
            memcpy(m->c, root, 2 * nroot);
            first = 0;
        } else
            pick(&s, cur, t, nt, dt, kp, P, m);
        m->s = cur;
        if (nt) {
            int ls = ES[t[0].c[0]];
            for (int i = 0; i < m->n; i++)
                if (ES[m->c[i]] != ls) {
                    s.vo[cur] |= 1 << ls;
                    break;
                }
        }
        consume(&s, cur, m);
        nt++;
        cur = (cur + 1) & 3;
        if (nt == 4) {
            int w = winner(t, 4);
            *lw = w;
            *nlast = t[0].n;
            memcpy(last, t[0].c, 2 * t[0].n);
            if ((w & 1) != dt)
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < t[i].n; j++)
                        ds += PT[t[i].c[j]];
            nt = 0;
            cur = w;
        }
    }
    return ds;
}
/* the rule's own play for seat `seat`; returns the number of cards */
int choose(const Trump *trump, const short *hand, int nhand, int nt, const int *tseat, const int *tlen,
           const short *tcards, const int *vo, const int *top, int seat, int dt, int kp, const double *P, short *out) {
    G = trump;
    St s;
    memset(&s, 0, sizeof s);
    s.h[seat].n = nhand;
    memcpy(s.h[seat].c, hand, 2 * nhand);
    memcpy(s.vo, vo, sizeof s.vo);
    memcpy(s.top, top, sizeof s.top);
    Mv t[4], o;
    for (int i = 0; i < nt; i++) {
        t[i].s = tseat[i];
        t[i].n = tlen[i];
        memcpy(t[i].c, tcards, 2 * tlen[i]);
        tcards += tlen[i];
    }
    pick(&s, seat, t, nt, dt, kp, P, &o);
    memcpy(out, o.c, 2 * o.n);
    return o.n;
}
