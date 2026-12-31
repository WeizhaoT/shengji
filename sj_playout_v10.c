/* Shengji: plays a sampled deal to the end of the hand with the fast rule of shengji_ai_v10.py.
 *
 * Grown out of sj_playout.c (shengji_ai_v8's rule), which stays as it is for the older versions. New here:
 *   - Two or more cards are answered like single cards: the chance to win times the stake, plus points, minus the price of
 *     the cards. The old rule always gave its lowest pair, and gave no points to a partner who was sure to win.
 *   - A ruff is safe while the next seat can still follow suit; only if that seat may be void too is a higher trump worth it.
 *   - Leads: several cards that nobody can beat are thrown together, and the lowest pair is considered besides the highest.
 *   - Having winners to cash makes the next lead worth more.
 *
 * The rule uses only what the seat may know. test_sj_v10.py checks that its plays are legal and that tricks go to the seat
 * the engine names. With `end_cards` (shengji_ai_v12.py) the last tricks are solved instead, with all cards seen. sj_playout_net.c
 * includes this file with NETWORK defined: then a small network plays.
 *
 * A card is its index in v4._build_alias_tables (0..53). P: WEIGHTS of shengji_ai_v10.py in the order of the enum. vo: bit masks
 * of the suits a seat is known to lack. rem: copies of each face not yet played. top: highest order left in each suit.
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
    int left[5][20], out[5]; /* cards not yet played: by suit and order, by suit */
#ifdef NETWORK
    float own[4][MAX1], all[MAX1], buried[MAX1]; /* what the hands add to the network's first layer */
#endif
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
enum { /* in card points unless it says a chance */
    q_low,
    q_ord,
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
    l_keep_last,
    m_beat,  /* chance that the next seat beats a pair, for each higher pair that may be out */
    m_beat0, /* the same, whatever is out */
    m_ruff,  /* chance that a void seat ruffs a pair */
    m_partner, /* chance that the partner behind still wins a pair */
    m_long,  /* chance that three or more cards stand */
    m_price, /* price of the cards, against single cards */
    m_ruffpair,
    s_void,  /* the next seat may lack the led suit: s_void x (2/3)^(cards of it still out) */
    s_high,  /* each higher card out lowers the chance to hold by this factor */
    s_over,  /* chance to be overruffed by a void seat, for a low trump */
    l_pv,    /* lead: chance that the next seat ruffs */
    l_throw, /* lead: several cards nobody can beat */
    l_throw_n,
    l_pair_low, /* lead: a pair that higher pairs can beat, for each */
    l_cost,  /* lead: share of the price of a card */
    t_mine,  /* value of the lead for each side-suit card of mine that nobody can beat */
    t_kitty, /* share of the kitty's points at stake in the last tricks */
    l_tr_adv,  /* trump leads: my trumps against a third of those out */
    l_tr_kitty,/* trump leads: points in the kitty */
    l_single,  /* low lead that empties a suit while I hold trumps */
    l_low_out, /* low side lead: cards of the suit still out */
    l_dl_low,  /* low side lead by the dealer's team */
    end_cards, /* from this many cards in hand on (at most 4) the deal is solved instead of played by the rule; 0: never */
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
    /* a throw or a tractor: whoever answers with as many pairs, all in the led suit or all trumps, can win */
    int need = L->n, ls = ES[L->c[0]], lp = 0, lpo[20], ws = L->s, bt = 0, bk = -1, tr = 0, may = 0;
    for (int i = 0; i < n; i++) {
        int in = 1, tp = 1, hi = -1, np = 0, hp = -1;
        for (int j = 0; j < need; j++) {
            int a = t[i].c[j];
            in &= ES[a] == ls;
            tp &= !ES[a];
            if (OR[a] > hi)
                hi = OR[a];
            for (int k = 0; k < j; k++)
                if (t[i].c[k] == a) {
                    if (!i)
                        lpo[np] = OR[a];
                    np++;
                    if (OR[a] > hp)
                        hp = OR[a];
                }
        }
        if (!i) {
            lp = np;
            bk = lp ? hp : hi;
            for (int j = 0; j < np; j++)
                for (int k = 0; k < np; k++)
                    tr |= lpo[j] == lpo[k] + 1;
            continue;
        }
        if ((!in && !(ls && tp)) || np < lp)
            continue;
        may = 1;
        int f = ls && tp, key = lp ? hp : hi;
        if (f > bt || (f == bt && key > bk)) {
            bt = f;
            bk = key;
            ws = t[i].s;
        }
    }
    if (!tr || !may)
        return ws;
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
/* what a card costs to give up */
static double cost(int a, int n_same, int n_suit, int vd, int ls, const int *top, const double *P) {
    int e = ES[a], r = OR[a];
    double pr;
    if (!e)
        pr = P[c_trump] * (ls ? 1 : 0) + (r == 15 ? P[c_bj] : r == 14 ? P[c_sj] : r >= 12 ? P[c_level] : P[c_tr_ord] * r / 12.0);
    else {
        pr = P[c_ord] * r / 12.0 + (r >= top[e] ? P[c_master] : 0);
        if (vd)
            pr += P[c_short] * n_suit;
    }
    return pr + (n_same > 1 ? P[c_pair] : 0);
}
/* side-suit cards of mine that nobody can beat */
static int winners(const St *s, const V *h) {
    int k = 0;
    for (int i = 0; i < h->n; i++) {
        int a = h->c[i];
        k += ES[a] && OR[a] >= s->top[ES[a]];
    }
    return k > 4 ? 4 : k;
}
/* following two or more cards. Decides like the rule for single cards: chance to win x stake + points - price. */
static void follow_many(const St *s, int seat, const Mv *t, int nt, int kp, const double *P, Mv *o) {
    const V *h = &s->h[seat];
    const Mv *L = t;
    const int *top = s->top;
    int need = L->n, ls = ES[L->c[0]], same = need == 2 && L->c[0] == L->c[1], bh = 3 - nt, nh = h->n;
    short in[40], ou[40];
    int ni = 0, no = 0, cc[54] = {0}, cnt[5] = {0}, mine[5][20] = {{0}};
    for (int i = 0; i < nh; i++) {
        int a = h->c[i];
        mine[ES[a]][OR[a]]++;
        cc[a]++;
        cnt[ES[a]]++;
        if (ES[a] == ls)
            in[ni++] = a;
        else
            ou[no++] = a;
    }
    if (ni == need) {
        o->n = ni;
        memcpy(o->c, in, 2 * ni);
        return;
    }
    int w0 = winner(t, nt), ours = (w0 & 1) == (seat & 1), pb = bh >= 2, pts = 0, we = ls, wo = 0;
    for (int i = 0; i < nt; i++) {
        for (int j = 0; j < t[i].n; j++)
            pts += PT[t[i].c[j]];
        if (t[i].s == w0)
            we = ES[t[i].c[0]], wo = OR[t[i].c[0]];
    }
    int v1 = s->vo[(seat + 1) & 3], rf = bh && ls && (v1 >> ls & 1) && !(v1 & 1);
    double lt = (nh <= 5 ? P[late_] : 1.0) * P[m_price], stake = pts + P[tempo] + P[t_mine] * winners(s, h) + (bh ? P[future] : 0) + (nh <= 4 + need ? kp * P[t_kitty] : 0);
#define HOLD(e, r, x)                                                                                                  \
    do {                                                                                                               \
        double q_ = 1;                                                                                                 \
        if (bh) {                                                                                                      \
            if (same) {                                                                                                \
                int k_ = 0;                                                                                            \
                for (int f = (r) + 1; f < 16; f++)                                                                     \
                    k_ += s->left[e][f] - mine[e][f] >= 2;                                                             \
                q_ = k_ ? 1 - P[m_beat0] - P[m_beat] * k_ : 1;                                                         \
                if (q_ < .1)                                                                                           \
                    q_ = .1;                                                                                           \
                if (rf && (e))                                                                                         \
                    q_ *= 1 - P[m_ruff];                                                                               \
            } else                                                                                                     \
                q_ = P[m_long];                                                                                        \
        }                                                                                                              \
        x = q_;                                                                                                        \
    } while (0)
    double held = 0, back = pb ? (same ? P[m_partner] : 0) : 0;
    if (ours)
        HOLD(we, wo, held);
    held += (1 - held) * back;
    short pin[20];
    int m = ni ? pairs(in, ni, pin) : 0;
    if (same && m) { /* a pair must be answered by a pair */
        double bv = -1e18;
        int b = pin[0];
        for (int i = 0; i < m; i++) {
            int a = pin[i];
            double w = held;
            if (we == ls && OR[a] > wo) {
                HOLD(ls, OR[a], w);
                w += (1 - w) * back;
                if (ours && w < held)
                    w = held;
            }
            double v = w * stake + (2 * w - 1) * 2 * PT[a] - 2 * cost(a, 1, 0, 0, ls, top, P) * lt;
            if (v > bv)
                bv = v, b = a;
        }
        two(o, b);
        return;
    }
    int take = 0;
    o->n = 0;
    short *from = ou;
    int nf = no, vd = 1;
    if (ni < need) {
        memcpy(o->c, in, 2 * ni);
        o->n = ni;
    } else {
        from = in;
        nf = ni;
        vd = 0;
        short lp[20], pk[20];
        int lm = pairs(L->c, need, lp), np = 0;
        if (lm && m) {
            int req = lm < m ? lm : m;
            if (req >= 2) {
                int se[2] = {0, 0}, le[2] = {m, lm};
                short cs[40];
                memcpy(cs, pin, 2 * m);
                memcpy(cs + m, lp, 2 * lm);
                np = cb(1, 2, se, le, cs, pk);
            } else {
                double bv = -1e18;
                for (int i = 0; i < m; i++) {
                    double v = (2 * held - 1) * PT[pin[i]] - cost(pin[i], 1, 0, 0, ls, top, P) * lt;
                    if (v > bv)
                        bv = v, pk[0] = pin[i];
                }
                np = 1;
            }
            for (int i = 0; i < np && o->n + 2 <= need; i++) {
                o->c[o->n++] = pk[i];
                o->c[o->n++] = pk[i];
                cc[pk[i]] = 0;
                for (int z = 0; z < 2; z++) {
                    int j = 0;
                    while (in[j] != pk[i])
                        j++;
                    memmove(in + j, in + j + 1, 2 * (nf - j - 1));
                    nf--;
                }
            }
        }
    }
    take = need - o->n;
    double val[40], plain = 0;
    for (int i = 0; i < nf; i++) {
        int a = from[i];
        val[i] = (2 * held - 1) * PT[a] - cost(a, cc[a], cnt[ES[a]], vd, ls, top, P) * lt;
    }
    int used[40] = {0};
    short got[40];
    for (int k = 0; k < take; k++) {
        int b = -1;
        for (int i = 0; i < nf; i++)
            if (!used[i] && (b < 0 || val[i] > val[b]))
                b = i;
        used[b] = 1;
        got[k] = from[b];
        plain += val[b];
        cnt[ES[from[b]]]--;
    }
    plain += held * stake;
    if (!ni && ls) { /* ruff */
        short tr[40], p[20];
        int n = 0;
        for (int i = 0; i < no; i++)
            if (!ES[ou[i]])
                tr[n++] = ou[i];
        double bv = plain;
        if (same) {
            int k = pairs(tr, n, p);
            for (int i = 0; i < k; i++) {
                int a = p[i];
                if (we || OR[a] > wo) {
                    double w;
                    HOLD(0, OR[a], w);
                    w += (1 - w) * back;
                    if (ours && w < held)
                        w = held;
                    double v = w * stake + (2 * w - 1) * 2 * PT[a] - 2 * cost(a, 1, 0, 0, ls, top, P) * lt - P[m_ruffpair];
                    if (v > bv) {
                        bv = v;
                        two(o, a);
                    }
                }
            }
            if (bv > plain)
                return;
        } else if (n >= need && !pairs(L->c, need, p)) {
            Mv tt[4];
            memcpy(tt, t, sizeof(Mv) * nt);
            Mv *c = &tt[nt];
            int key[54];
            for (int a = 0; a < 54; a++)
                key[a] = (PT[a] > 0) * 2 + OR[a];
            isort(tr, n, key);
            c->s = seat;
            c->n = need;
            memcpy(c->c, tr, 2 * need);
            if (winner(tt, nt + 1) == seat) {
                double w = P[m_long], v;
                if (ours && w < held)
                    w = held;
                v = w * stake;
                for (int i = 0; i < need; i++)
                    v += (2 * w - 1) * PT[tr[i]] - cost(tr[i], cc[tr[i]], 0, 1, ls, top, P) * lt;
                if (v > bv) {
                    *o = *c;
                    return;
                }
            }
        }
    }
    memcpy(o->c + o->n, got, 2 * take);
    o->n = need;
}
static void count(St *s) {
    memset(s->left, 0, sizeof s->left);
    memset(s->out, 0, sizeof s->out);
    for (int a = 0; a < 54; a++) {
        s->left[ES[a]][OR[a]] += s->rem[a];
        s->out[ES[a]] += s->rem[a];
    }
}
static double power(double x, int n) {
    double r = 1;
    while (n-- > 0)
        r *= x;
    return r;
}
/* leads */
static void lead(const St *s, int seat, int dt, int kp, const double *P, Mv *o) {
    const V *h = &s->h[seat];
    const int *top = s->top;
    int v1 = s->vo[(seat + 1) & 3], v2 = s->vo[(seat + 3) & 3], vp = s->vo[(seat + 2) & 3], nh = h->n, ot = !((v1 & 1) && (v2 & 1)), dl = (seat & 1) == dt;
    short b[5][40];
    int n[5] = {0}, cc[54] = {0};
    for (int i = 0; i < nh; i++) {
        int a = h->c[i];
        b[ES[a]][n[ES[a]]++] = a;
        cc[a]++;
    }
    double bv = -1e18;
    int ut = s->out[0] - n[0]; /* trumps the others may hold */
    for (int e = 0; e < 5; e++) {
        int m = n[e];
        if (!m)
            continue;
        int bit = 1 << e, tp = top[e], u = s->out[e] - m;
        double base = 0, risk = 0;
        if (!e)
            base = P[l_trump] + (dl ? P[l_trump_dealer] : 0) + P[l_trump_len] * m + P[l_tr_adv] * (m - u / 3.) + P[l_tr_kitty] * kp / 10.;
        else if (ot && ut) {
            if (((v1 & bit) && !(v1 & 1)) || ((v2 & bit) && !(v2 & 1)))
                base = P[l_risk];
            else
                risk = P[l_pv] * power(2 / 3., u);
        }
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
        int out_top = -1, out_pair = -1, mine[20] = {0}; /* highest card and highest pair the others may hold */
        for (int i = 0; i < m; i++)
            mine[OR[b[e][i]]]++;
        for (int r = 15; r >= 0 && out_pair < 0; r--) {
            int k = s->left[e][r] - mine[r];
            if (k && out_top < 0)
                out_top = r;
            if (k >= 2)
                out_pair = r;
        }
#define TRY(val, len, from)                                                                                            \
    do {                                                                                                               \
        double v_ = (val);                                                                                             \
        if (v_ > bv) {                                                                                                 \
            bv = v_;                                                                                                   \
            o->n = (len);                                                                                              \
            memcpy(o->c, from, 2 * (len));                                                                             \
        }                                                                                                              \
    } while (0)
        short p[20], two_[2];
        int np = m >= 2 ? pairs(b[e], m, p) : 0;
        if (np >= 2) {
            short tc[40];
            int k = tractor(p, np, tc);
            if (k)
                TRY(base + risk + P[l_tractor] + k, k, tc);
        }
        for (int i = 0; i < np; i++) {
            int po = OR[p[i]], k = 0;
            if (i && i < np - 1)
                continue; /* the lowest and the highest */
            for (int f = po + 1; f <= out_pair; f++)
                k += s->left[e][f] - mine[f] >= 2;
            two_[0] = two_[1] = p[i];
            TRY(base + risk + P[l_pair] + P[l_pair_ord] * po / 12.0 + (k ? P[l_pair_low] * k : P[l_pair_master]) + (e ? 0 : P[l_pair_trump]) - P[l_cost] * 2 * cost(p[i], 1, 0, 0, e, top, P), 2, two_);
        }
        short sure[40];
        int ns = 0, parts = 0;
        for (int i = 0; i < m; i++) {
            int a = b[e][i], first = 1;
            for (int j = 0; j < i; j++)
                first &= b[e][j] != a;
            if (!first)
                continue;
            if (cc[a] == 2 && OR[a] >= out_pair) {
                sure[ns++] = a;
                sure[ns++] = a;
                parts++;
            } else if (OR[a] >= out_top) {
                sure[ns++] = a;
                parts++;
            }
        }
        if (parts > 1)
            TRY(base + risk + P[l_throw] + P[l_throw_n] * ns, ns, sure);
        if (OR[hi] >= tp) {
            short c1 = hi;
            TRY(base + risk + (e ? P[l_master] : P[l_trump_master]) + P[l_master_pts] * PT[hi] - (!e && nh > 1 && nh <= 4 && kp >= 10 ? P[l_keep_last] : 0) - P[l_cost] * cost(hi, cc[hi], 0, 0, e, top, P), 1, &c1);
        }
        short c2 = lo;
        TRY(base + P[l_low] + P[l_low_ord] * OR[lo] / 12.0 + P[l_low_pts] * PT[lo] + P[l_low_len] * m + (e && (vp & bit) && !(vp & 1) ? P[l_partner_ruff] : 0) + (e ? P[l_low_out] * u / 8. + (m == 1 && n[0] ? P[l_single] : 0) + (dl ? P[l_dl_low] : 0) : 0) - P[l_cost] * cost(lo, cc[lo], 0, 0, e, top, P), 1, &c2);
    }
}
/* following a single card */
static void follow_one(const St *s, int seat, const Mv *t, int nt, int kp, const double *P, Mv *o) {
    const V *h = &s->h[seat];
    const int *top = s->top;
    int ls = ES[t[0].c[0]], nh = h->n, ni = 0, v1 = s->vo[(seat + 1) & 3];
    short in[40];
    for (int i = 0; i < nh; i++)
        if (ES[h->c[i]] == ls)
            in[ni++] = h->c[i];
    if (ni == 1) {
        one(o, in[0]);
        return;
    }
    int vd = !ni, own = ni;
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
    int ours = (cw & 1) == (seat & 1), bh = 3 - nt, pb = bh >= 2, cnt[5] = {0}, cc[54] = {0}, mine[5][20] = {{0}};
    for (int i = 0; i < nh; i++)
        mine[ES[h->c[i]]][OR[h->c[i]]]++;
    double pv = !ls || (v1 & 1) ? 0 : (v1 >> ls & 1) ? 1 : P[s_void] * power(2 / 3., s->out[ls] - own); /* the next seat ruffs */
    if (pv > 1)
        pv = 1;
#define KEEP(e, r, x)                                                                                                  \
    do {                                                                                                               \
        if (!bh)                                                                                                       \
            x = 1;                                                                                                     \
        else {                                                                                                         \
            int k_ = 0;                                                                                                \
            for (int q_ = (r) + 1; q_ < 16; q_++)                                                                      \
                k_ += s->left[e][q_] - mine[e][q_];                                                                    \
            double b_ = k_ ? (P[q_low] + P[q_ord]) * power(P[s_high], k_ - 1) : 1;                                     \
            if ((e) && (v1 >> (e) & 1))                                                                                \
                b_ = 1;                                                                                                \
            if (e)                                                                                                     \
                x = b_ * (1 - pv * (1 - P[q_ruff]));                                                                   \
            else if (ls)                                                                                               \
                x = 1 - pv * (k_ ? P[s_over] * (1 - power(P[s_high], k_)) : 0);                                        \
            else                                                                                                       \
                x = b_;                                                                                                \
        }                                                                                                              \
    } while (0)
    double held = 0;
    if (ours)
        KEEP(we, wo, held);
    if (pb)
        held += (1 - held) * P[q_partner];
    double stake = pts + P[tempo] + P[t_mine] * winners(s, h) + (bh ? P[future] : 0), lt = nh <= 5 ? P[late_] : 1.0;
    if (nh <= 4)
        stake += kp * P[t_kitty];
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
        double w = held;
        if ((!e && we) || (e == we && r > wo)) {
            KEEP(e, r, w);
            if (pb)
                w += (1 - w) * P[q_partner];
            if (ours && w < held)
                w = held;
        }
        double v = w * stake + (2 * w - 1) * p - cost(a, cc[a], cnt[e], vd, ls, top, P) * lt;
        if (v > bv) {
            bv = v;
            bc = a;
        }
    }
    one(o, bc);
}
#ifdef NETWORK
#include "sj_playout_net.h"
#elif defined TABLES
#include "sj_tables.h"
#define net_start(s)
#define net_remove(s, seat, card)
#define net_pick(s, seat, t, nt, score, o, value) table_pick(s, seat, t, nt, dt, kp, score, o)
#else
#define net_start(s)
#define net_remove(s, seat, card)
#define net_pick(s, seat, t, nt, score, o, value) 0
#endif
static void pick(const St *s, int seat, const Mv *t, int nt, int dt, int kp, const double *P, Mv *o) {
    if (!nt)
        lead(s, seat, dt, kp, P, o);
    else if (t[0].n > 1)
        follow_many(s, seat, t, nt, kp, P, o);
    else
        follow_one(s, seat, t, nt, kp, P, o);
}
static void consume(St *s, int seat, const Mv *m) {
    V *h = &s->h[seat];
    for (int i = 0; i < m->n; i++) {
        int a = m->c[i], j = 0;
        net_remove(s, seat, a);
        while (h->c[j] != a)
            j++;
        memmove(h->c + j, h->c + j + 1, 2 * (h->n - j - 1));
        h->n--;
        s->left[ES[a]][OR[a]]--;
        s->out[ES[a]]--;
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
/* The last tricks of a deal, solved: every seat sees all cards and plays its best. With at most four cards a hand there is no choice
 * in answering a tractor, so the rules for that are not needed. */
#define END 4
typedef struct {
    int n;
    short c[END]; /* sorted by face */
} Few;
static int kitty_factor(const Mv *led) { /* kitty_multiplier in shengji_engine.py, for at most four cards */
    short p[20], tc[40];
    int m = pairs(led->c, led->n, p);
    return m > 1 && tractor(p, m, tc) ? 8 : m ? 4 : 2;
}
static int few_leads(const Few *h, int seat, Mv *out) {
    const Few *me = &h[seat];
    int k = 0;
    for (int i = 0; i < me->n; i++) {
        int a = me->c[i];
        if (i && me->c[i - 1] == a)
            continue;
        if (i + 1 < me->n && me->c[i + 1] == a)
            two(&out[k++], a);
        one(&out[k++], a);
    }
    for (int e = 0; e < 5; e++) { /* a tractor, and everything in a suit that nobody can beat */
        short in[END], p[20], tc[40];
        int m = 0, top1 = -1, top2 = -1;
        for (int i = 0; i < me->n; i++)
            if (ES[me->c[i]] == e)
                in[m++] = me->c[i];
        if (m < 2)
            continue;
        int np = pairs(in, m, p), run = np > 1 ? tractor(p, np, tc) : 0;
        if (run) {
            out[k].n = run;
            memcpy(out[k++].c, tc, 2 * run);
        }
        for (int q = 1; q < 4; q++) {
            const Few *o = &h[(seat + q) & 3];
            for (int i = 0; i < o->n; i++)
                if (ES[o->c[i]] == e) {
                    if (OR[o->c[i]] > top1)
                        top1 = OR[o->c[i]];
                    if (i + 1 < o->n && o->c[i + 1] == o->c[i] && OR[o->c[i]] > top2)
                        top2 = OR[o->c[i]];
                }
        }
        Mv *t = &out[k];
        int parts = 0;
        t->n = 0;
        for (int i = 0; i < m; i++) {
            int same = i + 1 < m && in[i + 1] == in[i];
            if (same && OR[in[i]] >= top2) {
                t->c[t->n++] = in[i];
                t->c[t->n++] = in[i++];
                parts++;
            } else if (OR[in[i]] >= top1) {
                t->c[t->n++] = in[i];
                parts++;
            }
        }
        k += parts > 1 && t->n != run;
    }
    return k;
}
static int few_answers(const Few *me, const Mv *led, Mv *out) {
    int need = led->n, ls = ES[led->c[0]], in = 0, own = 0, k = 0;
    short p[20], q[20], cs[END];
    for (int i = 0; i < me->n; i++)
        if (ES[me->c[i]] == ls)
            cs[in++] = me->c[i];
    own = pairs(cs, in, p);
    if (in >= need) {
        int asked = pairs(led->c, need, q);
        own = own < asked ? own : asked;
    } else
        own = 0;
    for (int set = 1; set < 1 << me->n; set++) {
        Mv *m = &out[k];
        int f = 0, ok = 1;
        m->n = 0;
        for (int i = 0; i < me->n && ok; i++) {
            if (set >> i & 1) {
                m->c[m->n++] = me->c[i];
                f += ES[me->c[i]] == ls;
            } else
                ok = !(i + 1 < me->n && me->c[i + 1] == me->c[i] && set >> (i + 1) & 1); /* of two equal cards the first one */
        }
        if (ok && m->n == need && f == (in < need ? in : need) && (!own || pairs(m->c, need, q) >= own))
            k++;
    }
    return k;
}
/* The defenders' points at the end, kitty included; they want many, the dealer's team few. */
static int solve_few(const Few *h, Mv *t, int nt, int cur, int dt, int kp, int ds, int lo, int hi) {
    Mv moves[24], fresh[4];
    int over = 0;
    while (nt < 4 && h[cur].n == 1 && (!nt || t[0].n == 1)) { /* the last trick plays itself */
        one(&t[nt], h[cur].c[0]);
        t[nt++].s = cur;
        cur = (cur + 1) & 3;
        over = 1;
    }
    if (nt == 4) {
        int w = winner(t, 4);
        over |= !h[w].n;
        if ((w & 1) != dt) {
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < t[i].n; j++)
                    ds += PT[t[i].c[j]];
            if (over)
                ds += kp * kitty_factor(t);
        }
        if (over)
            return ds;
        cur = w;
        nt = 0;
        t = fresh; /* the caller still needs the old trick */
    }
    int n = nt ? few_answers(&h[cur], t, moves) : few_leads(h, cur, moves), up = (cur & 1) != dt, best = up ? -1 : 1 << 20;
    for (int i = 0; i < n; i++) {
        Few g[4];
        memcpy(g, h, sizeof g);
        Few *me = &g[cur];
        for (int j = 0; j < moves[i].n; j++) {
            int k = 0;
            while (me->c[k] != moves[i].c[j])
                k++;
            memmove(me->c + k, me->c + k + 1, 2 * (me->n - k - 1));
            me->n--;
        }
        moves[i].s = cur;
        t[nt] = moves[i];
        int v = solve_few(g, t, nt + 1, (cur + 1) & 3, dt, kp, ds, lo, hi);
        if (up ? v > best : v < best)
            best = v;
        if (up && best > lo)
            lo = best;
        if (!up && best < hi)
            hi = best;
        if (lo >= hi)
            break;
    }
    return best;
}
static int solve_end(const St *s, const Mv *trick, int nt, int cur, int dt, int kp, int ds) {
    Few h[4];
    Mv t[4];
    int key[54];
    memcpy(t, trick, sizeof(Mv) * nt);
    for (int a = 0; a < 54; a++)
        key[a] = a;
    for (int i = 0; i < 4; i++) {
        h[i].n = s->h[i].n;
        memcpy(h[i].c, s->h[i].c, 2 * h[i].n);
        isort(h[i].c, h[i].n, key);
    }
    return solve_few(h, t, nt, cur, dt, kp, ds, -1, 1 << 20);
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
    count(&s);
    net_start(&s);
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
        if (!first && s.h[cur].n <= P[end_cards]) {
            *nlast = 0; /* the kitty is already counted */
            return solve_end(&s, t, nt, cur, dt, kp, ds);
        }
        Mv *m = &t[nt];
        if (first) {
            m->n = nroot;
            memcpy(m->c, root, 2 * nroot);
            first = 0;
        } else if (!net_pick(&s, cur, t, nt, ds, m, 0))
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
/* the rule's own play; rem: cards not yet played, own hand included */
int choose(const Trump *trump, const short *hand, int nhand, int nt, const int *tseat, const int *tlen,
           const short *tcards, const int *vo, const int *rem, const int *top, int seat, int dt, int kp, const double *P, short *out) {
    G = trump;
    St s;
    memset(&s, 0, sizeof s);
    s.h[seat].n = nhand;
    memcpy(s.h[seat].c, hand, 2 * nhand);
    memcpy(s.vo, vo, sizeof s.vo);
    memcpy(s.rem, rem, sizeof s.rem);
    memcpy(s.top, top, sizeof s.top);
    count(&s);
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
