/* DoubleHearts: plays sampled deals to the end of the frame with the fast rule of dh_ai_v2.py.
 *
 * dh_ai_v2.py compiles this file on first use and holds the same rule in Python (_pick, _playout), which is the easier
 * one to read. Change both together: test_dh_ai_v2.py compares them play by play.
 *
 * A card is (suit * 13 + rank - 2) * 3 + times exposed, suits C D S H = 0..3.
 * KD kind: 1 10C, 2 JD, 4 QS, 8 heart with a value, 16 hearts 2-4. UV value. BAN: may not be discarded in the first
 * round. P weights, sc running scores, mt seat that may collect all hearts (-1 none), qo the pig is in another hand,
 * dhi a diamond above the sheep is in another hand.
 */
#include <math.h>
#include <string.h>
/* Order of P must match WEIGHTS in dh_ai_v2.py. */
enum {
    d_qs,
    d_jd,
    d_tc,
    d_h,
    d_hr,
    d_h0,
    d_sk,
    d_sl,
    d_r,
    d_dk,
    d_short,
    l_qs,
    l_tc,
    l_sk,
    l_jd_top,
    l_jd_ctrl,
    l_jd,
    l_pull,
    l_hh,
    l_hm,
    l_hl,
    l_void,
    l_len,
    l_s,
    l_sq,
    f_sk,
    f_jd,
    f_win,
    f_lose,
    f_r,
    f_last,
    f2_lose
};
#define SU(c) ((c) / 39)
#define AL(c) ((c) / 3)
#define EX(c) ((c) % 3)
#define RK(c) (AL(c) % 13 + 2)
static int KD[156];
static double UV[156];
static int BAN[156];
void init(void) {
    for (int c = 0; c < 156; c++) {
        int s = SU(c), r = RK(c), e = EX(c);
        KD[c] = 0;
        UV[c] = 0;
        BAN[c] = 0;
        if (s == 0 && r == 10) {
            KD[c] = 1;
            UV[c] = 50 << e;
        } else if (s == 1 && r == 11) {
            KD[c] = 2;
            UV[c] = 100 << e;
            BAN[c] = 1;
        } else if (s == 2 && r == 12) {
            KD[c] = 4;
            UV[c] = -(100 << e);
            BAN[c] = 1;
        } else if (s == 3 && r > 4) {
            KD[c] = 8;
            UV[c] = -(double)((10 + (r >= 11 ? 10 * (r - 10) : 0)) << e);
            BAN[c] = 1;
        } else if (s == 3)
            KD[c] = 16;
    }
}
typedef struct {
    int n;
    int c[30];
} H;
typedef struct {
    int n;
    int c[2];
} Pl;
typedef struct {
    H h[4];
    int ntc[4], tcc[4], tce[4], hrs[4], vs[4], qs[4];
    double hsum[4], osum[4], psum[4], etcs[4];
} St;
typedef struct {
    double me, mg, vs;
    int total_h, total_sc, moon_opp, try_h, try_got, feed;
} Cfg;
static int winner(const Pl *t, int n, int leader) {
    int ls = SU(t[0].c[0]);
    if (t[0].n > 2)
        return leader & 3;
    if (t[0].n == 1) {
        int br = RK(t[0].c[0]), wo = 0;
        for (int i = 1; i < n; i++) {
            int c = t[i].c[0];
            if (SU(c) == ls && RK(c) > br) {
                br = RK(c);
                wo = i;
            }
        }
        return (leader + wo) & 3;
    }
    if (AL(t[0].c[0]) != AL(t[0].c[1]))
        return leader & 3;
    int br = RK(t[0].c[0]), bp = 1, wo = 0;
    for (int i = 1; i < n; i++) {
        int a = t[i].c[0], b = t[i].c[1];
        if (SU(a) != ls || SU(b) != ls)
            continue;
        int ra = RK(a), rb = RK(b), mr = ra > rb ? ra : rb, cp = ra == rb;
        if ((mr > br && bp == cp) || (ls != 1 && bp && !cp)) {
            br = mr;
            wo = i;
            bp = cp;
        }
    }
    return (leader + wo) & 3;
}
static double tcmarg(double sc, int ntc, int tcc, int tce, int e, const Cfg *g) {
    double om = tcc > 0 ? 1 + tce * g->me + tcc * g->mg : 1;
    int nme = (tcc == 0 || e > tce) ? e : tce;
    double nm = 1 + nme * g->me + (tcc + 1) * g->mg, dm = nm - om;
    if (ntc <= 0)
        return -90.0 * g->vs * dm;
    return (om > 1e-6 ? sc / om : sc) * dm;
}
static double disc(int c, int ws, const double *sc, const St *s, int mt, int hasq, int hasjd, const Cfg *g,
                   const double *P) {
    int k = KD[c], r = RK(c), su = SU(c);
    if (k == 4)
        return (-UV[c] * g->vs) * 1.6 + P[d_qs];
    if (k == 2)
        return -(UV[c] * g->vs) * 1.5 - P[d_jd];
    if (k == 1)
        return -tcmarg(sc[ws], s->ntc[ws], s->tcc[ws], s->tce[ws], EX(c), g) * P[d_tc];
    if (k == 8) {
        double hv = -(UV[c] * g->vs);
        if (ws == mt && s->hrs[ws] >= g->feed)
            return -hv * 0.65 - 15.0;
        return hv * P[d_h] + r * P[d_hr];
    }
    if (k == 16)
        return (ws == mt && s->hrs[ws] >= g->feed) ? -18.0 : P[d_h0];
    if (su == 2 && r >= 13 && !hasq)
        return P[d_sk] + (r - 12) * 6.0;
    if (su == 2 && r < 12 && hasq)
        return P[d_sl] + r * 0.2;
    return r * P[d_r] - ((su == 1 && r > 11 && hasjd) ? P[d_dk] : 0.0);
}
static double trickev(const int *cs, int n, double sc, const St *s, int me, int mt, const Cfg *g) {
    int tcc = s->tcc[me], tce = s->tce[me], ntc = s->ntc[me];
    double m = tcc > 0 ? 1 + tce * g->me + tcc * g->mg : 1, v = 0;
    for (int i = 0; i < n; i++) {
        int c = cs[i], k = KD[c];
        if (k == 1) {
            int e = EX(c);
            v += tcmarg(sc, ntc, tcc, tce, e, g);
            if (tcc == 0 || e > tce)
                tce = e;
            tcc++;
        } else if (k == 2 || k == 4) {
            v += UV[c] * g->vs * m;
            ntc++;
        } else if (k == 8) {
            double hv = UV[c] * g->vs * m;
            v += (me == mt && s->hrs[me] >= g->feed) ? -hv * 0.35 : hv;
            ntc++;
        }
    }
    return v;
}
static Pl one(int c) {
    Pl p;
    p.n = 1;
    p.c[0] = c;
    p.c[1] = 0;
    return p;
}
static Pl pick(const St *s, int seat, const Pl *t, int nt, int leader, int fr, int qo, const double *sc, int mt,
               int dhi, const Cfg *g, const double *P) {
    const H *h = &s->h[seat];
    int hasq = 0, hasjd = 0, hc = 0, ctrl = 0;
    for (int i = 0; i < h->n; i++) {
        int c = h->c[i], k = KD[c];
        if (k == 4)
            hasq = 1;
        else if (k == 2)
            hasjd = 1;
        else if (SU(c) == 3)
            hc++;
        else if (SU(c) == 1 && RK(c) >= 13)
            ctrl = 1;
    }
    if (!nt) {
        double my = sc[seat];
        int moon = hc >= g->try_h && s->hrs[seat] >= g->try_got,
            av = s->vs[(seat + 1) & 3] & s->vs[(seat + 2) & 3] & s->vs[(seat + 3) & 3], cnt[4] = {0, 0, 0, 0},
            bc = h->c[0], br = 99;
        double bk = 1e18;
        for (int i = 0; i < h->n; i++)
            cnt[SU(h->c[i])]++;
        for (int i = 0; i < h->n; i++) {
            int c = h->c[i], k = KD[c], su = SU(c), r = RK(c);
            double co;
            if (k == 4)
                co = P[l_qs];
            else if (k == 1)
                co = my <= 0 ? 115.0 : P[l_tc];
            else if (qo && su == 2 && r >= 13)
                co = P[l_sk];
            else if (k == 2)
                co = !dhi ? P[l_jd_top] : ctrl ? P[l_jd_ctrl] : P[l_jd];
            else if (su == 1 && r >= 13 && hasjd && dhi)
                co = r * 0.5 - P[l_pull];
            else if (k == 8 && !moon)
                co = (r >= 11 ? P[l_hh] : P[l_hm]) + r;
            else if (k == 16 && !moon)
                co = P[l_hl] + r;
            else if (my > -100 && !moon && (av & (1 << su)))
                co = P[l_void] + r * 0.2;
            else
                co = r * 0.5 + P[l_len] * cnt[su] + (su == 2 && qo ? P[l_s] : su == 2 && hasq ? P[l_sq] : 0.0);
            if (co < bk || (co == bk && r < br)) {
                bk = co;
                br = r;
                bc = c;
            }
        }
        return one(bc);
    }
    int ls = SU(t[0].c[0]), same[30], ns = 0;
    for (int i = 0; i < h->n; i++)
        if (SU(h->c[i]) == ls)
            same[ns++] = h->c[i];
    if (t[0].n == 1) {
        if (!ns) {
            int pool[30], np = 0;
            if (fr) {
                for (int i = 0; i < h->n; i++)
                    if (!BAN[h->c[i]])
                        pool[np++] = h->c[i];
            }
            if (!np) {
                memcpy(pool, h->c, sizeof(int) * h->n);
                np = h->n;
            }
            if (np == 1)
                return one(pool[0]);
            int cw = winner(t, nt, leader), cnt[4] = {0, 0, 0, 0}, bc = pool[0];
            double bs = -1e18;
            for (int i = 0; i < np; i++)
                cnt[SU(pool[i])]++;
            for (int i = 0; i < np; i++) {
                double x = disc(pool[i], cw, sc, s, mt, hasq, hasjd, g, P) - P[d_short] * cnt[SU(pool[i])];
                if (x > bs) {
                    bs = x;
                    bc = pool[i];
                }
            }
            return one(bc);
        }
        if (ns == 1)
            return one(same[0]);
        int behind = 3 - nt, qin = 0, tc[8], n = 0, safe = 0;
        for (int i = 0; i < nt; i++)
            for (int j = 0; j < t[i].n; j++) {
                tc[n++] = t[i].c[j];
                if (KD[t[i].c[j]] == 4)
                    qin = 1;
            }
        if (ls == 2)
            for (int i = 0; i < ns; i++)
                if (RK(same[i]) < 12)
                    safe = 1;
        int cw = winner(t, nt, leader), br = RK(t[0].c[0]);
        for (int i = 1; i < nt; i++) {
            int c = t[i].c[0];
            if (SU(c) == ls && RK(c) > br)
                br = RK(c);
        }
        int bc = same[0];
        double bs = -1e18;
        for (int i = 0; i < ns; i++) {
            int c = same[i], r = RK(c);
            double x;
            if (r > br) {
                tc[n] = c;
                double m = trickev(tc, n + 1, sc[seat], s, seat, mt, g),
                       pen = (ls == 2 && r >= 13 && behind > 0 && qo && !qin && safe) ? -P[f_sk] * (1.0 + 0.25 * behind)
                                                                                      : 0.0;
                if (behind > 0 && dhi && KD[c] == 2)
                    pen = -P[f_jd] * g->vs * behind;
                x = (m > 0 ? m + P[f_win] : m - P[f_lose] + r * P[f_r] + P[f_last] * (behind == 0)) + pen;
            } else
                x = disc(c, cw, sc, s, mt, hasq, hasjd, g, P);
            if (x > bs) {
                bs = x;
                bc = c;
            }
        }
        return one(bc);
    }
    int cw = winner(t, nt, leader);
    Pl o;
    o.n = 0;
    if (ns < 2) {
        int pool[30], np = 0;
        double v[30];
        for (int i = 0; i < h->n; i++) {
            int c = h->c[i];
            if (SU(c) != ls && (!fr || !BAN[c])) {
                double x = disc(c, cw, sc, s, mt, hasq, 0, g, P);
                int j = np++;
                while (j > 0 && v[j - 1] < x) {
                    v[j] = v[j - 1];
                    pool[j] = pool[j - 1];
                    j--;
                }
                v[j] = x;
                pool[j] = c;
            }
        }
        for (int i = 0; i < ns; i++)
            o.c[o.n++] = same[i];
        for (int i = 0; i < np && o.n < 2; i++)
            o.c[o.n++] = pool[i];
        if (o.n < 2) {
            int u[30];
            memset(u, 0, sizeof u);
            for (int j = 0; j < o.n; j++)
                for (int i = 0; i < h->n; i++)
                    if (!u[i] && h->c[i] == o.c[j]) {
                        u[i] = 1;
                        break;
                    }
            for (int i = 0; i < h->n && o.n < 2; i++)
                if (!u[i])
                    o.c[o.n++] = h->c[i];
        }
        return o;
    }
    /* sort by rank, stable */
    int ss[30];
    memcpy(ss, same, sizeof(int) * ns);
    for (int i = 1; i < ns; i++) {
        int c = ss[i], j = i;
        while (j > 0 && RK(ss[j - 1]) > RK(c)) {
            ss[j] = ss[j - 1];
            j--;
        }
        ss[j] = c;
    }
    Pl ca[2];
    int nc = 0;
    for (int i = 0; i + 1 < ns; i++)
        if (AL(ss[i]) == AL(ss[i + 1])) {
            Pl p;
            p.n = 2;
            p.c[0] = ss[i];
            p.c[1] = ss[i + 1];
            if (nc < 2)
                ca[nc++] = p;
            else
                ca[1] = p;
            i++;
        }
    if (!nc) {
        ca[0].n = 2;
        ca[0].c[0] = ss[0];
        ca[0].c[1] = ss[1];
        nc = 1;
        if (ns > 2) {
            ca[1].n = 2;
            ca[1].c[0] = ss[ns - 2];
            ca[1].c[1] = ss[ns - 1];
            nc = 2;
        }
    }
    int tc[10], n = 0;
    for (int i = 0; i < nt; i++)
        for (int j = 0; j < t[i].n; j++)
            tc[n++] = t[i].c[j];
    Pl bp = ca[0];
    double bs = -1e18;
    Pl tt[4];
    memcpy(tt, t, sizeof(Pl) * nt);
    for (int i = 0; i < nc; i++) {
        tt[nt] = ca[i];
        double x;
        if (winner(tt, nt + 1, leader) == seat) {
            tc[n] = ca[i].c[0];
            tc[n + 1] = ca[i].c[1];
            double m = trickev(tc, n + 2, sc[seat], s, seat, mt, g);
            x = m > 0 ? m + 30.0 : m - P[f2_lose];
        } else
            x = disc(ca[i].c[0], cw, sc, s, mt, hasq, 0, g, P) + disc(ca[i].c[1], cw, sc, s, mt, hasq, 0, g, P);
        if (x > bs) {
            bs = x;
            bp = ca[i];
        }
    }
    return bp;
}
static void take(St *s, const Pl *t, int w, const Cfg *g) {
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < t[i].n; j++) {
            int c = t[i].c[j], k = KD[c];
            if (k == 1) {
                s->tcc[w]++;
                if (EX(c) > s->tce[w])
                    s->tce[w] = EX(c);
                s->etcs[w] += UV[c] * g->vs;
            } else if (k == 8) {
                s->ntc[w]++;
                s->hrs[w]++;
                s->hsum[w] += UV[c] * g->vs;
            } else if (k == 16) {
                s->ntc[w]++;
                s->hrs[w]++;
            } else if (k == 2) {
                s->ntc[w]++;
                s->osum[w] += UV[c] * g->vs;
            } else if (k == 4) {
                s->ntc[w]++;
                s->osum[w] += UV[c] * g->vs;
                s->psum[w] += UV[c] * g->vs;
            }
        }
}
static int step(St *s, int cur, Pl *t, int *nt, int leader, int fr, int me, const Cfg *g, const double *P) {
    double sc[4];
    for (int i = 0; i < 4; i++)
        sc[i] = s->ntc[i] == 0 ? 0.0
                               : ((s->hrs[i] == g->total_h ? -s->hsum[i] : s->hsum[i]) + s->osum[i]) *
                                     (s->tcc[i] > 0 ? 1 + s->tce[i] * g->me + s->tcc[i] * g->mg : 1.0);
    int ex = me < 0 ? cur : me, bs = -1, bh = 0;
    for (int i = 0; i < 4; i++)
        if (i != ex && s->hrs[i] > bh) {
            bh = s->hrs[i];
            bs = i;
        }
    int mt = bh >= g->moon_opp ? bs : -1;
    int qo = (s->qs[0] + s->qs[1] + s->qs[2] + s->qs[3] - s->qs[cur]) > 0, dhi = 0;
    for (int i = 0; i < 4 && !dhi; i++)
        if (i != cur)
            for (int j = 0; j < s->h[i].n; j++)
                if (s->h[i].c[j] >= 69 && s->h[i].c[j] < 78) {
                    dhi = 1;
                    break;
                }
    Pl p = pick(s, cur, t, *nt, leader, fr, qo, sc, mt, dhi, g, P);
    int ls = *nt ? SU(t[0].c[0]) : SU(p.c[0]);
    for (int j = 0; j < p.n; j++) {
        H *h = &s->h[cur];
        int i = 0;
        while (h->c[i] != p.c[j])
            i++;
        memmove(h->c + i, h->c + i + 1, sizeof(int) * (h->n - i - 1));
        h->n--;
        if (KD[p.c[j]] == 4)
            s->qs[cur]--;
        if (SU(p.c[j]) != ls)
            s->vs[cur] |= 1 << ls;
    }
    t[(*nt)++] = p;
    return 0;
}
static void final(const St *s, int finished, const Cfg *g, double *o) {
    for (int i = 0; i < 4; i++) {
        if (s->ntc[i] == 0) {
            o[i] = finished        ? s->etcs[i]
                   : s->tcc[i] > 0 ? -90.0 * g->vs * (s->tce[i] * g->me + s->tcc[i] * g->mg)
                                   : 0.0;
            continue;
        }
        int all = s->hrs[i] == g->total_h;
        double hs = all ? -s->hsum[i] : s->hsum[i],
               os = (all && s->ntc[i] + s->tcc[i] == g->total_sc) ? s->osum[i] - 2 * s->psum[i] : s->osum[i];
        o[i] = (hs + os) * (s->tcc[i] > 0 ? 1 + s->tce[i] * g->me + s->tcc[i] * g->mg : 1.0);
    }
}
/* Seat `actor` makes `play`, then the fast rule plays every deal to the end; out: results for `seat`; finals (or NULL): scores of all four.
 * hands: nw * 4 * 30 cards, trick: nt0 plays of 2 cards, both filled up with -1. */
void rollouts(int nw, const int *hands, const int *ii /*4x5: ntc,tcc,tce,hrs,voids*/, const double *dd /*4x4*/,
              int actor, int seat, int leader, int fr0, int nt0, const int *trick, const int *play, int block, const double *cf,
              const double *P, double *out, double *finals) {
    Cfg g = {cf[0], cf[1], cf[2], (int)cf[3], (int)cf[4], (int)cf[5], (int)cf[6], (int)cf[7], (int)cf[8]};
    for (int w = 0; w < nw; w++) {
        St s;
        memset(&s, 0, sizeof s);
        for (int i = 0; i < 4; i++) {
            s.ntc[i] = ii[i];
            s.tcc[i] = ii[4 + i];
            s.tce[i] = ii[8 + i];
            s.hrs[i] = ii[12 + i];
            s.vs[i] = ii[16 + i];
            s.hsum[i] = dd[i];
            s.osum[i] = dd[4 + i];
            s.psum[i] = dd[8 + i];
            s.etcs[i] = dd[12 + i];
            const int *q = hands + (w * 4 + i) * 30;
            while (s.h[i].n < 30 && q[s.h[i].n] >= 0) {
                s.h[i].c[s.h[i].n] = q[s.h[i].n];
                if (KD[q[s.h[i].n]] == 4)
                    s.qs[i]++;
                s.h[i].n++;
            }
        }
        int init_h = s.hrs[seat];
        Pl t[5];
        int nt = 0;
        for (int i = 0; i < nt0; i++) {
            t[nt].c[0] = trick[2 * i];
            t[nt].c[1] = trick[2 * i + 1];
            t[nt].n = trick[2 * i + 1] >= 0 ? 2 : 1;
            nt++;
        }
        Pl p;
        p.c[0] = play[0];
        p.c[1] = play[1];
        p.n = play[1] >= 0 ? 2 : 1;
        int ls = nt ? SU(t[0].c[0]) : SU(p.c[0]);
        for (int j = 0; j < p.n; j++) {
            H *h = &s.h[actor];
            int i = 0;
            while (h->c[i] != p.c[j])
                i++;
            memmove(h->c + i, h->c + i + 1, sizeof(int) * (h->n - i - 1));
            h->n--;
            if (KD[p.c[j]] == 4)
                s.qs[actor]--;
            if (SU(p.c[j]) != ls)
                s.vs[actor] |= 1 << ls;
        }
        t[nt++] = p;
        int cur = (actor + 1) & 3, ldr = leader, fr = fr0;
        while (nt < 4) {
            step(&s, cur, t, &nt, ldr, fr, seat, &g, P);
            cur = (cur + 1) & 3;
        }
        ldr = winner(t, 4, ldr);
        take(&s, t, ldr, &g);
        for (int z = 0; z < 26 && s.h[ldr].n; z++) {
            nt = 0;
            cur = ldr;
            for (int k = 0; k < 4; k++) {
                step(&s, cur, t, &nt, ldr, 0, seat, &g, P);
                cur = (cur + 1) & 3;
            }
            ldr = winner(t, 4, ldr);
            take(&s, t, ldr, &g);
        }
        double o[4];
        final(&s, !s.h[ldr].n, &g, o);
        double v = o[seat] - (o[0] + o[1] + o[2] + o[3] - o[seat]) / 6.0;
        if (block && s.hrs[seat] > init_h && init_h == 0)
            v += 45.0;
        out[w] = v;
        if (finals)
            memcpy(finals + 4 * w, o, sizeof o);
    }
}
