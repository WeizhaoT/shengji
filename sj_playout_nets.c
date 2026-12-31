/* Shengji: sj_playout_tables.c with small networks in place of the tables (sj_nets.h). */
#define NETS
#include "sj_playout_tables.c"

/* For training/sj_nets.py, seat 0 to answer a pair: like table_facts and table_rows. `tcards`: two for every seat. */
int pair_facts(void) {
    return BF;
}
int pair_rows(const Trump *trump, const short *hand, int nhand, int nt, const int *tseat, const short *tcards, const int *vo, const int *rem,
              const int *top, int dt, int kp, int score, short *cards, int *kind, float *x) {
    St s;
    Mv t[4];
    start(&s, t, trump, hand, nhand, 0, tseat, tcards, vo, rem, top);
    for (int i = 0; i < nt; i++) {
        t[i].s = tseat[i];
        t[i].n = 2;
        memcpy(t[i].c, tcards + 2 * i, sizeof(short) * 2);
    }
    Doubles l;
    double_plays(&s, 0, t, nt, dt, kp, score, &l);
    for (int k = 0; k < l.n; k++, x += BF) {
        memcpy(cards + 2 * k, l.card[k], sizeof l.card[k]);
        kind[k] = l.kind[k];
        memcpy(x, l.state, sizeof l.state);
        memcpy(x + BS, l.of_play[k], sizeof l.of_play[0]);
    }
    return l.n;
}
/* The networks' scores of those plays, for tests. `one`: the lead was one card, and `tcards` has one for every seat. */
int net_scores(const Trump *trump, const short *hand, int nhand, int nt, const int *tseat, const short *tcards, const int *vo, const int *rem,
               const int *top, int dt, int kp, int score, int one, float *out) {
    St s;
    Mv t[4];
    start(&s, t, trump, hand, nhand, one ? nt : 0, tseat, tcards, vo, rem, top);
    if (!nt) {
        Leads l;
        lead_plays(&s, 0, dt, kp, score, &l);
        best_lead(&l, out);
        return l.n;
    }
    if (one) {
        Answers l;
        answer_plays(&s, 0, t, nt, dt, kp, score, &l);
        best_answer(&l, out);
        return l.n;
    }
    for (int i = 0; i < nt; i++) {
        t[i].s = tseat[i];
        t[i].n = 2;
        memcpy(t[i].c, tcards + 2 * i, sizeof(short) * 2);
    }
    Doubles l;
    double_plays(&s, 0, t, nt, dt, kp, score, &l);
    best_double(&l, out);
    return l.n;
}
static int multiplier(const short *led, int n) { /* kitty_multiplier in shengji_engine.py */
    short p[20], tc[40];
    int m = pairs(led, n, p), run = tractor(p, m, tc) / 2;
    return run ? 2 << run : m ? 4 : 2;
}
/* What every one of `nk` kitties is worth to the dealer, seat 0, in levels (value of shengji_ai_v5._eval_v5_terminal), when the whole frame is
 * played: out[kitty * n + deal]. deals: n times the 25 cards of seats 1 to 3; kept: the dealer's 25; rem, top: the cards out for each kitty. */
void kitty_values(const Trump *trump, const short *deals, int n, const short *kept, const int *points, const int *rem, const int *top, int nk,
                  const double *P, int threshold, int step, double *out) {
    static const int nhand[4] = {25, 25, 25, 25}, vo[4] = {0}, zero = 0;
    for (int k = 0; k < nk; k++)
        for (int d = 0; d < n; d++) {
            short hands[100], last[40];
            int nlast, lw;
            memcpy(hands, kept + 25 * k, sizeof(short) * 25);
            memcpy(hands + 25, deals + 75 * d, sizeof(short) * 75);
            int s = playout(trump, hands, nhand, &zero, 0, 0, 0, 0, 0, vo, rem + 54 * k, top + 5 * k, 0, 0, 0, points[k], P, last, &nlast, &lw);
            if (nlast && lw & 1) /* a long last trick that the defenders won; solve_end counts the others */
                s += points[k] * multiplier(last, nlast);
            double v = s >= threshold ? (s - threshold) / step + 0.5 : (s == 0 ? -3 : s < step ? -2 : -1) - 0.5;
            out[n * k + d] = -(v + s * 0.0025);
        }
}
