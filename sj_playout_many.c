/* Shengji: sj_playout_nets.c with one more network, for answers to a tractor or a throw by a hand with too few cards of the suit (sj_nets.h). */
#define MANY
#include "sj_playout_nets.c"

/* For training/sj_nets.py, seat 0 to answer: the facts about `given` plays (n of them, as long as the lead), or with n 0 the plays compared. */
int many_rows(const Trump *trump, const short *hand, int nhand, int nt, const int *tseat, int len, const short *tcards, const int *vo, const int *rem,
              const int *top, int dt, int kp, int score, const short *given, int n, short *cards, int *kind, float *x, float *value) {
    St s;
    Mv t[4];
    start(&s, t, trump, hand, nhand, 0, tseat, tcards, vo, rem, top);
    for (int i = 0; i < nt; i++) {
        t[i].s = tseat[i];
        t[i].n = len;
        memcpy(t[i].c, tcards + len * i, sizeof(short) * len);
    }
    Many l;
    if (n) {
        many_state(&s, 0, t, nt, dt, kp, score, &l);
        for (l.n = 0; l.n < n && l.n < MMAX; l.n++) {
            memcpy(l.card[l.n], given + len * l.n, sizeof(short) * len);
            many_facts(t, nt, 0, nhand, score, &l, l.n);
        }
    } else
        many_plays(&s, 0, t, nt, dt, kp, score, &l);
    for (int k = 0; k < l.n; k++, x += MF) {
        memcpy(cards + len * k, l.card[k], sizeof(short) * len);
        kind[k] = l.kind[k];
        memcpy(x, l.state, sizeof l.state);
        memcpy(x + MS, l.of_play[k], sizeof l.of_play[0]);
    }
    if (value)
        best_many(&l, value);
    return l.n;
}
