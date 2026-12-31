/* Shengji: version 10's program for playing a sampled deal to the end, with the plays chosen by tables of learned weights (sj_tables.h). */
#define TABLES
#include "sj_playout_v10.c"

/* For training/sj_tables.py, seat 0 to play: how many facts there are about a lead (0) and about an answer (1); every play with its kind
 * and facts. */
int table_facts(int answer) {
    return answer ? FF : LF;
}
static void start(St *s, Mv *t, const Trump *trump, const short *hand, int nhand, int nt, const int *tseat, const short *tcards, const int *vo,
                  const int *rem, const int *top) {
    G = trump;
    memset(s, 0, sizeof *s);
    s->h[0].n = nhand;
    memcpy(s->h[0].c, hand, 2 * nhand);
    memcpy(s->vo, vo, sizeof s->vo);
    memcpy(s->rem, rem, sizeof s->rem);
    memcpy(s->top, top, sizeof s->top);
    count(s);
    for (int i = 0; i < nt; i++) {
        t[i].s = tseat[i];
        one(&t[i], tcards[i]);
    }
}
int table_rows(const Trump *trump, const short *hand, int nhand, int nt, const int *tseat, const short *tcards, const int *vo, const int *rem,
               const int *top, int dt, int kp, int score, short *cards, int *len, int *kind, float *x) {
    St s;
    Mv t[4];
    start(&s, t, trump, hand, nhand, nt, tseat, tcards, vo, rem, top);
    if (!nt) {
        Leads l;
        lead_plays(&s, 0, dt, kp, score, &l);
        for (int k = 0; k < l.n; k++, x += LF) {
            memcpy(cards + 40 * k, l.play[k].c, 2 * (len[k] = l.play[k].n));
            kind[k] = l.kind[k];
            memcpy(x, l.state, sizeof l.state);
            memcpy(x + SF, l.of_suit[l.suit[k]], sizeof l.of_suit[0]);
            memcpy(x + SF + UF, l.of_play[k], sizeof l.of_play[0]);
        }
        return l.n;
    }
    Answers l;
    answer_plays(&s, 0, t, nt, dt, kp, score, &l);
    for (int k = 0; k < l.n; k++, x += FF) {
        cards[40 * k] = l.card[k];
        len[k] = 1;
        kind[k] = l.kind[k];
        memcpy(x, l.state, sizeof l.state);
        memcpy(x + FS, l.of_suit[l.suit[k]], sizeof l.of_suit[0]);
        memcpy(x + FS + FU, l.of_play[k], sizeof l.of_play[0]);
    }
    return l.n;
}
/* The tables' play for tests. */
int table_choose(const Trump *trump, const short *hand, int nhand, int nt, const int *tseat, const short *tcards, const int *vo, const int *rem,
               const int *top, int dt, int kp, int score, short *out) {
    St s;
    Mv t[4], o;
    start(&s, t, trump, hand, nhand, nt, tseat, tcards, vo, rem, top);
    if (!table_pick(&s, 0, t, nt, dt, kp, score, &o))
        return 0;
    memcpy(out, o.c, 2 * o.n);
    return o.n;
}
