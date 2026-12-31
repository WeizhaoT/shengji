/* Shengji: plays a sampled deal to the end with a small network at all four seats (shengji_ai_v13.py).
 *
 * This is sj_playout_v10.c with other eyes: the network chooses every lead and every answer to a single card or a pair, and v10's rule
 * the rest, throws and tractors to be answered. Call set_net once, and set_deal before the playouts of every sampled deal.
 */
#define NETWORK
#define MAX1 256
#define MAX2 128
#include "sj_playout_v10.c"

/* The network's play for tests: its cards in `out` and its score. 0: the rule would play. */
int net_choose(const Trump *trump, const short *hands, const int *nhand, int nt, const int *tseat, const int *tlen, const short *tcards,
               const int *vo, const int *rem, int score, int seat, short *out, float *value) {
    St s;
    Mv t[4], o;
    G = trump;
    memset(&s, 0, sizeof s);
    memcpy(s.vo, vo, sizeof s.vo);
    memcpy(s.rem, rem, sizeof s.rem);
    count(&s);
    for (int i = 0; i < 4; i++) {
        s.h[i].n = nhand[i];
        memcpy(s.h[i].c, hands, 2 * nhand[i]);
        hands += nhand[i];
    }
    for (int i = 0; i < nt; i++) {
        t[i].s = tseat[i];
        t[i].n = tlen[i];
        memcpy(t[i].c, tcards, 2 * tlen[i]);
        tcards += tlen[i];
    }
    net_start(&s);
    if (!net_pick(&s, seat, t, nt, score, &o, value))
        return 0;
    memcpy(out, o.c, 2 * o.n);
    return o.n;
}
