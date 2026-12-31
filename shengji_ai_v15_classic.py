"""The strongest traditional Shengji AI: version 15's search without the network."""
import functools

import shengji_ai_v15 as v15

clone_sj_view_for_ai, ai_sj_call, ai_sj_bury, fast_play = v15.clone_sj_view_for_ai, v15.ai_sj_call, v15.ai_sj_bury, v15.fast_play
ai_sj_play = functools.partial(v15.ai_sj_play, network=False)
