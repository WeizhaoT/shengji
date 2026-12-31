"""The strongest traditional Shengji AI: version 12's search without the network."""
import functools

import shengji_ai_v12 as v12

clone_sj_view_for_ai, ai_sj_call, ai_sj_bury, fast_play = v12.clone_sj_view_for_ai, v12.ai_sj_call, v12.ai_sj_bury, v12.fast_play
ai_sj_play = functools.partial(v12.ai_sj_play, network=False)
