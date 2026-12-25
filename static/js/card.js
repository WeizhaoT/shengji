/* Card helpers and feasible-move logic matching Java rule/Card.java */
(function () {
  const SUIT_ORDER = { C: 0, D: 1, S: 2, H: 3 };
  const RANK_VALUES = {
    2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9,
    T: 10, J: 11, Q: 12, K: 13, A: 14,
  };
  const EXPOSABLES = new Set(["TC", "JD", "QS", "AH"]);

  function rankOf(card) {
    return card.alias[0];
  }
  function suitOf(card) {
    return card.alias[1];
  }
  function rankVal(card) {
    return RANK_VALUES[rankOf(card)];
  }
  function weight(card) {
    return SUIT_ORDER[suitOf(card)] * 13 + (rankVal(card) - 2);
  }
  function isTransformer(card) {
    return card.alias === "TC";
  }
  function isPig(card) {
    return card.alias === "QS";
  }
  function isSheep(card) {
    return card.alias === "JD";
  }
  function isHeart(card) {
    return suitOf(card) === "H";
  }
  function isNegativeHeart(card) {
    return isHeart(card) && rankVal(card) > 4;
  }
  function isScored(card) {
    return isTransformer(card) || isSheep(card) || isPig(card) || isHeart(card);
  }
  function scoringInRound1(card) {
    return isSheep(card) || isPig(card) || isNegativeHeart(card);
  }
  function isExposable(card) {
    return EXPOSABLES.has(card.alias);
  }
  function isPair(cards) {
    return cards.length === 2 && cards[0].alias === cards[1].alias;
  }

  function cardValue(alias, exposed, baseScore = 10) {
    if (alias === "TC") return (5 * baseScore) << exposed;
    if (alias === "JD") return (10 * baseScore) << exposed;
    if (alias === "QS") return (-10 * baseScore) << exposed;
    if (alias[1] === "H") {
      const rv = RANK_VALUES[alias[0]];
      if (rv > 4) {
        let val = -baseScore;
        if (rv >= 11) val += -baseScore * (rv - 10);
        return val << exposed;
      }
    }
    return 0;
  }

  function transformerMult(exposedCount, numCards, multExp = 0.4, multGet = 0.4) {
    if (numCards <= 0) return 1.0;
    return 1.0 + exposedCount * multExp + numCards * multGet;
  }

  function fmtNum(v, width = 0) {
    let s = Math.abs(v - Math.round(v)) < 0.05 ? String(Math.round(v)) : v.toFixed(1);
    while (s.length < width) s = " " + s;
    return s;
  }

  function sortCards(cards) {
    return [...cards].sort((a, b) => {
      const wa = weight(a);
      const wb = weight(b);
      if (wa !== wb) return wa - wb;
      return a.id - b.id;
    });
  }

  function getFeasibleIds(hand, leadCards, selectedIds, firstRound) {
    const selSet = new Set(selectedIds || []);
    const nSel = selSet.size;
    if (nSel >= 2) return new Set();

    const selCards = hand.filter((c) => selSet.has(c.id));

    if (!leadCards || leadCards.length === 0) {
      // Leading
      if (firstRound) {
        return new Set(
          hand.filter((c) => c.alias === "2C" && !selSet.has(c.id)).map((c) => c.id)
        );
      }
      if (nSel === 0) return new Set(hand.map((c) => c.id));
      const pickedAlias = selCards[0].alias;
      return new Set(
        hand.filter((c) => c.alias === pickedAlias && !selSet.has(c.id)).map((c) => c.id)
      );
    }

    const leadSuit = suitOf(leadCards[0]);
    if (leadCards.length === 1) {
      if (nSel >= 1) return new Set();
      const sameSuit = hand.filter((c) => suitOf(c) === leadSuit);
      if (sameSuit.length > 0) return new Set(sameSuit.map((c) => c.id));
      const safe = hand.filter((c) => !firstRound || !scoringInRound1(c));
      return new Set((safe.length > 0 ? safe : hand).map((c) => c.id));
    }

    // Following a pair
    const pickedAlias = nSel === 1 ? selCards[0].alias : null;
    const discardCandidates = [];
    const leadPairs = [];
    const seenByAlias = new Map();

    for (const c of hand) {
      if (selSet.has(c.id) || suitOf(c) !== leadSuit) {
        if (!selSet.has(c.id) && !(firstRound && scoringInRound1(c))) {
          discardCandidates.push(c);
        }
        continue;
      }
      if (seenByAlias.has(c.alias)) {
        leadPairs.push(c, seenByAlias.get(c.alias));
      } else {
        seenByAlias.set(c.alias, c);
      }
    }

    if (seenByAlias.size === 0) {
      const pool = discardCandidates.length > 0 ? discardCandidates : hand.filter((c) => !selSet.has(c.id));
      return new Set(pool.map((c) => c.id));
    }

    if (pickedAlias === null || !seenByAlias.has(pickedAlias)) {
      const pool = leadPairs.length > 0 ? leadPairs : Array.from(seenByAlias.values());
      return new Set(pool.map((c) => c.id));
    }

    const mate = seenByAlias.get(pickedAlias);
    if (mate) return new Set([mate.id]);
    return new Set(Array.from(seenByAlias.values()).map((c) => c.id));
  }

  function getHintFeasibleIds(hand, leadCards, selectedIds, firstRound) {
    const base = getFeasibleIds(hand, leadCards, [], firstRound);
    if (!leadCards || leadCards.length === 0 || base.size >= leadCards.length) {
      return base;
    }
    // Pair lead, only 1 card of lead suit in hand
    const selSet = new Set(selectedIds || []);
    const onlyLead = [...base][0];
    if (!selSet.has(onlyLead)) {
      return base;
    }
    const extra = getFeasibleIds(hand, leadCards, [onlyLead], firstRound);
    return new Set([...base, ...extra]);
  }

  function levelBadgeSrc(card) {
    if (!isScored(card)) return null;
    const suffix = card.exposed === 0 ? "" : card.exposed === 1 ? "x" : "z";
    return `/static/assets/CardImages/Ranks/${suitOf(card)}${suffix}.png`;
  }

  window.DH_CARD = {
    SUIT_ORDER,
    RANK_VALUES,
    EXPOSABLES,
    rankOf,
    suitOf,
    rankVal,
    weight,
    isTransformer,
    isPig,
    isSheep,
    isHeart,
    isNegativeHeart,
    isScored,
    scoringInRound1,
    isExposable,
    isPair,
    cardValue,
    transformerMult,
    fmtNum,
    sortCards,
    getFeasibleIds,
    getHintFeasibleIds,
    levelBadgeSrc,
  };
})();
