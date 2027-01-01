/* Authoritative Shengji (升级) HTML5 WebSocket Client */
(function () {
  "use strict";

  const OVERRIDE_SHEETS = new Set(["TC", "JD", "QS"]);
  const SUIT_META = {
    S: { sym: "♠", cls: "black", zh: "黑桃", en: "Spades" },
    H: { sym: "♥", cls: "red", zh: "红桃", en: "Hearts" },
    C: { sym: "♣", cls: "black", zh: "梅花", en: "Clubs" },
    D: { sym: "♦", cls: "red", zh: "方块", en: "Diamonds" },
    NT: { sym: "NT", cls: "nt", zh: "无主", en: "NT" },
  };
  const RANK_VALUES = {
    "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8,
    "9": 9, "T": 10, "J": 11, "Q": 12, "K": 13, "A": 14,
  };

  function cardSrc(alias) {
    if (OVERRIDE_SHEETS.has(alias)) {
      return `/static/assets/CardImages/shengji/${alias}.png`;
    }
    return `/static/assets/CardImages/${alias}.png`;
  }

  function avatarSrc(idx) {
    return `/static/assets/Avatars/avatar${String(idx || 0).padStart(2, "0")}.png`;
  }

  function rankLabel(alias) {
    if (alias === "SJ") return "小王";
    if (alias === "BJ") return "大王";
    const r = alias[0] === "T" ? "10" : alias[0];
    const sm = SUIT_META[alias[1]];
    return sm ? `${r}${sm.sym}` : alias;
  }

  function cardPoints(alias) {
    if (alias === "SJ" || alias === "BJ") return 0;
    if (alias[0] === "5") return 5;
    if (alias[0] === "T" || alias[0] === "K") return 10;
    return 0;
  }

  function effectiveSuit(alias, trumpSuit, trumpRank) {
    if (alias === "SJ" || alias === "BJ") return "TRUMP";
    if (alias[0] === trumpRank) return "TRUMP";
    if (trumpSuit && trumpSuit !== "NT" && alias[1] === trumpSuit) return "TRUMP";
    return alias[1];
  }

  function isTrumpCard(alias, trumpSuit, trumpRank) {
    return effectiveSuit(alias, trumpSuit, trumpRank) === "TRUMP";
  }

  function rankOrderInSuit(alias, trumpSuit, trumpRank) {
    if (alias === "BJ") return 15;
    if (alias === "SJ") return 14;
    if (alias[0] === trumpRank) {
      return trumpSuit === "NT" || alias[1] === trumpSuit ? 13 : 12;
    }
    const trVal = RANK_VALUES[trumpRank];
    const v = RANK_VALUES[alias[0]];
    return v < trVal ? v - 2 : v - 3;
  }

  function decomposeSameSuit(cards, trumpSuit, trumpRank) {
    if (!cards || cards.length === 0) return [];
    const byAlias = new Map();
    for (const c of cards) {
      if (!byAlias.has(c.alias)) byAlias.set(c.alias, []);
      byAlias.get(c.alias).push(c);
    }
    const pairBuckets = new Map(); // order -> array of [c0, c1]
    const singles = [];
    for (const grp of byAlias.values()) {
      const sorted = grp.slice().sort((a, b) => a.id - b.id);
      while (sorted.length >= 2) {
        const pair = [sorted.shift(), sorted.shift()];
        const o = rankOrderInSuit(pair[0].alias, trumpSuit, trumpRank);
        if (!pairBuckets.has(o)) pairBuckets.set(o, []);
        pairBuckets.get(o).push(pair);
      }
      for (const s of sorted) singles.push(s);
    }
    const comps = [];
    while (true) {
      const avail = Array.from(pairBuckets.entries())
        .filter(([, list]) => list.length > 0)
        .map(([o]) => o)
        .sort((a, b) => a - b);
      if (avail.length < 2) break;
      let bestRun = [];
      let curRun = [avail[0]];
      for (let i = 1; i < avail.length; i++) {
        if (avail[i] === curRun[curRun.length - 1] + 1) {
          curRun.push(avail[i]);
        } else {
          if (curRun.length > bestRun.length) bestRun = curRun;
          curRun = [avail[i]];
        }
      }
      if (curRun.length > bestRun.length) bestRun = curRun;
      if (bestRun.length < 2) break;
      const tCards = [];
      for (const o of bestRun) {
        tCards.push(...pairBuckets.get(o).shift());
      }
      comps.push({ kind: "tractor", length: bestRun.length, topOrder: bestRun[bestRun.length - 1], cards: tCards });
    }
    for (const [o, plist] of pairBuckets.entries()) {
      for (const pair of plist) {
        comps.push({ kind: "pair", length: 1, topOrder: o, cards: pair });
      }
    }
    for (const s of singles) {
      comps.push({ kind: "single", length: 1, topOrder: rankOrderInSuit(s.alias, trumpSuit, trumpRank), cards: [s] });
    }
    return comps;
  }

  // Mirror of match_tractors() in shengji_engine.py: lengths of the led tractors (longest first)
  // that fit side by side into the pairs available at each rank order, lexicographically maximal.
  function matchTractorLens(pairCounts, leadLens) {
    if (leadLens.length === 0) return [];
    const len = leadLens[0];
    const rest = leadLens.slice(1);
    let best = null;
    for (let start = 0; start + len <= pairCounts.length; start++) {
      let fits = true;
      for (let k = 0; k < len; k++) if (pairCounts[start + k] <= 0) fits = false;
      if (!fits) continue;
      const left = pairCounts.slice();
      for (let k = 0; k < len; k++) left[start + k] -= 1;
      const cand = [len].concat(matchTractorLens(left, rest));
      if (best === null || compareLens(cand, best) > 0) best = cand;
      if (best.length === leadLens.length) break;
    }
    if (best) return best;
    // No run is long enough: the longest one answers part of it, and the rest stays owed.
    let run = 0;
    let longest = 0;
    for (const n of pairCounts) {
      run = n > 0 ? run + 1 : 0;
      longest = Math.max(longest, run);
    }
    if (longest < 2) return [];
    return matchTractorLens(pairCounts, rest.concat(longest, len - longest).filter((n) => n >= 2).sort((a, b) => b - a));
  }

  function compareLens(a, b) {
    for (let i = 0; i < Math.min(a.length, b.length); i++) {
      if (a[i] !== b[i]) return a[i] - b[i];
    }
    return a.length - b.length;
  }

  function getForcedFollowIds(hand, leadCards, trumpSuit, trumpRank) {
    if (!leadCards || leadCards.length === 0 || !hand || hand.length === 0) return [];
    const need = leadCards.length;
    if (hand.length <= need) return hand.map((c) => c.id);

    const ls = effectiveSuit(leadCards[0].alias, trumpSuit, trumpRank);
    const inSuit = hand.filter((c) => effectiveSuit(c.alias, trumpSuit, trumpRank) === ls);

    // Insufficient (or exact) cards in led suit: all cards of led suit are forced!
    if (inSuit.length <= need) return inSuit.map((c) => c.id);

    if (need === 1) {
      if (new Set(inSuit.map((c) => c.alias)).size === 1) return [inSuit[0].id];
      return [];
    }

    // Mirror validate_shengji_follow: pairs & tractors required inside led suit
    const leadComps = decomposeSameSuit(leadCards, trumpSuit, trumpRank);
    const leadTractorLens = leadComps.filter((c) => c.kind === "tractor").map((c) => c.length);
    const leadTotalPairs = leadComps
      .filter((c) => c.kind === "tractor" || c.kind === "pair")
      .reduce((acc, c) => acc + c.length, 0);

    const byAlias = new Map();
    for (const c of inSuit) {
      if (!byAlias.has(c.alias)) byAlias.set(c.alias, []);
      byAlias.get(c.alias).push(c);
    }
    const pairByOrder = new Map(); // order -> array of pairs (usually 1)
    let availPairs = 0;
    for (const [alias, grp] of byAlias.entries()) {
      if (grp.length >= 2) {
        const o = rankOrderInSuit(alias, trumpSuit, trumpRank);
        if (!pairByOrder.has(o)) pairByOrder.set(o, []);
        pairByOrder.get(o).push({ alias, order: o, cards: grp.slice(0, 2) });
        availPairs += Math.floor(grp.length / 2);
      }
    }

    const forced = new Set();
    const reqPairs = Math.min(leadTotalPairs, availPairs);

    // 1. If every available pair in suit is strictly required to match lead pairs/tractors
    if (reqPairs > 0 && availPairs === reqPairs) {
      for (const plist of pairByOrder.values()) {
        for (const p of plist) {
          forced.add(p.cards[0].id);
          forced.add(p.cards[1].id);
        }
      }
    }

    // 2. A pair is forced when the led tractors can no longer be answered as fully without it
    if (leadTractorLens.length > 0) {
      const lens = leadTractorLens.slice().sort((a, b) => b - a);
      const counts = new Array(16).fill(0);
      for (const [o, plist] of pairByOrder.entries()) counts[o] = plist.length;
      const required = matchTractorLens(counts, lens);
      for (const [o, plist] of pairByOrder.entries()) {
        // Two different off-suit level pairs share an order, so neither one alone is forced
        if (required.length === 0 || plist.length !== 1) continue;
        const without = counts.slice();
        without[o] = 0;
        if (compareLens(matchTractorLens(without, lens), required) < 0) {
          forced.add(plist[0].cards[0].id);
          forced.add(plist[0].cards[1].id);
        }
      }
    }

    return Array.from(forced);
  }

  function calcCallStrength(aliases, trumpRank, numDecks) {
    const n = aliases.length;
    if (n === 0 || n > 2) return null;
    if (numDecks === 1) {
      if (n !== 1) return null;
      const a = aliases[0];
      if (a === "BJ") return { strength: 3, suit: "NT" };
      if (a === "SJ") return { strength: 2, suit: "NT" };
      if (a[0] === trumpRank && SUIT_META[a[1]]) return { strength: 1, suit: a[1] };
      return null;
    }
    if (n === 1) {
      const a = aliases[0];
      if (a === "SJ" || a === "BJ") return null;
      if (a[0] === trumpRank && SUIT_META[a[1]]) return { strength: 1, suit: a[1] };
      return null;
    }
    if (aliases[0] !== aliases[1]) return null;
    const a = aliases[0];
    if (a === "BJ") return { strength: 4, suit: "NT" };
    if (a === "SJ") return { strength: 3, suit: "NT" };
    if (a[0] === trumpRank && SUIT_META[a[1]]) return { strength: 2, suit: a[1] };
    return null;
  }

  // ==================== i18n ====================
  const params = new URLSearchParams(window.location.search);
  let lang = params.get("lang") === "en" ? "en" : "zh";
  const godRequested = ["1", "true", "yes", "on"].includes((params.get("god") || "").toLowerCase());
  let godModeActive = false;
  let godPanelOpen = true;

  const I18N = {
    zh: {
      title: "升级 · 拖拉机 · 80分",
      subtitle: "点击空位选择座位，输入昵称后入座",
      teamA: "队 A",
      teamB: "队 B",
      redealToast: "全员过牌，重新发牌！",
      autoOn: "托管",
      autoOff: "取消托管",
      autoOnceOff: "取消本局",
      autoOptOnce: "托管本局",
      autoOptAlways: "长期托管",
      autoBadge: "托管",
      autoOnceBadge: "本局托管",
      lapFmt: (n) => `+${n}圈`,
      resDefCardsTitle: "局中分牌",
      resKoudiTitle: "抠底分牌",
      resTotalLabel: "总分",
      noKoudiText: "未抠底",
      bankUp: "上庄",
      bankDown: "下庄",
      bankKeep: "连庄",
      winShort: "胜",
      noPtCardsShort: "无",
      seatNames: ["南 (0)", "东 (1)", "北 (2)", "西 (3)"],
      emptySeat: "点击入座",
      nameLabel: "昵称",
      namePlaceholder: "请输入昵称",
      sitBtn: "入座",
      trumpLabel: "当前主牌",
      scoreLabel: "闲家抓分",
      kittyLabel: "底牌",
      viewKittyHint: "点击查看",
      dealerKittyTitle: (pts) => `我的底牌（${pts} 分）`,
      dealer: "庄",
      ready: "准备",
      readyWaiting: "已准备",
      call: "亮主",
      reinforce: "加固",
      counter: "反主",
      pass: "过",
      bury: "埋底",
      play: "出牌",
      clear: "重选",
      lastRound: "上一轮",
      leave: "离开",
      noTrumpYet: "未亮主",
      passedCall: "已过",
      callerTag: "主",
      waitPlayers: "等待 4 名玩家入座",
      waitReady: "请点击「准备」开始发牌",
      waitReadyOthers: "等待其他玩家准备...",
      callHint: "点击下方花色或大小王按钮亮主 / 反主 / 加固，或点击「过」",
      dealingHint: (prog, tot, first) => `发牌中 ${prog}/${tot}${first ? `（先发：${first}）` : ""} — 亮起的按钮可立即亮主/反主`,
      waitingCall: "已选择「过」，等待其他玩家亮主/反主...",
      waitingCounter: "你已亮主，等待其他玩家反主或过...",
      buryHint: (sel, need, pts) => `请选择 ${need} 张底牌（已选 ${sel}/${need}，底牌分 ${pts}）`,
      waitBury: (name) => `等待庄家 ${name} 埋底...`,
      yourLead: "轮到你首引（同花色单牌/对子/拖拉机/甩牌）",
      yourFollow: (n) => `轮到你跟牌（需出 ${n} 张）`,
      waitTurn: (name) => `等待 ${name} 出牌...`,
      frameEndTitle: "本局结束",
      matchOverTitle: "整场胜利！",
      nextReady: "准备下一局",
      newMatch: "开始新比赛",
      reconnecting: "连接断开，正在重连...",
      disconnected: "掉线重连中",
      throwFailed: (name) => `${name} 甩牌失败！强制出最小被压牌组`,
      throwFailTitle: "甩牌失败！",
      throwFailSub: (name) => `${name} 的甩牌中有无法甩出的牌（已标红）`,
      noPtCardsYet: "暂无分牌",
      kittyFlipped: "底牌翻主",
      decksInfo: (d, k, t) => `${d} 副牌 · ${k} 张底牌 · ${t} 分上庄`,
      errors: {
        invalid_seat: "座位无效",
        invalid_name: "昵称不能为空，且不超过 24 字节",
        already_seated: "你已经入座",
        seat_taken: "该座位已被占用",
        invalid_call: "所选牌不能亮主",
        still_dealing: "发牌尚未结束，暂不能选择「过」",
        cannot_reinforce: "只能用同花色更强的牌加固",
        call_too_weak: "反主牌力必须强于当前亮主",
        invalid_kitty_count: "底牌数量不正确",
        throw_mixed_suit: "甩牌必须为同一花色",
        count_mismatch: "出牌张数必须与首家相同",
        must_follow_suit: "必须优先跟出首家花色",
        must_follow_pair: "手中有同花色对子时必须跟对",
        must_follow_tractor: "手中有同花色拖拉机时必须跟拖拉机",
        not_your_turn: "还没轮到你",
        invalid_play: "出牌不合法",
      },
      resDefScore: "闲家最终得分",
      resKittyPts: "底牌分数",
      resKoudi: "抠底加成",
      resWinner: "升级方",
      resDelta: "升级幅度",
      resBank: "上庄情况",
      resLevels: "当前等级",
      tookBankYes: "闲家上庄",
      tookBankNo: "庄家连庄（对家接庄）",
      matchWinText: (t) => `恭喜 ${t === 0 ? "队 A (0&2)" : "队 B (1&3)"} 打过 A 级夺冠！`,
    },
    en: {
      title: "Shengji · Tractor · 80 Pts",
      subtitle: "Pick an empty seat, enter your nickname, and sit down",
      teamA: "Team A",
      teamB: "Team B",
      redealToast: "All passed — redealing!",
      autoOn: "Auto",
      autoOff: "Cancel Auto",
      autoOnceOff: "Cancel Frame",
      autoOptOnce: "Auto This Frame",
      autoOptAlways: "Auto Always",
      autoBadge: "AUTO",
      autoOnceBadge: "F-AUTO",
      lapFmt: (n) => `L${n}`,
      resDefCardsTitle: "Play Point Cards",
      resKoudiTitle: "Koudi Point Cards",
      resTotalLabel: "Total",
      noKoudiText: "No koudi",
      bankUp: "Took Bank",
      bankDown: "Lost Bank",
      bankKeep: "Kept Bank",
      winShort: "W",
      noPtCardsShort: "None",
      seatNames: ["South (0)", "East (1)", "North (2)", "West (3)"],
      emptySeat: "Click to sit",
      nameLabel: "Nickname",
      namePlaceholder: "Enter nickname",
      sitBtn: "Sit Down",
      trumpLabel: "Trump",
      scoreLabel: "Defender Pts",
      kittyLabel: "Kitty",
      viewKittyHint: "View",
      dealerKittyTitle: (pts) => `Buried Kitty (${pts} pts)`,
      dealer: "D",
      ready: "READY",
      readyWaiting: "Ready!",
      call: "Call",
      reinforce: "Reinforce",
      counter: "Counter",
      pass: "Pass",
      bury: "Bury Kitty",
      play: "Play",
      clear: "Clear",
      lastRound: "Last Round",
      leave: "Leave",
      noTrumpYet: "No call yet",
      passedCall: "Pass",
      callerTag: "Call",
      waitPlayers: "Waiting for 4 players",
      waitReady: "Click READY to deal",
      waitReadyOthers: "Waiting for others to ready...",
      callHint: "Click an active suit or joker button to call/counter/reinforce, or Pass",
      dealingHint: (prog, tot, first) => `Dealing ${prog}/${tot}${first ? ` (first: ${first})` : ""} — lit buttons may call trump now`,
      waitingCall: "Passed. Waiting for other players...",
      waitingCounter: "You hold the call. Waiting for others to counter or pass...",
      buryHint: (sel, need, pts) => `Select ${need} cards to bury (${sel}/${need}, kitty pts: ${pts})`,
      waitBury: (name) => `Waiting for dealer ${name} to bury kitty...`,
      yourLead: "Your lead (single / pair / tractor / throw)",
      yourFollow: (n) => `Your turn to follow (${n} cards)`,
      waitTurn: (name) => `Waiting for ${name}...`,
      frameEndTitle: "Round Over",
      matchOverTitle: "Match Victory!",
      nextReady: "Ready Next Round",
      newMatch: "Start New Match",
      reconnecting: "Disconnected, reconnecting...",
      disconnected: "Reconnecting",
      throwFailed: (name) => `${name}'s throw failed! Forced to play smallest beaten group`,
      throwFailTitle: "THROW FAILED!",
      throwFailSub: (name) => `${name} cannot throw the red-tinted card(s)`,
      noPtCardsYet: "No point cards yet",
      kittyFlipped: "Kitty flipped",
      decksInfo: (d, k, t) => `${d} deck(s) · ${k} kitty cards · ${t} pts to take bank`,
      errors: {
        invalid_seat: "Invalid seat",
        invalid_name: "Invalid nickname",
        already_seated: "Already seated",
        seat_taken: "Seat already taken",
        invalid_call: "Selected cards cannot call trump",
        still_dealing: "Wait until dealing finishes before passing",
        cannot_reinforce: "Must reinforce with stronger card(s) of same suit",
        call_too_weak: "Counter call must be strictly stronger",
        invalid_kitty_count: "Wrong number of kitty cards",
        throw_mixed_suit: "Throw must be all one suit",
        count_mismatch: "Must play same number of cards as leader",
        must_follow_suit: "Must follow led suit",
        must_follow_pair: "Must follow pair when able",
        must_follow_tractor: "Must follow tractor when able",
        not_your_turn: "Not your turn",
        invalid_play: "Invalid play",
      },
      resDefScore: "Defender Score",
      resKittyPts: "Kitty Points",
      resKoudi: "Koudi Bonus",
      resWinner: "Upgrading Team",
      resDelta: "Levels Gained",
      resBank: "Dealer Next",
      resLevels: "Team Levels",
      tookBankYes: "Defenders take bank",
      tookBankNo: "Dealers keep bank (partner)",
      matchWinText: (t) => `${t === 0 ? "Team A (0&2)" : "Team B (1&3)"} passed A and won the match!`,
    },
  };

  function tr(key) {
    return I18N[lang][key];
  }

  // ==================== Test Mode ====================
  const testMode = params.get("test") === "1" || params.get("test") === "true";
  const testLatency = Math.max(50, Math.min(30000, parseInt(params.get("latency") || "500", 10) || 500));
  const testSeatParam = params.get("seat");
  const testPreferredSeat = testSeatParam !== null ? parseInt(testSeatParam, 10) : null;
  const testNameParam = params.get("name");
  let testTimer = null;
  let lastAutoKey = "";
  let pendingTestKey = "";

  // Set when this page is shown inside bot_table.html: four bots play and we only watch. That page decides
  // whose place we see the table from, and whether we see it live or an earlier trick.
  const watch = window.frameElement ? window.parent.BotTable || null : null;
  if (watch) document.documentElement.classList.add("watching");

  // ==================== State ====================
  const TOKEN_KEY = `shengji_token_${window.location.port || "default"}`;
  let token = sessionStorage.getItem(TOKEN_KEY) || "";
  let ws = null;
  let reconnectTimer = null;
  let state = null;
  let selectedSeat = 0;
  let avatarIdx = Math.floor(Math.random() * 20);
  let selectedCardIds = new Set();
  let lastAutoSelectedKey = "";
  let lastAutoCallPassKey = "";
  let autoFollowAllTimer = null;
  let autoFollowAllKey = "";
  let lastRoundPeeking = false;
  let lastRoundTimer = null;
  let dealerKittyOpen = false;
  let toastTimer = null;

  // ==================== DOM Refs ====================
  const $ = (id) => document.getElementById(id);
  const welcomeScreen = $("welcome-screen");
  const gameScreen = $("game-screen");
  const connBanner = $("conn-banner");
  const toastBanner = $("toast-banner");
  const resultModal = $("result-modal");
  const playerNameInput = $("player-name");
  const avtPreview = $("avt-preview");

  function nextActionId() {
    return `${Date.now()}-${Math.random().toString(36).slice(2, 9)}`;
  }

  function showToast(text, duration = 2600) {
    toastBanner.textContent = text;
    toastBanner.classList.remove("hidden");
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastBanner.classList.add("hidden"), duration);
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (ch) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    })[ch]);
  }

  function sendMsg(obj) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(obj));
    }
  }

  // ==================== WebSocket ====================
  function connectWS() {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const qp = new URLSearchParams();
    if (token) qp.set("token", token);
    if (godRequested) qp.set("god", "1");
    const q = qp.toString() ? `?${qp.toString()}` : "";
    ws = new WebSocket(`${proto}//${window.location.host}/ws${q}`);

    ws.onopen = () => {
      connBanner.classList.add("hidden");
      sendMsg({ type: "SYNC_REQUEST" });
    };

    ws.onmessage = (ev) => {
      let msg;
      try {
        msg = JSON.parse(ev.data);
      } catch (_) {
        return;
      }
      if (msg.type === "WELCOME") {
        if (msg.token) {
          token = msg.token;
          sessionStorage.setItem(TOKEN_KEY, token);
        }
        godModeActive = Boolean(msg.godMode);
        if (msg.godDenied) {
          showToast(lang === "zh" ? "上帝模式仅限服务器本机使用" : "God mode is localhost-only", 3600);
        }
        return;
      }
      if (msg.type === "DONOTSIT") {
        $("welcome-error").textContent = (tr("errors")[msg.reason]) || msg.reason;
        return;
      }
      if (msg.type === "REJECT") {
        const errText = (tr("errors")[msg.reason]) || msg.reason;
        showToast(errText, 2400);
        window.DH_AUDIO && window.DH_AUDIO.play("alarm2");
        return;
      }
      if (msg.type === "DEAL_START") {
        selectedCardIds.clear();
        window.DH_AUDIO && window.DH_AUDIO.play("deal");
        return;
      }
      if (msg.type === "REDEAL") {
        selectedCardIds.clear();
        showToast(tr("redealToast"), 2800);
        window.DH_AUDIO && window.DH_AUDIO.play("alarm2");
        return;
      }
      if (msg.type === "DEAL_CARD") {
        if (state && msg.seat === state.yourSeat) {
          window.DH_AUDIO && window.DH_AUDIO.play("deal");
        }
        return;
      }
      if (msg.type === "THROW_FAILED") {
        window.DH_AUDIO && window.DH_AUDIO.play("alarm2");
        return;
      }
      if (msg.type === "PLAYED") {
        window.DH_AUDIO && window.DH_AUDIO.play("play");
        if (msg.throwFailed && !msg.throwPending && state && state.seats[msg.seat]) {
          showToast(tr("throwFailed")(state.seats[msg.seat].name), 3600);
        }
        return;
      }
      if (msg.type === "TRICK_RESOLVED") {
        window.DH_AUDIO && window.DH_AUDIO.play("drop");
        return;
      }
      if (msg.type === "BURIED") {
        selectedCardIds.clear();
        return;
      }
      if (msg.type === "CONNRESET") {
        selectedCardIds.clear();
        lastAutoSelectedKey = "";
        lastAutoCallPassKey = "";
        cancelAutoFollowAll();
        dealerKittyOpen = false;
        resultModal.classList.add("hidden");
        return;
      }
      if (msg.type === "AI_ACTION") {
        if (!testMode || !state || msg.frameId !== state.frameId) return;
        const ids = Array.isArray(msg.cardIds) ? msg.cardIds : [];
        if (msg.mode === "CALL") {
          if (state.phase === "DEALING" && ids.length === 0) return; // cannot pass while dealing
          if (state.phase === "DEALING" || state.phase === "CALLING") {
            sendMsg({ type: "CALL", cardIds: ids, frameId: state.frameId, actionId: nextActionId() });
          }
        } else if (msg.mode === "BURY" && state.phase === "BURYING" && state.dealer === state.yourSeat) {
          if (ids.length === (state.kittySize || 8)) {
            sendMsg({ type: "BURY", cardIds: ids, frameId: state.frameId, actionId: nextActionId() });
          }
        } else if (msg.mode === "PLAY" && state.phase === "PLAYING" && state.currentTurn === state.yourSeat && msg.turnSeq === state.turnSeq) {
          const finalIds = ids.length > 0 ? ids : pickLegalPlayIds();
          if (finalIds.length > 0) {
            sendMsg({
              type: "PLAY",
              cardIds: finalIds,
              frameId: state.frameId,
              turnSeq: state.turnSeq,
              actionId: nextActionId(),
            });
          }
        }
        return;
      }
      if (watch && (msg.type === "SYNC" || msg.type === "REPLAY")) {
        watch.receive(msg);
        return;
      }
      if (msg.type === "SYNC") {
        const prevPhase = state ? state.phase : null;
        state = msg;
        if (prevPhase !== state.phase) {
          if (state.phase === "PLAYING" && prevPhase === "BURYING") selectedCardIds.clear();
          if (state.phase === "CALLING") selectedCardIds.clear();
          if (state.phase === "READY_CHECK" || state.phase === "LOBBY") selectedCardIds.clear();
          if (!["PLAYING", "THROW_FAILED", "ROUND_END", "FRAME_END"].includes(state.phase)) {
            dealerKittyOpen = false;
          }
          lastAutoSelectedKey = "";
          lastAutoCallPassKey = "";
        }
        // Drop any selected card IDs no longer in hand
        const handIds = new Set((state.myHand || []).map((c) => c.id));
        for (const id of Array.from(selectedCardIds)) {
          if (!handIds.has(id)) selectedCardIds.delete(id);
        }
        maybeAutoSelectForcedFollow();
        render();
        updateTimers();
        if (!maybeAutoFollowAll()) {
          maybeScheduleTestAction();
        }
      }
    };

  function shouldAutoFollowAll(st) {
    if (!st || st.phase !== "PLAYING") return false;
    const me = st.yourSeat;
    if (me === null || me === undefined) return false;
    if (st.currentTurn !== me || st.leader === me) return false;
    const meInfo = st.seats && st.seats[me];
    const leaderInfo = st.seats && st.seats[st.leader];
    if (!meInfo || meInfo.autoPlay || meInfo.autoPlayOnce || !leaderInfo || leaderInfo.handCount !== 0) return false;
    const hand = st.myHand || [];
    const lead = st.leadCards || [];
    // For single last card, the server's 0.5s auto-play handles it to avoid duplicate-submit race.
    return lead.length >= 2 && hand.length === lead.length;
  }

  function cancelAutoFollowAll() {
    if (autoFollowAllTimer) {
      clearTimeout(autoFollowAllTimer);
      autoFollowAllTimer = null;
    }
    autoFollowAllKey = "";
  }

  function maybeAutoFollowAll() {
    if (!shouldAutoFollowAll(state)) {
      cancelAutoFollowAll();
      return false;
    }
    const key = `${state.frameId}:${state.turnSeq}`;
    if (autoFollowAllKey === key) return true;
    cancelAutoFollowAll();
    if (testTimer) {
      clearTimeout(testTimer);
      testTimer = null;
      pendingTestKey = "";
    }
    autoFollowAllKey = key;
    const capturedFid = state.frameId;
    const capturedTseq = state.turnSeq;
    const ids = state.myHand.map((c) => c.id);
    selectedCardIds = new Set(ids);
    renderHand();
    renderActions(state.yourSeat);
    autoFollowAllTimer = setTimeout(() => {
      autoFollowAllTimer = null;
      if (autoFollowAllKey !== key) return;
      if (!ws || ws.readyState !== WebSocket.OPEN) return;
      if (state.frameId !== capturedFid || state.turnSeq !== capturedTseq) return;
      if (!shouldAutoFollowAll(state)) return;
      const playIds = (state.myHand || []).map((c) => c.id);
      if (playIds.length === 0) return;
      selectedCardIds.clear();
      sendMsg({
        type: "PLAY",
        cardIds: playIds,
        frameId: state.frameId,
        turnSeq: state.turnSeq,
        actionId: nextActionId(),
      });
    }, 350);
    return true;
  }

  function maybeAutoSelectForcedFollow() {
    if (testMode || !state) return;
    const me = state.yourSeat;
    if (me === null || me === undefined) return;
    const meInfo = state.seats[me];
    if (!meInfo || meInfo.autoPlay || meInfo.autoPlayOnce) return;
    if (state.phase !== "PLAYING" || state.currentTurn !== me) return;
    if (!state.leadCards || state.leadCards.length === 0) return;
    const key = `${state.frameId}:${state.turnSeq}`;
    if (key === lastAutoSelectedKey) return;
    const forced = getForcedFollowIds(state.myHand || [], state.leadCards, state.trumpSuit, state.trumpRank);
    lastAutoSelectedKey = key;
    if (forced.length > 0 && selectedCardIds.size === 0) {
      selectedCardIds = new Set(forced);
    }
  }

    ws.onclose = () => {
      cancelAutoFollowAll();
      lastAutoKey = ""; // an answer still on its way is lost: ask again after reconnecting
      connBanner.textContent = tr("reconnecting");
      connBanner.classList.remove("hidden");
      if (reconnectTimer) clearTimeout(reconnectTimer);
      reconnectTimer = setTimeout(connectWS, 1500);
    };
  }

  // ==================== Rendering ====================
  function updateLangButtons() {
    document.querySelectorAll(".lang-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.lang === lang);
    });
  }

  function showWatched(seen) {
    state = seen;
    render();
    updateTimers();
  }

  function render() {
    updateLangButtons();
    if (!state) return;

    const seated = state.yourSeat !== null && state.yourSeat !== undefined;
    if (!seated) {
      document.body.className = "mode-welcome";
      welcomeScreen.classList.remove("hidden");
      gameScreen.classList.add("hidden");
      resultModal.classList.add("hidden");
      renderWelcome();
      renderGodPanel();
    } else {
      document.body.className = "mode-game";
      welcomeScreen.classList.add("hidden");
      gameScreen.classList.remove("hidden");
      renderGame();
      renderGodPanel();
    }
  }

  function renderGodPanel() {
    const badge = $("god-badge");
    const panel = $("god-panel");
    const body = $("god-panel-body");
    const title = $("god-panel-title");
    if (!badge || !panel || !body || !title) return;
    const active = Boolean(godModeActive && state && state.godMode);
    if (!active) {
      badge.classList.add("hidden");
      panel.classList.add("hidden");
      return;
    }
    badge.textContent = lang === "zh" ? "👁 上帝模式" : "👁 GOD MODE";
    badge.classList.toggle("shift-right", testMode);
    badge.classList.remove("hidden");
    const me = state.yourSeat;
    const seated = me !== null && me !== undefined;
    title.textContent = lang === "zh"
      ? (seated ? "👁 上帝模式 · 其他玩家手牌与底牌" : "👁 上帝观战 · 全部玩家手牌与底牌")
      : (seated ? "👁 God Mode · Other Hands & Kitty" : "👁 God View · All Hands & Kitty");

    const order = seated
      ? [(me + 2) % 4, (me + 3) % 4, (me + 1) % 4]
      : [0, 1, 2, 3];
    const dirLabel = (sIdx) => {
      if (!seated) {
        return lang === "zh" ? ["南 0", "东 1", "北 2", "西 3"][sIdx] : ["S 0", "E 1", "N 2", "W 3"][sIdx];
      }
      const rel = (sIdx - me + 4) % 4;
      return lang === "zh" ? ["南", "东", "北", "西"][rel] : ["S", "E", "N", "W"][rel];
    };

    const cardHtml = (c, idx) => {
      const isT = isTrumpCard(c.alias, state.trumpSuit, state.trumpRank);
      return `<span class="god-card-wrap" style="z-index:${idx + 1}" title="${c.alias}"><img src="${cardSrc(c.alias)}" alt="${c.alias}" />${isT ? `<span class="card-trump-dot">${lang === "zh" ? "主" : "T"}</span>` : ""}</span>`;
    };

    const rows = [];
    for (const sIdx of order) {
      const info = state.seats[sIdx];
      if (!info) continue;
      const cards = Array.isArray(info.hand) ? info.hand : [];
      const badges = [];
      if (state.dealer === sIdx) badges.push(`<span class="p-badge dealer">${tr("dealer")}</span>`);
      if (state.callSeat === sIdx) badges.push(`<span class="p-badge caller">${tr("callerTag")}</span>`);
      const cardsHtml = cards.length > 0
        ? cards.map(cardHtml).join("")
        : `<span class="god-empty">${lang === "zh" ? "无手牌" : "No cards"}</span>`;
      rows.push(`
        <div class="god-row">
          <div class="god-row-head">
            <span class="god-dir">${dirLabel(sIdx)}</span>
            <span class="god-team-dot ${sIdx % 2 === 0 ? "team-a" : "team-b"}"></span>
            <span>${escapeHtml(info.name)}</span>
            ${badges.join("")}
            <span class="god-cnt">${cards.length} ${lang === "zh" ? "张" : "cards"}</span>
          </div>
          <div class="god-cards">${cardsHtml}</div>
        </div>
      `);
    }

    const kittyCards = Array.isArray(state.godKitty) ? state.godKitty : [];
    if (kittyCards.length > 0) {
      rows.push(`
        <div class="god-row">
          <div class="god-row-head">
            <span class="god-dir">${tr("kittyLabel")}</span>
            <span class="god-cnt">${kittyCards.length} ${lang === "zh" ? "张" : "cards"}</span>
          </div>
          <div class="god-cards">${kittyCards.map(cardHtml).join("")}</div>
        </div>
      `);
    }

    if (rows.length === 0) {
      rows.push(`<div class="god-empty">${lang === "zh" ? "暂无玩家入座" : "No players seated"}</div>`);
    }
    body.innerHTML = rows.join("");
    panel.classList.toggle("hidden", !godPanelOpen);
  }

  function renderWelcome() {
    $("welcome-title").textContent = tr("title");
    $("welcome-subtitle").textContent = tr("subtitle");
    $("legend-team-a").textContent = tr("teamA");
    $("legend-team-b").textContent = tr("teamB");
    $("name-label").textContent = tr("nameLabel");
    playerNameInput.placeholder = tr("namePlaceholder");
    $("sit-btn").textContent = tr("sitBtn");
    const cfg = state.config || {};
    $("welcome-decks-info").textContent = tr("decksInfo")(
      cfg.numDecks || 2,
      cfg.kittySize || 8,
      cfg.scoreThreshold || 80
    );
    avtPreview.src = avatarSrc(avatarIdx);

    document.querySelectorAll(".seat-slot").forEach((slot) => {
      const sIdx = parseInt(slot.dataset.seat, 10);
      const info = state.seats[sIdx];
      const teamCls = sIdx % 2 === 0 ? "team-a" : "team-b";
      slot.className = `seat-slot ${sIdx === 0 ? "seat-south" : sIdx === 1 ? "seat-east" : sIdx === 2 ? "seat-north" : "seat-west"} ${teamCls}`;
      if (info) {
        slot.classList.add("occupied");
        slot.innerHTML = `
          <div class="slot-title">${tr("seatNames")[sIdx]}</div>
          <img src="${avatarSrc(info.avatar)}" alt="" />
          <div class="slot-name">${escapeHtml(info.name)}</div>
        `;
      } else {
        if (sIdx === selectedSeat) slot.classList.add("selected");
        slot.innerHTML = `
          <div class="slot-title">${tr("seatNames")[sIdx]}</div>
          <div class="slot-name">${tr("emptySeat")}</div>
        `;
      }
    });
  }

  function renderGame() {
    const me = state.yourSeat;
    const cfg = state.config || {};
    const threshold = cfg.scoreThreshold || 80;
    const step = cfg.scoreStep || 40;
    const totalPts = cfg.numDecks === 1 ? 100 : 200;

    // HUD: Trump
    $("hud-trump-label").textContent = tr("trumpLabel");
    $("trump-rank").textContent = state.trumpRank || "2";
    const tSym = $("trump-symbol");
    if (state.trumpSuit && SUIT_META[state.trumpSuit]) {
      const m = SUIT_META[state.trumpSuit];
      tSym.textContent = state.trumpSuit === "NT" ? (lang === "zh" ? "无主" : "NT") : m.sym;
      tSym.className = `trump-sym ${m.cls}`;
    } else {
      tSym.textContent = "—";
      tSym.className = "trump-sym";
    }
    if (state.callSeat !== null && state.callSeat !== undefined && state.seats[state.callSeat]) {
      $("trump-caller").textContent = `(${state.seats[state.callSeat].name})`;
    } else {
      $("trump-caller").textContent = state.trumpSuit ? "" : `(${tr("noTrumpYet")})`;
    }

    // HUD: Team levels, member names & dealer
    $("lbl-team-0").textContent = tr("teamA");
    $("lbl-team-1").textContent = tr("teamB");
    $("lv-team-0").textContent = (state.teamLevelRanks && state.teamLevelRanks[0]) || "2";
    $("lv-team-1").textContent = (state.teamLevelRanks && state.teamLevelRanks[1]) || "2";
    const laps = state.teamLaps || [0, 0];
    $("lap-team-0").textContent = laps[0] > 0 ? tr("lapFmt")(laps[0]) : "";
    $("lap-team-0").classList.toggle("hidden", !(laps[0] > 0));
    $("lap-team-1").textContent = laps[1] > 0 ? tr("lapFmt")(laps[1]) : "";
    $("lap-team-1").classList.toggle("hidden", !(laps[1] > 0));
    $("tmem-0-0").textContent = state.seats[0] ? state.seats[0].name : "—";
    $("tmem-0-1").textContent = state.seats[2] ? state.seats[2].name : "—";
    $("tmem-1-0").textContent = state.seats[1] ? state.seats[1].name : "—";
    $("tmem-1-1").textContent = state.seats[3] ? state.seats[3].name : "—";
    const dTeam = state.dealer !== null && state.dealer !== undefined ? state.dealer % 2 : null;
    $("dpip-0").textContent = tr("dealer");
    $("dpip-1").textContent = tr("dealer");
    $("dpip-0").classList.toggle("hidden", dTeam !== 0);
    $("dpip-1").classList.toggle("hidden", dTeam !== 1);

    // HUD: Defender Score & won point cards
    $("hud-score-label").textContent = tr("scoreLabel");
    const defScore = state.defenderScore || 0;
    $("hud-score-val").textContent = `${defScore} / ${threshold}`;
    const pct = Math.min(100, (defScore / totalPts) * 100);
    $("score-bar-fill").style.width = `${pct}%`;
    $("score-mark-step").style.left = `${(step / totalPts) * 100}%`;
    $("score-mark-thresh").style.left = `${(threshold / totalPts) * 100}%`;

    const ptStrip = $("defender-pt-cards");
    const ptCards = state.defenderPointCards || [];
    if (ptCards.length === 0) {
      ptStrip.innerHTML = `<span class="defender-pt-empty">${tr("noPtCardsYet")}</span>`;
    } else {
      ptStrip.innerHTML = ptCards
        .map((c) => `<img src="${cardSrc(c.alias)}" alt="${c.alias}" title="${rankLabel(c.alias)} (${c.points})" />`)
        .join("");
    }

    // Kitty tray & dealer buried-kitty viewer
    renderDealerKitty(me);

    // Top-right banner only when kitty flip determined trump (callSeat === null)
    const callBanner = $("call-banner");
    if ((state.callSeat === null || state.callSeat === undefined) && state.callCards && state.callCards.length > 0 && state.trumpSuit) {
      callBanner.classList.remove("hidden");
      const suitLbl = state.trumpSuit === "NT" ? (lang === "zh" ? "无主" : "NT") : SUIT_META[state.trumpSuit].sym;
      $("call-banner-text").textContent = `${tr("kittyFlipped")} (${suitLbl}):`;
      $("call-banner-cards").innerHTML = state.callCards.map((c) => `<img src="${cardSrc(c.alias)}" alt="${c.alias}" />`).join("");
    } else {
      callBanner.classList.add("hidden");
    }

    // Relative seat mapping: south=me, east=(me+1)%4, north=(me+2)%4, west=(me+3)%4
    const rel = {
      east: (me + 1) % 4,
      north: (me + 2) % 4,
      west: (me + 3) % 4,
    };

    const showCallerCards = (sIdx) =>
      state.callSeat === sIdx &&
      state.callCards &&
      state.callCards.length > 0 &&
      ["DEALING", "CALLING", "BURYING", "PLAYING", "THROW_FAILED", "ROUND_END", "FRAME_END"].includes(state.phase);
    const highlightCaller = (sIdx) =>
      state.callSeat === sIdx &&
      state.callCards &&
      state.callCards.length > 0 &&
      ["DEALING", "CALLING"].includes(state.phase);

    const ROBOT_SVG = `<svg viewBox="0 0 24 24" aria-hidden="true" focusable="false"><line x1="12" y1="3.5" x2="12" y2="7" stroke="currentColor" stroke-width="2" stroke-linecap="round"/><circle cx="12" cy="2.6" r="1.3" fill="currentColor"/><rect x="5" y="7" width="14" height="12" rx="3" fill="none" stroke="currentColor" stroke-width="2"/><rect x="2.2" y="11" width="2.4" height="4.2" rx="1" fill="currentColor"/><rect x="19.4" y="11" width="2.4" height="4.2" rx="1" fill="currentColor"/><circle cx="9.6" cy="12.2" r="1.4" fill="currentColor"/><circle cx="14.4" cy="12.2" r="1.4" fill="currentColor"/><line x1="9" y1="16" x2="15" y2="16" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>`;
    const renderAvatarHtml = (pInfo) => {
      const isAlways = !!pInfo.autoPlay;
      const isOnce = !isAlways && !!pInfo.autoPlayOnce;
      const autoCls = isAlways ? " auto-always" : (isOnce ? " auto-once" : "");
      const title = isAlways ? tr("autoBadge") : (isOnce ? tr("autoOnceBadge") : "");
      const overlay = (isAlways || isOnce)
        ? `<span class="p-auto-overlay${autoCls}" title="${escapeHtml(title)}">${ROBOT_SVG}</span>`
        : "";
      return `<span class="p-avatar-wrap"${title ? ` title="${escapeHtml(title)}"` : ""}><img class="p-avatar" src="${avatarSrc(pInfo.avatar)}" alt="" />${overlay}</span>`;
    };

    for (const [pos, sIdx] of Object.entries(rel)) {
      const zone = $(`pzone-${pos}`);
      const info = state.seats[sIdx];
      const teamCls = sIdx % 2 === 0 ? "team-a" : "team-b";
      const isTurn = (state.phase === "PLAYING" && state.currentTurn === sIdx) || (state.phase === "BURYING" && state.dealer === sIdx);
      const isCallerShown = showCallerCards(sIdx);
      const isCallerHL = highlightCaller(sIdx);
      zone.className = `player-zone zone-${pos} ${teamCls}${isCallerHL ? " caller-highlight" : ""}${isTurn ? " active-turn" : ""}${info && !info.connected ? " disconnected" : ""}`;
      if (!info) {
        zone.innerHTML = `<div class="p-meta"><div class="p-name">${tr("seatNames")[sIdx]}</div><div class="p-sub">—</div></div>`;
        continue;
      }
      const badges = [];
      if (state.dealer === sIdx) badges.push(`<span class="p-badge dealer">${tr("dealer")}</span>`);
      if (state.phase === "READY_CHECK" || state.phase === "LOBBY") {
        if (info.ready) badges.push(`<span class="p-badge ready">${tr("readyWaiting")}</span>`);
      } else if (state.phase === "DEALING" || state.phase === "CALLING") {
        if (state.callSeat === sIdx) badges.push(`<span class="p-badge caller">${tr("callerTag")}</span>`);
        else if (info.passedCall) badges.push(`<span class="p-badge pass">${tr("passedCall")}</span>`);
      } else if (isCallerShown) {
        badges.push(`<span class="p-badge caller">${tr("callerTag")}</span>`);
      }
      const callerStrip = isCallerShown
        ? `<div class="caller-cards-strip">${state.callCards.map((c) => `<img src="${cardSrc(c.alias)}" alt="${c.alias}" />`).join("")}</div>`
        : "";
      const sub = !info.connected ? tr("disconnected") : `${info.handCount} ${lang === "zh" ? "张" : "cards"}`;
      zone.innerHTML = `
        ${renderAvatarHtml(info)}
        <div class="p-meta">
          <div class="p-name">${escapeHtml(info.name)} ${badges.join("")}</div>
          <div class="p-sub">${sub}</div>
        </div>
        ${callerStrip}
      `;
    }

    // Self profile
    const meInfo = state.seats[me];
    const selfProf = $("self-profile");
    const myTurn = (state.phase === "PLAYING" && state.currentTurn === me) || (state.phase === "BURYING" && state.dealer === me);
    const iAmCallerShown = showCallerCards(me);
    const iAmCallerHL = highlightCaller(me);
    selfProf.className = `${me % 2 === 0 ? "team-a" : "team-b"}${iAmCallerHL ? " caller-highlight" : ""}${myTurn ? " active-turn" : ""}`;
    if (meInfo) {
      const badges = [];
      if (state.dealer === me) badges.push(`<span class="p-badge dealer">${tr("dealer")}</span>`);
      if (iAmCallerShown) badges.push(`<span class="p-badge caller">${tr("callerTag")}</span>`);
      if (state.phase === "CALLING" && meInfo.passedCall && state.callSeat !== me) badges.push(`<span class="p-badge pass">${tr("passedCall")}</span>`);
      const callerStrip = iAmCallerShown
        ? `<div class="caller-cards-strip">${state.callCards.map((c) => `<img src="${cardSrc(c.alias)}" alt="${c.alias}" />`).join("")}</div>`
        : "";
      selfProf.innerHTML = `
        ${renderAvatarHtml(meInfo)}
        <div class="p-meta">
          <div class="p-name">${escapeHtml(meInfo.name)} ${badges.join("")}</div>
          <div class="p-sub">${me % 2 === 0 ? tr("teamA") : tr("teamB")} · ${meInfo.handCount} ${lang === "zh" ? "张" : "cards"}</div>
        </div>
        ${callerStrip}
      `;
    }

    // Trick area
    renderTrickArea(me);

    // Actions & hand
    renderActions(me);
    renderHand();

    // Result modal
    renderResultModal();
  }

  function canDealerViewKitty(me) {
    return (
      state &&
      me !== null &&
      me !== undefined &&
      state.dealer === me &&
      ["PLAYING", "THROW_FAILED", "ROUND_END", "FRAME_END"].includes(state.phase) &&
      Array.isArray(state.kitty) &&
      state.kitty.length > 0
    );
  }

  function renderDealerKitty(me) {
    const tray = $("kitty-tray");
    const hint = $("kitty-view-hint");
    const pop = $("dealer-kitty-popover");
    const title = $("dealer-kitty-title");
    const cardsEl = $("dealer-kitty-cards");
    $("kitty-label").textContent = tr("kittyLabel");
    $("kitty-count").textContent = state.kittySize || 8;
    const allowed = canDealerViewKitty(me);
    if (!allowed) {
      dealerKittyOpen = false;
    }
    if (tray) {
      tray.classList.toggle("can-view", allowed);
      tray.classList.toggle("open", allowed && dealerKittyOpen);
      tray.setAttribute("role", allowed ? "button" : "region");
      if (allowed) {
        tray.setAttribute("tabindex", "0");
        tray.setAttribute("aria-expanded", dealerKittyOpen ? "true" : "false");
        tray.setAttribute("title", tr("viewKittyHint"));
      } else {
        tray.removeAttribute("tabindex");
        tray.removeAttribute("aria-expanded");
        tray.removeAttribute("title");
      }
    }
    if (hint) {
      hint.textContent = tr("viewKittyHint");
      hint.classList.toggle("hidden", !allowed);
    }
    if (!pop || !title || !cardsEl) return;
    if (!allowed || !dealerKittyOpen) {
      pop.classList.add("hidden");
      return;
    }
    const kitty = state.kitty;
    const pts = kitty.reduce((acc, c) => acc + cardPoints(c.alias), 0);
    title.textContent = tr("dealerKittyTitle")(pts);
    cardsEl.innerHTML = kitty.map((c, idx) => {
      const isT = isTrumpCard(c.alias, state.trumpSuit, state.trumpRank);
      const cp = cardPoints(c.alias);
      return `<span class="dk-card-wrap" style="z-index:${idx + 1}" title="${rankLabel(c.alias)}"><img src="${cardSrc(c.alias)}" alt="${c.alias}" />${isT ? `<span class="card-trump-dot">${lang === "zh" ? "主" : "T"}</span>` : ""}${cp > 0 ? `<span class="card-pt-badge">${cp}</span>` : ""}</span>`;
    }).join("");
    pop.classList.remove("hidden");
  }

  function renderTrickCardHtml(c, idx, extraCls = "") {
    const isT = isTrumpCard(c.alias, state.trumpSuit, state.trumpRank);
    return `<span class="trick-card-wrap${extraCls}" style="z-index:${idx + 1}"><img src="${cardSrc(c.alias)}" alt="${c.alias}" />${isT ? `<span class="card-trump-dot">${lang === "zh" ? "主" : "T"}</span>` : ""}</span>`;
  }

  function renderTrickArea(me) {
    const slotMap = {
      [me]: "south",
      [(me + 1) % 4]: "east",
      [(me + 2) % 4]: "north",
      [(me + 3) % 4]: "west",
    };
    ["north", "east", "south", "west"].forEach((pos) => {
      $(`tslot-${pos}`).innerHTML = "";
    });

    const showLast = lastRoundPeeking && state.lastTrick && Object.keys(state.lastTrick).length > 0;
    $("last-round-tag").classList.toggle("hidden", !showLast);
    const tfBanner = $("throw-fail-banner");
    tfBanner.classList.add("hidden");

    const winBadge = `<div class="trick-win-badge">${lang === "zh" ? "👑 最大" : "👑 Best"}</div>`;

    if (showLast) {
      for (const [sStr, cards] of Object.entries(state.lastTrick)) {
        const sIdx = parseInt(sStr, 10);
        const pos = slotMap[sIdx];
        if (!pos) continue;
        const isWin = state.lastTrickWinner === sIdx && cards.length > 0;
        const winCls = isWin ? " winner-highlight" : "";
        $(`tslot-${pos}`).innerHTML = `<div class="trick-cards${winCls}">${cards.map((c, idx) => renderTrickCardHtml(c, idx)).join("")}${isWin ? winBadge : ""}</div>`;
      }
      $("center-status").textContent = "";
      return;
    }

    if (state.phase === "THROW_FAILED" && state.throwFailPending) {
      const tf = state.throwFailPending;
      const pos = slotMap[tf.seat];
      const failSet = new Set(tf.failedCardIds || []);
      const name = state.seats[tf.seat] ? state.seats[tf.seat].name : "";
      if (tf.stage === "SHOWING") {
        if (pos) {
          $(`tslot-${pos}`).innerHTML = `<div class="trick-cards">${(tf.attempted || []).map((c, idx) => renderTrickCardHtml(c, idx, failSet.has(c.id) ? " failed-card" : "")).join("")}</div>`;
        }
        $("tf-title").textContent = tr("throwFailTitle");
        $("tf-sub").textContent = tr("throwFailSub")(name);
        tfBanner.classList.remove("hidden");
      }
      $("center-status").textContent = "";
      return;
    }

    if (state.currentTrick && state.currentTrick.length > 0) {
      for (const entry of state.currentTrick) {
        const pos = slotMap[entry.seat];
        if (!pos) continue;
        const isWin = state.currentTrickWinner === entry.seat && entry.cards && entry.cards.length > 0;
        const winCls = isWin ? " winner-highlight" : "";
        $(`tslot-${pos}`).innerHTML = `<div class="trick-cards${winCls}">${entry.cards.map((c, idx) => renderTrickCardHtml(c, idx)).join("")}${isWin ? winBadge : ""}</div>`;
      }
      $("center-status").textContent = "";
    } else if (state.phase === "LOBBY") {
      $("center-status").textContent = tr("waitPlayers");
    } else if (state.phase === "READY_CHECK" && !watch) {
      $("center-status").textContent = state.seats[me] && state.seats[me].ready ? tr("waitReadyOthers") : tr("waitReady");
    } else {
      $("center-status").textContent = "";
    }
  }

  function findCallableOptions(me) {
    const hand = state.myHand || [];
    const trRank = state.trumpRank;
    const decks = (state.config && state.config.numDecks) || 2;
    const curStr = state.callStrength || 0;
    const curSeat = state.callSeat;
    const curSuit = state.trumpSuit;

    const byAlias = {};
    for (const c of hand) {
      if (c.alias === "SJ" || c.alias === "BJ" || c.alias[0] === trRank) {
        (byAlias[c.alias] = byAlias[c.alias] || []).push(c);
      }
    }

    const opts = [];
    for (const [alias, cards] of Object.entries(byAlias)) {
      const candidates = [cards.slice(0, 1)];
      if (decks === 2 && cards.length >= 2) candidates.push(cards.slice(0, 2));
      for (const chosen of candidates) {
        const res = calcCallStrength(chosen.map((c) => c.alias), trRank, decks);
        if (!res) continue;
        if (curSeat !== null && curSeat !== undefined) {
          if (curSeat === me) {
            if (!(res.strength > curStr && res.suit === curSuit)) continue;
          } else {
            if (res.strength <= curStr) continue;
          }
        }
        opts.push({ alias, cardIds: chosen.map((c) => c.id), strength: res.strength, suit: res.suit });
      }
    }
    opts.sort((a, b) => b.strength - a.strength);
    return opts;
  }

  function getCallButtonDefinitions(me) {
    const hand = state.myHand || [];
    const trRank = state.trumpRank;
    const decks = (state.config && state.config.numDecks) || 2;
    const curStr = state.callStrength || 0;
    const curSeat = state.callSeat;
    const curSuit = state.trumpSuit;

    const byAlias = {};
    for (const c of hand) {
      if (c.alias === "SJ" || c.alias === "BJ" || c.alias[0] === trRank) {
        (byAlias[c.alias] = byAlias[c.alias] || []).push(c);
      }
    }

    function bestForAlias(alias) {
      const cards = byAlias[alias] || [];
      if (!cards.length) return null;
      const candidates = [];
      if (decks === 2 && cards.length >= 2) candidates.push(cards.slice(0, 2));
      candidates.push(cards.slice(0, 1));
      for (const chosen of candidates) {
        const res = calcCallStrength(chosen.map((c) => c.alias), trRank, decks);
        if (!res) continue;
        let kind = "call";
        if (curSeat !== null && curSeat !== undefined) {
          if (curSeat === me) {
            if (!(res.strength > curStr && res.suit === curSuit)) continue;
            kind = "reinforce";
          } else {
            if (res.strength <= curStr) continue;
            kind = "counter";
          }
        }
        return { cardIds: chosen.map((c) => c.id), count: chosen.length, strength: res.strength, suit: res.suit, kind };
      }
      return null;
    }

    return [
      { key: "BJ", label: lang === "zh" ? "无主" : "NT", colorCls: "red nt-btn", opt: bestForAlias("BJ") },
      { key: "SJ", label: lang === "zh" ? "无主" : "NT", colorCls: "black nt-btn", opt: bestForAlias("SJ") },
      { key: "S", label: "♠", colorCls: "black", opt: bestForAlias(`${trRank}S`) },
      { key: "H", label: "♥", colorCls: "red", opt: bestForAlias(`${trRank}H`) },
      { key: "C", label: "♣", colorCls: "black", opt: bestForAlias(`${trRank}C`) },
      { key: "D", label: "♦", colorCls: "red", opt: bestForAlias(`${trRank}D`) },
    ];
  }

  function ensureCallButtons(callBtnGroup) {
    if (callBtnGroup.dataset.initialized === "1" && callBtnGroup.children.length === 6) {
      return;
    }
    callBtnGroup.dataset.initialized = "1";
    callBtnGroup.innerHTML = "";
    for (let idx = 0; idx < 6; idx++) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.dataset.cidx = String(idx);
      const labelSpan = document.createElement("span");
      labelSpan.className = "tc-label";
      const badgeSpan = document.createElement("span");
      badgeSpan.className = "tc-badge hidden";
      btn.appendChild(labelSpan);
      btn.appendChild(badgeSpan);
      btn.addEventListener("click", () => {
        if (!state || state.yourSeat === null || state.yourSeat === undefined) return;
        if (state.phase !== "DEALING" && state.phase !== "CALLING") return;
        const freshDefs = getCallButtonDefinitions(state.yourSeat);
        const d = freshDefs[idx];
        if (!d || !d.opt) return;
        sendMsg({ type: "CALL", cardIds: d.opt.cardIds, frameId: state.frameId, actionId: nextActionId() });
        selectedCardIds.clear();
      });
      callBtnGroup.appendChild(btn);
    }
  }

  function renderActions(me) {
    const btnReady = $("btn-ready");
    const btnPass = $("btn-pass");
    const btnBury = $("btn-bury");
    const btnPlay = $("btn-play");
    const btnClear = $("btn-clear");
    const callBtnGroup = $("call-btn-group");
    const hint = $("action-hint");

    [btnReady, btnPass, btnBury, btnPlay, btnClear, callBtnGroup].forEach((el) => el.classList.add("hidden"));
    btnReady.textContent = tr("ready");
    btnPass.textContent = tr("pass");
    btnBury.textContent = tr("bury");
    btnPlay.textContent = tr("play");
    btnClear.textContent = tr("clear");
    $("btn-last").textContent = tr("lastRound");
    $("btn-leave").textContent = tr("leave");
    $("btn-last").disabled = !(state.lastTrick && Object.keys(state.lastTrick).length > 0);
    const meInfo = state.seats[me];
    const btnAuto = $("btn-auto");
    const autoMenu = $("auto-menu");
    const btnAutoOnce = $("btn-auto-once");
    const btnAutoAlways = $("btn-auto-always");
    if (btnAutoOnce) btnAutoOnce.textContent = tr("autoOptOnce");
    if (btnAutoAlways) btnAutoAlways.textContent = tr("autoOptAlways");
    if (btnAuto && meInfo) {
      const aMode = meInfo.autoPlayMode || (meInfo.autoPlay ? "always" : (meInfo.autoPlayOnce ? "once" : "off"));
      btnAuto.textContent = aMode === "always" ? tr("autoOff") : (aMode === "once" ? tr("autoOnceOff") : tr("autoOn"));
      btnAuto.classList.toggle("auto-active", aMode === "always");
      btnAuto.classList.toggle("auto-once-active", aMode === "once");
      if (aMode !== "off" && autoMenu) autoMenu.classList.add("hidden");
    }

    if (watch) {
      const nameOf = (seat) => (state.seats[seat] ? state.seats[seat].name : "");
      hint.textContent = state.phase === "DEALING"
        ? (lang === "zh" ? `发牌中 ${state.dealProgress || 0}/${state.dealTotal || 0}` : `Dealing ${state.dealProgress || 0}/${state.dealTotal || 0}`)
        : state.phase === "CALLING" ? (lang === "zh" ? "叫主中…" : "Calling trump…")
          : state.phase === "BURYING" ? tr("waitBury")(nameOf(state.dealer))
            : state.phase === "PLAYING" ? tr("waitTurn")(nameOf(state.currentTurn)) : "";
      return;
    }

    if (state.phase === "LOBBY" || state.phase === "READY_CHECK") {
      btnReady.classList.remove("hidden");
      btnReady.disabled = !!(meInfo && meInfo.ready);
      btnReady.textContent = meInfo && meInfo.ready ? tr("readyWaiting") : tr("ready");
      hint.textContent = meInfo && meInfo.ready ? tr("waitReadyOthers") : tr("waitReady");
      return;
    }

    if (state.phase === "DEALING" || state.phase === "CALLING") {
      const isDealing = state.phase === "DEALING";
      const defs = getCallButtonDefinitions(me);
      const anyValid = defs.some((d) => d.opt !== null);
      if (isDealing) {
        const ds = state.dealStartSeat;
        const firstName = ds !== null && ds !== undefined && state.seats[ds] ? state.seats[ds].name : "";
        hint.textContent = tr("dealingHint")(state.dealProgress || 0, state.dealTotal || 0, firstName);
      } else if (meInfo && meInfo.passedCall && !anyValid) {
        hint.textContent = tr(state.callSeat === me ? "waitingCounter" : "waitingCall");
      } else {
        hint.textContent = tr("callHint");
      }
      callBtnGroup.classList.remove("hidden");
      ensureCallButtons(callBtnGroup);
      defs.forEach((d, idx) => {
        const btn = callBtnGroup.children[idx];
        if (!btn) return;
        const cls = `trump-call-btn ${d.colorCls}`;
        if (btn.className !== cls) btn.className = cls;
        const shouldDisable = !d.opt;
        if (btn.disabled !== shouldDisable) btn.disabled = shouldDisable;
        const labelSpan = btn.querySelector(".tc-label");
        if (labelSpan && labelSpan.textContent !== d.label) labelSpan.textContent = d.label;
        const badgeSpan = btn.querySelector(".tc-badge");
        if (badgeSpan) {
          let badgeText = "";
          if (d.opt) {
            if (d.opt.kind === "reinforce") badgeText = lang === "zh" ? "加" : "+";
            else if (d.opt.kind === "counter") badgeText = lang === "zh" ? "反" : "!";
            else if (d.opt.count === 2) badgeText = lang === "zh" ? "对" : "2×";
          }
          if (badgeText) {
            if (badgeSpan.textContent !== badgeText) badgeSpan.textContent = badgeText;
            badgeSpan.classList.remove("hidden");
          } else {
            badgeSpan.classList.add("hidden");
          }
        }
      });

      btnPass.classList.remove("hidden");
      btnPass.disabled = isDealing || !!(meInfo && meInfo.passedCall);
      return;
    }

    if (state.phase === "BURYING") {
      if (state.dealer === me) {
        const need = state.kittySize || 8;
        const selCards = (state.myHand || []).filter((c) => selectedCardIds.has(c.id));
        const pts = selCards.reduce((acc, c) => acc + cardPoints(c.alias), 0);
        hint.textContent = tr("buryHint")(selCards.length, need, pts);
        btnBury.classList.remove("hidden");
        btnClear.classList.remove("hidden");
        btnBury.disabled = selCards.length !== need;
      } else {
        const dName = state.dealer !== null && state.seats[state.dealer] ? state.seats[state.dealer].name : "";
        hint.textContent = tr("waitBury")(dName);
      }
      return;
    }

    if (state.phase === "PLAYING") {
      const isMyTurn = state.currentTurn === me;
      btnPlay.classList.remove("hidden");
      btnClear.classList.remove("hidden");
      btnPlay.disabled = !isMyTurn || selectedCardIds.size === 0;
      btnClear.disabled = selectedCardIds.size === 0;
      if (isMyTurn) {
        hint.textContent = state.leadCards && state.leadCards.length > 0
          ? tr("yourFollow")(state.leadCards.length)
          : tr("yourLead");
      } else {
        const tName = state.seats[state.currentTurn] ? state.seats[state.currentTurn].name : "";
        hint.textContent = tr("waitTurn")(tName);
      }
      return;
    }

    hint.textContent = "";
  }

  function layoutHandCards() {
    const container = $("hand-container");
    if (!container) return;
    const cards = container.querySelectorAll(".hand-card");
    const n = cards.length;
    if (n === 0) return;
    const cardRect = cards[0].getBoundingClientRect();
    const cardW = cardRect.width > 10 ? cardRect.width : 80;
    const availW = Math.max(240, container.clientWidth - 16);
    let suitGaps = 0;
    for (let i = 1; i < n; i++) {
      if (cards[i].classList.contains("suit-gap")) suitGaps++;
    }
    let step = cardW * 0.38;
    let gapExtra = cardW * 0.24;
    const needW = (st, ge) => cardW + (n - 1) * st + suitGaps * ge;
    if (n > 1 && needW(step, gapExtra) > availW) {
      gapExtra = Math.min(gapExtra, cardW * 0.12);
      step = (availW - cardW - suitGaps * gapExtra) / (n - 1);
      if (step < Math.max(15, cardW * 0.20)) {
        gapExtra = Math.max(2, cardW * 0.05);
        step = Math.max(12, Math.min(cardW * 0.38, (availW - cardW - suitGaps * gapExtra) / (n - 1)));
      } else {
        step = Math.min(cardW * 0.38, step);
      }
    }
    for (let i = 0; i < n; i++) {
      if (i === 0) {
        cards[i].style.marginLeft = "0px";
      } else {
        const isGap = cards[i].classList.contains("suit-gap");
        const ml = -(cardW - step - (isGap ? gapExtra : 0));
        cards[i].style.marginLeft = `${ml.toFixed(1)}px`;
      }
    }
  }

  let _handResizeRaf = null;
  window.addEventListener("resize", () => {
    if (_handResizeRaf) cancelAnimationFrame(_handResizeRaf);
    _handResizeRaf = requestAnimationFrame(() => {
      _handResizeRaf = null;
      layoutHandCards();
    });
  });

  function renderHand() {
    const container = $("hand-container");
    const hand = state.myHand || [];
    const trumpSuit = state.trumpSuit;
    const trumpRank = state.trumpRank;
    let prevEff = null;
    // A card keeps its element as long as it is in the hand: a click is not lost when news from the table arrives between
    // pressing and releasing the button.
    const old = new Map();
    container.querySelectorAll(".hand-card").forEach((el) => old.set(el.dataset.key, el));
    hand.forEach((c, idx) => {
      const eff = effectiveSuit(c.alias, trumpSuit, trumpRank);
      const pts = cardPoints(c.alias);
      const isT = isTrumpCard(c.alias, trumpSuit, trumpRank);
      const key = `${c.id}:${c.alias}:${isT}:${lang}`;
      let el = old.get(key);
      old.delete(key);
      if (!el) {
        el = document.createElement("div");
        el.className = "hand-card";
        el.dataset.cid = c.id;
        el.dataset.key = key;
        el.innerHTML = `
          <img src="${cardSrc(c.alias)}" alt="${c.alias}" draggable="false" />
          ${isT ? `<span class="card-trump-dot">${lang === "zh" ? "主" : "T"}</span>` : ""}
          ${pts > 0 ? `<span class="card-pt-badge">${pts}</span>` : ""}
        `;
        if (!watch) el.onclick = () => {
          if (selectedCardIds.has(c.id)) selectedCardIds.delete(c.id);
          else selectedCardIds.add(c.id);
          renderActions(state.yourSeat);
          el.classList.toggle("selected", selectedCardIds.has(c.id));
        };
      }
      el.classList.toggle("suit-gap", prevEff !== null && eff !== prevEff);
      el.classList.toggle("selected", selectedCardIds.has(c.id));
      el.style.zIndex = String(idx + 1);
      prevEff = eff;
      if (container.children[idx] !== el) container.insertBefore(el, container.children[idx] || null);
    });
    old.forEach((el) => el.remove());
    layoutHandCards();
  }

  if (typeof window.attachCardDragSelect === "function") {
    window.attachCardDragSelect({
      container: $("hand-container"),
      cardSelector: ".hand-card",
      getId: (el) => parseInt(el.dataset.cid, 10),
      isEnabled: () => !watch && (state.myHand || []).length > 0,
      onToggle: (el, cid) => {
        if (selectedCardIds.has(cid)) selectedCardIds.delete(cid);
        else selectedCardIds.add(cid);
        el.classList.toggle("selected", selectedCardIds.has(cid));
      },
      onFinish: (count) => {
        if (count > 0) renderActions(state.yourSeat);
      },
    });
  }

  function renderResultModal() {
    const show = state.lastResult && (state.phase === "READY_CHECK" || state.phase === "MATCH_OVER");
    if (!show) {
      resultModal.classList.add("hidden");
      return;
    }
    const r = state.lastResult;
    const isOver = state.phase === "MATCH_OVER";
    $("res-title").textContent = isOver ? tr("matchOverTitle") : tr("frameEndTitle");

    const wb = $("res-winner-banner");
    if (isOver && state.matchWinnerTeam !== null && state.matchWinnerTeam !== undefined) {
      wb.textContent = tr("matchWinText")(state.matchWinnerTeam);
      wb.classList.remove("hidden");
    } else {
      wb.classList.add("hidden");
    }

    // Row 1: Symmetrical Team A / Levels / Team B
    const upTeam = r.upgradingTeam;
    const dealerTeam = r.dealerTeam;
    const defTeam = r.defenderTeam;
    const boxA = $("res-team-a-box");
    const boxB = $("res-team-b-box");
    boxA.className = `res-team-box team-a${upTeam === 0 ? " winner-glow" : ""}`;
    boxB.className = `res-team-box team-b${upTeam === 1 ? " winner-glow" : ""}`;
    $("res-team-a-name").textContent = tr("teamA");
    $("res-team-b-name").textContent = tr("teamB");
    $("res-tmem-0-0").textContent = state.seats[0] ? state.seats[0].name : "—";
    $("res-tmem-0-1").textContent = state.seats[2] ? state.seats[2].name : "—";
    $("res-tmem-1-0").textContent = state.seats[1] ? state.seats[1].name : "—";
    $("res-tmem-1-1").textContent = state.seats[3] ? state.seats[3].name : "—";

    const badgeFor = (t) => {
      if (r.tookBank) {
        if (t === defTeam) return { text: tr("bankUp"), cls: "gold" };
        if (t === dealerTeam) return { text: tr("bankDown"), cls: "down" };
      } else if (t === dealerTeam) {
        return { text: tr("bankKeep"), cls: "gold" };
      }
      return null; // 连闲无标识
    };
    const bA = badgeFor(0);
    const elBA = $("res-team-a-badge");
    if (bA) { elBA.textContent = bA.text; elBA.className = `res-bank-badge ${bA.cls}`; }
    else { elBA.className = "res-bank-badge hidden"; }
    const bB = badgeFor(1);
    const elBB = $("res-team-b-badge");
    if (bB) { elBB.textContent = bB.text; elBB.className = `res-bank-badge ${bB.cls}`; }
    else { elBB.className = "res-bank-badge hidden"; }

    const oldRanks = r.oldTeamLevelRanks || ["2", "2"];
    const newRanks = r.newTeamLevelRanks || state.teamLevelRanks || ["2", "2"];
    const newNums = r.teamLevels || state.teamLevels || [2, 2];
    const oldNums = r.oldTeamLevels || newNums;
    const newLaps = r.teamLaps || state.teamLaps || [0, 0];
    const renderLvSlot = (t, side) => {
      const changed = newNums[t] !== oldNums[t];
      const newDisp = newRanks[t];
      const oldHtml = changed ? `<span class="res-lv-old">${oldRanks[t]}</span>` : "";
      const newHtml = `<span class="res-lv-new${changed ? " changed" : ""}">${newDisp}</span>`;
      const lapHtml = newLaps[t] > 0 ? `<span class="res-lv-lap">${tr("lapFmt")(newLaps[t])}</span>` : "";
      return side === "left" ? `${oldHtml}${newHtml}${lapHtml}` : `${lapHtml}${newHtml}${oldHtml}`;
    };
    $("res-level-a").innerHTML = renderLvSlot(0, "left");
    $("res-level-b").innerHTML = renderLvSlot(1, "right");

    // Row 2: Point cards equation box (play + koudi = total)
    $("res-def-cards-title").textContent = tr("resDefCardsTitle");
    const defPtCards = r.defenderPointCards || [];
    $("res-def-cards").innerHTML = defPtCards.length > 0
      ? defPtCards.map((c, idx) => `<img src="${cardSrc(c.alias)}" alt="${c.alias}" style="z-index:${idx + 1}" />`).join("")
      : `<span class="res-no-koudi">${tr("noPtCardsShort")}</span>`;
    const playScore = r.playScore !== undefined ? r.playScore : (r.defenderScore - (r.kittyBonus || 0));
    $("res-play-score").textContent = String(playScore);

    $("res-koudi-title").textContent = tr("resKoudiTitle");
    const kittyPtCards = r.kittyPointCards || [];
    const kBadge = $("res-koudi-mult-badge");
    if (r.koudi && kittyPtCards.length > 0) {
      kBadge.textContent = `×${r.kittyMult}`;
      kBadge.classList.remove("hidden");
      $("res-koudi-cards").innerHTML = kittyPtCards
        .map((c, idx) => `<img src="${cardSrc(c.alias)}" alt="${c.alias}" style="z-index:${idx + 1}" />`)
        .join("");
      $("res-koudi-score").textContent = String(r.kittyBonus);
    } else {
      kBadge.classList.add("hidden");
      $("res-koudi-cards").innerHTML = `<span class="res-no-koudi">${tr("noKoudiText")}</span>`;
      $("res-koudi-score").textContent = "0";
    }
    $("res-total-label").textContent = tr("resTotalLabel");
    $("res-total-score").textContent = String(r.defenderScore);

    // Row 3: Kitty cards
    $("res-kitty-title").textContent = tr("kittyLabel");
    $("res-kitty-cards").innerHTML = (r.kitty || []).map((c) => `<img src="${cardSrc(c.alias)}" alt="${c.alias}" />`).join("");

    const meInfo = state.seats[state.yourSeat];
    const btn = $("res-ready-btn");
    btn.textContent = meInfo && meInfo.ready ? tr("readyWaiting") : (isOver ? tr("newMatch") : tr("nextReady"));
    btn.disabled = !!(meInfo && meInfo.ready);
    if (watch) {
      btn.textContent = lang === "zh" ? "下一局" : "Next frame";
      btn.disabled = false;
    }
    resultModal.classList.remove("hidden");
    renderEndInitialHands(r);
  }

  function renderEndInitialHands(r) {
    const hands = r.initialHands;
    const nEl = $("res-hand-north");
    const sEl = $("res-hand-south");
    const wEl = $("res-hand-west");
    const eEl = $("res-hand-east");
    if (!nEl || !sEl || !wEl || !eEl) return;
    if (!Array.isArray(hands) || hands.length !== 4) {
      [nEl, sEl, wEl, eEl].forEach((el) => { el.innerHTML = ""; el.classList.add("hidden"); });
      return;
    }

    const me = (state.yourSeat !== null && state.yourSeat !== undefined) ? state.yourSeat : 0;
    const ts = r.trumpSuit !== undefined ? r.trumpSuit : state.trumpSuit;
    const trk = r.trumpRank || state.trumpRank || "2";
    const altSide = {
      S: ["H", "C", "D"],
      C: ["H", "S", "D"],
      H: ["S", "D", "C"],
      D: ["S", "H", "C"],
    };
    const suitOrder = ["TRUMP", ...(altSide[ts] || ["H", "S", "D", "C"])];
    const suitMeta = {
      TRUMP: { label: lang === "zh" ? "主" : "T", cls: "trump" },
      S: { label: "♠", cls: "black" },
      C: { label: "♣", cls: "black" },
      H: { label: "♥", cls: "red" },
      D: { label: "♦", cls: "red" },
    };

    const cardHtml = (c, idx, extraCls = "") => {
      const isT = isTrumpCard(c.alias, ts, trk);
      return `<span class="res-end-card${extraCls}" style="z-index:${idx + 1}" title="${c.alias}"><img src="${cardSrc(c.alias)}" alt="${c.alias}" />${isT ? `<span class="card-trump-dot">${lang === "zh" ? "主" : "T"}</span>` : ""}</span>`;
    };

    const headHtml = (absSeat, dirLbl) => {
      const info = state.seats[absSeat];
      const name = info ? escapeHtml(info.name) : `${absSeat}`;
      const cards = hands[absSeat] || [];
      return `
        <div class="res-edge-head">
          <span class="edge-dir">${dirLbl}</span>
          <span class="god-team-dot ${absSeat % 2 === 0 ? "team-a" : "team-b"}"></span>
          <span>${name}</span>
          <span class="edge-cnt">${cards.length} ${lang === "zh" ? "张" : "cards"}</span>
        </div>
      `;
    };

    const fitRowOverlap = (rowEl, availW) => {
      const cards = rowEl.querySelectorAll(".res-end-card");
      const n = cards.length;
      if (n <= 1) return;
      const cw = cards[0].getBoundingClientRect().width || 40;
      let gaps = 0;
      for (let i = 1; i < n; i++) {
        if (cards[i].classList.contains("suit-gap")) gaps++;
      }
      let step = cw * 0.48;
      let ge = cw * 0.30;
      if (cw + (n - 1) * step + gaps * ge > availW) {
        ge = Math.min(ge, cw * 0.14);
        step = Math.max(12, Math.min(cw * 0.48, (availW - cw - gaps * ge) / (n - 1)));
      }
      for (let i = 0; i < n; i++) {
        if (i === 0) cards[i].style.marginLeft = "0px";
        else {
          const isGap = cards[i].classList.contains("suit-gap");
          cards[i].style.marginLeft = `${(-(cw - step - (isGap ? ge : 0))).toFixed(1)}px`;
        }
      }
    };

    const renderFlatEdge = (el, absSeat, dirLbl) => {
      const cards = hands[absSeat] || [];
      el.classList.remove("hidden");
      let prev = null;
      const inner = cards.map((c, idx) => {
        const es = effectiveSuit(c.alias, ts, trk);
        const gapCls = prev !== null && es !== prev ? " suit-gap" : "";
        prev = es;
        return cardHtml(c, idx, gapCls);
      }).join("");
      el.innerHTML = `${headHtml(absSeat, dirLbl)}<div class="res-edge-row">${inner}</div>`;
      const row = el.querySelector(".res-edge-row");
      if (row) fitRowOverlap(row, Math.max(300, window.innerWidth - 64));
    };

    const renderSuitRowsEdge = (el, absSeat, dirLbl) => {
      const cards = hands[absSeat] || [];
      el.classList.remove("hidden");
      const grouped = new Map();
      for (const s of suitOrder) grouped.set(s, []);
      for (const c of cards) {
        const es = effectiveSuit(c.alias, ts, trk);
        if (!grouped.has(es)) grouped.set(es, []);
        grouped.get(es).push(c);
      }
      const rowsHtml = [];
      for (const s of suitOrder) {
        const list = grouped.get(s) || [];
        if (list.length === 0) continue;
        const sm = suitMeta[s] || { label: s, cls: "black" };
        rowsHtml.push(`
          <div class="res-suit-row">
            <span class="res-suit-tag ${sm.cls}">${sm.label}</span>
            <div class="res-suit-cards">${list.map((c, idx) => cardHtml(c, idx)).join("")}</div>
          </div>
        `);
      }
      el.innerHTML = `${headHtml(absSeat, dirLbl)}${rowsHtml.join("")}`;
      const sideAvail = Math.max(130, Math.min(255, (window.innerWidth - Math.min(680, window.innerWidth * 0.56)) / 2 - 58));
      el.querySelectorAll(".res-suit-cards").forEach((row) => fitRowOverlap(row, sideAvail));
    };

    const dirMap = lang === "zh" ? ["南", "东", "北", "西"] : ["S", "E", "N", "W"];
    renderFlatEdge(sEl, me, dirMap[0]);
    renderSuitRowsEdge(eEl, (me + 1) % 4, dirMap[1]);
    renderFlatEdge(nEl, (me + 2) % 4, dirMap[2]);
    renderSuitRowsEdge(wEl, (me + 3) % 4, dirMap[3]);
  }

  // ==================== Test Mode Automation ====================
  function pickLegalPlayIds() {
    const hand = state.myHand || [];
    if (!hand.length) return [];
    const lead = state.leadCards || [];
    if (lead.length === 0) {
      // Lead a random single card (occasionally a matching pair if available)
      const byA = {};
      for (const c of hand) (byA[c.alias] = byA[c.alias] || []).push(c);
      const pairs = Object.values(byA).filter((g) => g.length >= 2);
      if (pairs.length > 0 && Math.random() < 0.25) {
        const p = pairs[Math.floor(Math.random() * pairs.length)];
        return [p[0].id, p[1].id];
      }
      return [hand[Math.floor(Math.random() * hand.length)].id];
    }

    const ls = effectiveSuit(lead[0].alias, state.trumpSuit, state.trumpRank);
    const inSuit = hand.filter((c) => effectiveSuit(c.alias, state.trumpSuit, state.trumpRank) === ls);
    const outSuit = hand.filter((c) => effectiveSuit(c.alias, state.trumpSuit, state.trumpRank) !== ls);
    const need = lead.length;

    if (inSuit.length <= need) {
      const chosen = inSuit.map((c) => c.id);
      const pool = [...outSuit].sort(() => Math.random() - 0.5);
      while (chosen.length < need && pool.length > 0) chosen.push(pool.pop().id);
      return chosen;
    }

    // Prefer pairs in suit when lead has >= 2 cards
    const byA = {};
    for (const c of inSuit) (byA[c.alias] = byA[c.alias] || []).push(c);
    const pairs = Object.values(byA).filter((g) => g.length >= 2);
    const chosen = [];
    const used = new Set();
    if (need >= 2) {
      // Try tractor pair first (just push pairs greedily sorted by order)
      pairs.sort((a, b) => (RANK_VALUES[a[0].alias[0]] || 15) - (RANK_VALUES[b[0].alias[0]] || 15));
      for (const p of pairs) {
        if (chosen.length + 2 <= need) {
          chosen.push(p[0].id, p[1].id);
          used.add(p[0].id);
          used.add(p[1].id);
        }
      }
    }
    const rem = inSuit.filter((c) => !used.has(c.id)).sort(() => Math.random() - 0.5);
    while (chosen.length < need && rem.length > 0) chosen.push(rem.pop().id);
    return chosen;
  }

  function maybeScheduleTestAction() {
    if (!testMode || !state) return;

    const me = state.yourSeat;
    let key = "";
    let fn = null;
    let delay = testLatency;
    // Ask at once: the server thinks while the delay runs, so the action takes max(delay, thinking time), not their sum.
    const ask = (mode, extra = {}) => {
      delay = 0;
      return () => sendMsg({ type: "AI_SUGGEST", mode, frameId: state.frameId, delay: testLatency, ...extra });
    };

    if (me === null || me === undefined) {
      let target = null;
      if (testPreferredSeat !== null && testPreferredSeat >= 0 && testPreferredSeat <= 3 && !state.seats[testPreferredSeat]) {
        target = testPreferredSeat;
      } else {
        target = state.seats.findIndex((s) => s === null);
      }
      if (target >= 0) {
        key = `sit-${target}`;
        fn = () => {
          const used = (state.seats || []).filter(Boolean).map((s) => s.name);
          const fallback = typeof window.pickRandomBotName === "function"
            ? window.pickRandomBotName(lang, used, `SJBot${target}`)
            : `SJBot${target}`;
          const name = testNameParam || fallback;
          sendMsg({ type: "SITDOWN", seat: target, avatar: target % 20, name });
        };
      }
    } else {
      const meInfo = state.seats[me];
      if ((state.phase === "READY_CHECK" || state.phase === "MATCH_OVER") && meInfo && !meInfo.ready) {
        key = `ready-${state.frameId}-${state.phase}`;
        fn = () => sendMsg({ type: "READY", frameId: state.frameId, actionId: nextActionId() });
      } else if (state.phase === "DEALING") {
        const defs = getCallButtonDefinitions(me);
        if (defs.some((d) => d.opt !== null)) {
          key = `dealcall-${state.frameId}-${state.callStrength}-${(state.myHand || []).length}`;
          delay = Math.min(testLatency, 450); // here it only limits how often the AI is asked
          fn = () => sendMsg({ type: "AI_SUGGEST", mode: "CALL", frameId: state.frameId });
        }
      } else if (state.phase === "CALLING" && meInfo && !meInfo.passedCall) {
        key = `call-${state.frameId}-${state.callStrength}-${me}`;
        fn = ask("CALL");
      } else if (state.phase === "BURYING" && state.dealer === me) {
        key = `bury-${state.frameId}`;
        fn = ask("BURY");
      } else if (state.phase === "PLAYING" && state.currentTurn === me) {
        key = `play-${state.frameId}-${state.turnSeq}`;
        fn = ask("PLAY", { turnSeq: state.turnSeq });
      }
    }

    // Never starve an in-flight DEALING call check on incoming 140ms DEAL_CARD SYNCs!
    if (testTimer && fn) {
      const dealPrefix = state.phase === "DEALING" ? `dealcall-${state.frameId}-${state.callStrength}-` : null;
      if (pendingTestKey === key || (dealPrefix && pendingTestKey.startsWith(dealPrefix))) {
        return;
      }
    }
    if (testTimer) {
      clearTimeout(testTimer);
      testTimer = null;
      pendingTestKey = "";
    }

    if (fn && key !== lastAutoKey) {
      const act = () => {
        testTimer = null;
        pendingTestKey = "";
        lastAutoKey = key;
        fn();
      };
      if (delay === 0) {
        act();
        return;
      }
      pendingTestKey = key;
      testTimer = setTimeout(act, delay);
    }
  }

  // ==================== UI Events ====================
  document.querySelectorAll(".lang-btn").forEach((b) => {
    b.onclick = () => {
      lang = b.dataset.lang;
      render();
      if (watch) watch.refresh();
    };
  });

  $("mute-btn").onclick = () => {
    if (!window.DH_AUDIO) return;
    const muted = window.DH_AUDIO.toggleMute();
    $("mute-btn").textContent = muted ? "🔇" : "🔊";
  };

  $("avt-prev").onclick = () => {
    avatarIdx = (avatarIdx + 19) % 20;
    avtPreview.src = avatarSrc(avatarIdx);
  };
  $("avt-next").onclick = () => {
    avatarIdx = (avatarIdx + 1) % 20;
    avtPreview.src = avatarSrc(avatarIdx);
  };

  document.querySelectorAll(".seat-slot").forEach((slot) => {
    slot.onclick = () => {
      const sIdx = parseInt(slot.dataset.seat, 10);
      if (state && !state.seats[sIdx]) {
        selectedSeat = sIdx;
        renderWelcome();
      }
    };
  });

  $("sit-btn").onclick = () => {
    $("welcome-error").textContent = "";
    const name = playerNameInput.value.trim();
    if (!name) {
      $("welcome-error").textContent = tr("errors").invalid_name;
      return;
    }
    sendMsg({ type: "SITDOWN", seat: selectedSeat, avatar: avatarIdx, name });
  };

  $("btn-ready").onclick = () => sendMsg({ type: "READY", frameId: state.frameId, actionId: nextActionId() });
  $("res-ready-btn").onclick = () => watch ? watch.next() : sendMsg({ type: "READY", frameId: state.frameId, actionId: nextActionId() });

  $("btn-pass").onclick = () => {
    sendMsg({ type: "CALL", cardIds: [], frameId: state.frameId, actionId: nextActionId() });
    selectedCardIds.clear();
  };
  $("btn-bury").onclick = () => {
    sendMsg({ type: "BURY", cardIds: Array.from(selectedCardIds), frameId: state.frameId, actionId: nextActionId() });
    selectedCardIds.clear();
  };
  $("btn-play").onclick = () => {
    sendMsg({
      type: "PLAY",
      cardIds: Array.from(selectedCardIds),
      frameId: state.frameId,
      turnSeq: state.turnSeq,
      actionId: nextActionId(),
    });
    selectedCardIds.clear();
  };
  $("btn-clear").onclick = () => {
    selectedCardIds.clear();
    renderHand();
    renderActions(state.yourSeat);
  };
  $("btn-last").onclick = () => {
    if (!state || !state.lastTrick || Object.keys(state.lastTrick).length === 0) return;
    lastRoundPeeking = true;
    renderTrickArea(state.yourSeat);
    if (lastRoundTimer) clearTimeout(lastRoundTimer);
    lastRoundTimer = setTimeout(() => {
      lastRoundPeeking = false;
      renderTrickArea(state.yourSeat);
    }, 1500);
  };
  const autoMenuWrap = $("auto-menu-wrap");
  const autoMenuEl = $("auto-menu");
  const btnAutoOnce = $("btn-auto-once");
  const btnAutoAlways = $("btn-auto-always");
  let sjAutoHoverTimer = null;
  function clearSjAutoHoverTimer() {
    if (sjAutoHoverTimer !== null) {
      clearTimeout(sjAutoHoverTimer);
      sjAutoHoverTimer = null;
    }
  }
  function openSjAutoMenuIfOff() {
    clearSjAutoHoverTimer();
    const meInfo = state && state.yourSeat !== null ? state.seats[state.yourSeat] : null;
    if (!meInfo || !autoMenuEl) return;
    const aMode = meInfo.autoPlayMode || (meInfo.autoPlay ? "always" : (meInfo.autoPlayOnce ? "once" : "off"));
    if (aMode === "off") {
      autoMenuEl.classList.remove("hidden");
    }
  }
  function scheduleCloseSjAutoMenu() {
    clearSjAutoHoverTimer();
    sjAutoHoverTimer = setTimeout(() => {
      sjAutoHoverTimer = null;
      if (autoMenuEl) autoMenuEl.classList.add("hidden");
    }, 120);
  }
  if (autoMenuWrap) {
    autoMenuWrap.addEventListener("mouseenter", openSjAutoMenuIfOff);
    autoMenuWrap.addEventListener("mouseleave", scheduleCloseSjAutoMenu);
  }
  $("btn-auto").onclick = (ev) => {
    ev.stopPropagation();
    const meInfo = state && state.yourSeat !== null ? state.seats[state.yourSeat] : null;
    if (!meInfo) return;
    const aMode = meInfo.autoPlayMode || (meInfo.autoPlay ? "always" : (meInfo.autoPlayOnce ? "once" : "off"));
    if (aMode !== "off") {
      clearSjAutoHoverTimer();
      if (autoMenuEl) autoMenuEl.classList.add("hidden");
      sendMsg({ type: "SET_AUTO", enabled: false, mode: "off" });
    } else {
      openSjAutoMenuIfOff();
    }
  };
  if (btnAutoOnce) {
    btnAutoOnce.onclick = (ev) => {
      ev.stopPropagation();
      clearSjAutoHoverTimer();
      if (autoMenuEl) autoMenuEl.classList.add("hidden");
      const meInfo = state && state.yourSeat !== null ? state.seats[state.yourSeat] : null;
      if (meInfo && meInfo.autoPlayMode === undefined) {
        showToast(lang === "zh" ? "当前服务端版本较旧，请先重启服务端以启用「托管本局」" : "Restart server to enable Auto This Frame", 3000);
        return;
      }
      sendMsg({ type: "SET_AUTO", enabled: false, mode: "once" });
    };
  }
  if (btnAutoAlways) {
    btnAutoAlways.onclick = (ev) => {
      ev.stopPropagation();
      clearSjAutoHoverTimer();
      if (autoMenuEl) autoMenuEl.classList.add("hidden");
      sendMsg({ type: "SET_AUTO", enabled: true, mode: "always" });
    };
  }
  document.addEventListener("click", (ev) => {
    if (autoMenuEl && autoMenuWrap && !autoMenuWrap.contains(ev.target)) {
      autoMenuEl.classList.add("hidden");
    }
  });
  window.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && autoMenuEl) {
      autoMenuEl.classList.add("hidden");
    }
  });
  $("btn-leave").onclick = () => {
    sendMsg({ type: "LEAVE" });
  };

  // Dealer buried-kitty popover toggle
  const kittyTrayEl = $("kitty-tray");
  const dkCloseEl = $("dealer-kitty-close");
  if (kittyTrayEl) {
    const toggleDealerKitty = () => {
      if (!state || !canDealerViewKitty(state.yourSeat)) return;
      dealerKittyOpen = !dealerKittyOpen;
      renderDealerKitty(state.yourSeat);
    };
    kittyTrayEl.onclick = toggleDealerKitty;
    kittyTrayEl.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        toggleDealerKitty();
      }
    });
  }
  if (dkCloseEl) {
    dkCloseEl.onclick = (ev) => {
      ev.stopPropagation();
      dealerKittyOpen = false;
      if (state) renderDealerKitty(state.yourSeat);
    };
  }
  window.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && dealerKittyOpen) {
      dealerKittyOpen = false;
      if (state) renderDealerKitty(state.yourSeat);
    }
  });

  function updateTimers() {
    const selfRow = $("self-timer-row");
    const selfPill = $("self-timer-pill");
    const tNorth = $("ttimer-north");
    const tWest = $("ttimer-west");
    const tEast = $("ttimer-east");
    const tSouth = $("ttimer-south");
    if (!selfRow || !selfPill) return;

    // Hide all timers first
    selfRow.classList.add("hidden");
    [tNorth, tWest, tEast, tSouth].forEach((el) => el && el.classList.add("hidden"));
    if (!state || state.yourSeat === null || state.yourSeat === undefined) return;
    const mySeat = state.yourSeat;
    const spotMap = {
      [mySeat]: tSouth,
      [(mySeat + 1) % 4]: tEast,
      [(mySeat + 2) % 4]: tNorth,
      [(mySeat + 3) % 4]: tWest,
    };

    // Calling countdown for every player still being waited on: above my own hand (auto-pass at 0s),
    // on the table for the others. The server marks a caller who cannot raise any further as passed.
    if (state.phase === "CALLING" && state.callDeadlineTs && state.callDeadlineTs > 0) {
      const me = state.yourSeat;
      const remMs = state.callDeadlineTs - Date.now();
      const rem = Math.max(0, Math.ceil(remMs / 1000));
      state.seats.forEach((info, seat) => {
        if (!info || info.passedCall) return;
        const el = seat === me ? selfPill : spotMap[seat];
        if (!el) return;
        el.textContent = `⏱ ${rem}s`;
        el.classList.toggle("urgent", rem <= 5);
        el.classList.remove("infinite", "hidden");
        if (seat === me) selfRow.classList.remove("hidden");
      });
      const meInfo = state.seats[me];
      if (remMs <= 0 && meInfo && !meInfo.passedCall && !watch) {
        const passKey = `${state.frameId}:${Math.round(state.callDeadlineTs)}`;
        if (passKey !== lastAutoCallPassKey) {
          lastAutoCallPassKey = passKey;
          sendMsg({ type: "CALL", cardIds: [], frameId: state.frameId, actionId: nextActionId() });
        }
      }
      return;
    }

    // Play countdown: on the table near whichever player is being waited on (including self)
    if (state.phase === "PLAYING") {
      const hasDeadline = state.turnDeadlineTs && state.turnDeadlineTs > 0;
      const isInfinite = !(state.config && state.config.turnTimeout > 0);
      if (hasDeadline || isInfinite) {
        let text = "⏱ ♾️";
        let urgent = false;
        let infinite = true;
        if (hasDeadline) {
          const rem = Math.max(0, Math.ceil((state.turnDeadlineTs - Date.now()) / 1000));
          text = `⏱ ${rem}s`;
          urgent = rem <= 5;
          infinite = false;
        }
        const target = spotMap[state.currentTurn];
        if (target) {
          target.textContent = text;
          target.classList.toggle("urgent", urgent);
          target.classList.toggle("infinite", infinite);
          target.classList.remove("hidden");
        }
      }
    }
  }
  setInterval(updateTimers, 200);

  // Init test badge
  if (testMode) {
    const badge = $("test-badge");
    badge.textContent = `TEST (SO-ISMCTS AI) · ${testLatency}ms${testPreferredSeat !== null ? ` · seat ${testPreferredSeat}` : ""}`;
    badge.classList.remove("hidden");
  }

  // Init god panel toggle & drag
  const godBadge = $("god-badge");
  const godPanel = $("god-panel");
  const godHeader = $("god-panel-header");
  const godClose = $("god-panel-close");
  if (godBadge) {
    godBadge.onclick = () => {
      godPanelOpen = !godPanelOpen;
      renderGodPanel();
    };
  }
  if (godClose) {
    godClose.onclick = (ev) => {
      ev.stopPropagation();
      godPanelOpen = false;
      renderGodPanel();
    };
  }
  if (godHeader && godPanel) {
    let dragging = false, ox = 0, oy = 0;
    godHeader.addEventListener("pointerdown", (ev) => {
      if (ev.target === godClose) return;
      dragging = true;
      const r = godPanel.getBoundingClientRect();
      ox = ev.clientX - r.left;
      oy = ev.clientY - r.top;
      godHeader.setPointerCapture(ev.pointerId);
    });
    godHeader.addEventListener("pointermove", (ev) => {
      if (!dragging) return;
      const x = Math.max(0, Math.min(window.innerWidth - 120, ev.clientX - ox));
      const y = Math.max(0, Math.min(window.innerHeight - 40, ev.clientY - oy));
      godPanel.style.left = `${x}px`;
      godPanel.style.top = `${y}px`;
    });
    const endDrag = () => { dragging = false; };
    godHeader.addEventListener("pointerup", endDrag);
    godHeader.addEventListener("pointercancel", endDrag);
  }

  // Heartbeat
  setInterval(() => {
    sendMsg({ type: "PING", ts: Date.now() });
  }, 15000);

  if (watch) {
    ["east", "north", "west"].forEach((pos, i) => {
      $(`pzone-${pos}`).addEventListener("click", (ev) => {
        if (ev.target.closest(".p-avatar-wrap")) watch.look((state.yourSeat + i + 1) % 4);
      });
    });
    watch.attach({
      window,
      lang: () => lang,
      send: sendMsg,
      show: showWatched,
      sorted: (cards) => cards,
      suit: (card) => effectiveSuit(card.alias, state.trumpSuit, state.trumpRank),
      trump: (card) => isTrumpCard(card.alias, state.trumpSuit, state.trumpRank),
    });
  }
  connectWS();
})();
