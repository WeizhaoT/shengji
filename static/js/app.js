/* DoubleHearts HTML5 Client — authoritative state sync + exact Java Swing UI layout */
(function () {
  const { TEXT, COLORS, getExposureHint, getExposureErr } = window.DH_I18N;
  const C = window.DH_CARD;
  const AUDIO = window.DH_AUDIO;

  // ==================== LANGUAGE ====================
  function detectInitialLang() {
    const params = new URLSearchParams(window.location.search);
    const q = (params.get("lang") || "").toLowerCase();
    if (q === "en") return "en";
    if (q === "zh" || q === "ch" || q === "cn") return "zh";
    return localStorage.getItem("dh_lang") || "zh";
  }

  let lang = detectInitialLang();
  function T() {
    return TEXT[lang];
  }

  // ==================== PERSISTENT PER-TAB TOKEN ====================
  const TOKEN_KEY = "dh_player_token";
  function getToken() {
    let tok = sessionStorage.getItem(TOKEN_KEY);
    if (!tok) {
      const params = new URLSearchParams(window.location.search);
      if (params.get("token")) {
        tok = params.get("token");
        sessionStorage.setItem(TOKEN_KEY, tok);
      }
    }
    return tok || "";
  }
  function setToken(tok) {
    if (tok) sessionStorage.setItem(TOKEN_KEY, tok);
  }

  // Set when this page is shown inside bot_table.html: four bots play and we only watch. That page decides
  // whose place we see the table from, and whether we see it live or an earlier trick.
  const watch = window.frameElement ? window.parent.BotTable || null : null;
  if (watch) document.documentElement.classList.add("watching");

  // ==================== CLIENT STATE ====================
  let ws = null;
  let reconnectTimer = null;
  let reconnectDelay = 500;
  let pingTimer = null;
  let actionCounter = 0;

  let myAvatar = Math.floor(Math.random() * 20);
  let myName = sessionStorage.getItem("dh_player_name") || "";
  let selectedCardIds = new Set();
  let highlightedTradeInIds = new Set();
  let historyShown = false;
  let historyTimer = null;
  let lastAutoPlayedTurnSeq = -1;
  let lastAutoSelectedKey = "";
  let autoFollowAllTimer = null;
  let autoFollowAllKey = "";
  let pendingErrHtml = "";
  let lastPlayFrameId = -1;
  let lastDealtFrameId = -1;
  let connErrTimer = null;
  let activeConnErrName = null;

  // ==================== TEST MODE (URL QUERY PARAMS) ====================
  // Enable via ?test=1 (or ?test=true), optional ?latency=<ms> (alias ?delay=<ms>),
  // optional ?seat=<0..3>, optional ?name=<str>.
  function parseTestConfig() {
    const params = new URLSearchParams(window.location.search);
    const rawTest = (params.get("test") || "").toLowerCase();
    const enabled = rawTest === "1" || rawTest === "true" || rawTest === "yes" || rawTest === "on";
    const rawLat = params.get("latency") ?? params.get("delay");
    let latencyMs = 500;
    if (rawLat !== null && rawLat !== "") {
      const parsed = Number(rawLat);
      if (Number.isFinite(parsed) && parsed >= 0) {
        latencyMs = Math.min(60000, Math.floor(parsed));
      }
    }
    const rawSeat = params.get("seat");
    let preferredSeat = null;
    if (rawSeat !== null && rawSeat !== "") {
      const ps = Number(rawSeat);
      if (Number.isInteger(ps) && ps >= 0 && ps <= 3) preferredSeat = ps;
    }
    const preferredName = (params.get("name") || "").trim();
    return { enabled, latencyMs, preferredSeat, preferredName };
  }

  const testConfig = parseTestConfig();
  const godRequested = (() => {
    const raw = (new URLSearchParams(window.location.search).get("god") || "").toLowerCase();
    return raw === "1" || raw === "true" || raw === "yes" || raw === "on";
  })();
  let godModeActive = false;
  let godPanelOpen = true;
  let testTimer = null;
  let testActionKey = "";
  let testFallbackName = "";

  function cancelTestAction(resetKey = true) {
    if (testTimer !== null) {
      clearTimeout(testTimer);
      testTimer = null;
    }
    if (resetKey) testActionKey = "";
  }

  function shuffleArray(arr) {
    const copy = [...arr];
    for (let i = copy.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [copy[i], copy[j]] = [copy[j], copy[i]];
    }
    return copy;
  }

  function pickRandom(items) {
    return items[Math.floor(Math.random() * items.length)];
  }

  function pickTestPlayCardIds() {
    const hand = state.myHand || [];
    if (hand.length === 0) return [];
    const lead = state.leadCards || [];
    const first = C.getFeasibleIds(hand, lead, [], state.firstRound);
    if (first.size === 0) return [];
    const firstId = pickRandom(Array.from(first));
    const chosen = [firstId];

    if (lead.length === 2) {
      const second = C.getFeasibleIds(hand, lead, chosen, state.firstRound);
      if (second.size > 0) {
        chosen.push(pickRandom(Array.from(second)));
      }
    } else if (lead.length === 0) {
      // When leading, occasionally play a valid pair (including double 2C on round 1)
      const second = C.getFeasibleIds(hand, lead, chosen, state.firstRound);
      if (second.size > 0 && Math.random() < 0.25) {
        chosen.push(pickRandom(Array.from(second)));
      }
    }
    return chosen;
  }

  function currentTestPrompt() {
    if (!testConfig.enabled || !ws || ws.readyState !== WebSocket.OPEN) return null;
    if (state.yourSeat === null || state.yourSeat === undefined) {
      const emptySeats = [0, 1, 2, 3].filter((i) => !state.seats[i]);
      if (emptySeats.length === 0) return null;
      return {
        kind: "SITDOWN",
        key: `SIT:${state.frameId}:${emptySeats.join(",")}`,
        emptySeats,
      };
    }
    const mode = currentButtonMode();
    if (mode === "READY") {
      return { kind: "READY", key: `READY:${state.frameId}:${state.yourSeat}` };
    }
    if (mode === "TRADE") {
      if ((state.myHand || []).length < 3) return null;
      return { kind: "TRADE", key: `TRADE:${state.frameId}:${state.yourSeat}` };
    }
    if (mode === "EXPOSE") {
      return { kind: "EXPOSE", key: `EXPOSE:${state.frameId}:${state.yourSeat}` };
    }
    if (mode === "PLAY") {
      if ((state.myHand || []).length === 0) return null;
      return { kind: "PLAY", key: `PLAY:${state.frameId}:${state.turnSeq}:${state.yourSeat}` };
    }
    return null;
  }

  function maybeScheduleTestAction() {
    if (!testConfig.enabled) return;
    const prompt = currentTestPrompt();
    if (!prompt) {
      cancelTestAction(true);
      return;
    }
    if (prompt.key === testActionKey) {
      return; // Already scheduled or executed for this exact prompt
    }
    cancelTestAction(false);
    testActionKey = prompt.key;
    const capturedKey = prompt.key;

    if (["TRADE", "EXPOSE", "PLAY"].includes(prompt.kind)) {
      // Ask at once: the server thinks while the delay runs, so the action takes max(delay, thinking time), not their sum.
      const extra = prompt.kind === "PLAY" ? { turnSeq: state.turnSeq } : {};
      sendAction("AI_SUGGEST", { mode: prompt.kind, delay: testConfig.latencyMs, ...extra });
      return;
    }

    testTimer = setTimeout(() => {
      testTimer = null;
      if (testActionKey !== capturedKey) return;
      if (!ws || ws.readyState !== WebSocket.OPEN) return;

      if (prompt.kind === "SITDOWN") {
        const emptySeats = [0, 1, 2, 3].filter((i) => !state.seats[i]);
        if (emptySeats.length === 0) return;
        const seat =
          testConfig.preferredSeat !== null && emptySeats.includes(testConfig.preferredSeat)
            ? testConfig.preferredSeat
            : pickRandom(emptySeats);
        if (!testFallbackName) {
          const used = (state.seats || []).filter(Boolean).map((s) => s.name);
          testFallbackName = typeof window.pickRandomBotName === "function"
            ? window.pickRandomBotName(lang, used)
            : (lang === "zh" ? "刘彻" : `Test-${Math.floor(100 + Math.random() * 900)}`);
        }
        const chosenName = (nameField.value || testConfig.preferredName || myName || testFallbackName).trim();
        myName = chosenName;
        nameField.value = chosenName;
        sessionStorage.setItem("dh_player_name", chosenName);
        sendAction("SITDOWN", { seat, avatar: myAvatar, name: chosenName });
        return;
      }

      if (prompt.kind === "READY") {
        if (currentButtonMode() !== "READY") return;
        sendAction("READY", {});
      }
    }, testConfig.latencyMs);
  }

  // Latest authoritative server snapshot
  let state = {
    stateSeq: -1,
    frameId: -1,
    frameNum: 0,
    turnSeq: -1,
    phase: "LOBBY",
    config: { numDecks: 2, baseScore: 10, multExp: 0.4, multGet: 0.4 },
    yourSeat: null,
    seats: [null, null, null, null],
    myHand: [],
    myTradeSubmitted: false,
    tradeGap: 1,
    cardsPerPlayer: 0,
    exposedCounts: { TC: 0, JD: 0, QS: 0, AH: 0 },
    firstRound: true,
    leader: 0,
    currentTurn: 0,
    currentTrick: [],
    currentTrickWinner: null,
    leadCards: [],
    lastTrick: {},
    lastTrickWinner: null,
    showScoreboard: false,
    lastFrameScores: [0, 0, 0, 0],
    lastDisconnectName: null,
  };

  // ==================== DOM REFS ====================
  const $ = (id) => document.getElementById(id);
  const fullWindow = $("full-window");
  const welcomePanel = $("welcome-panel");
  const gamePanel = $("game-panel");
  const welcomeTableWrap = $("welcome-table-wrap");
  const seatErrLabel = $("seat-err-label");
  const nameLabel = $("name-label");
  const nameField = $("name-field");
  const nameErrLabel = $("name-err-label");
  const avatarLabel = $("avatar-label");
  const avatarGrid = $("avatar-grid");
  const avatarIndicator = $("avatar-indicator");
  const connBanner = $("conn-banner");

  const legendPanel = $("legend-panel");
  const rulePanel = $("rule-panel");
  const speakerBtn = $("speaker-btn");
  const centerPanel = $("center-panel");
  const handPanel = $("hand-panel");
  const handButtons = $("hand-buttons");
  const cardsPanel = $("cards-panel");
  let currentHandPanelW = 720;
  const midBtn = $("mid-btn");
  const lastRoundBtn = $("last-round-btn");
  const dhAutoWrap = $("dh-auto-wrap");
  const dhAutoBtn = $("dh-auto-btn");
  const dhAutoMenu = $("dh-auto-menu");
  const dhAutoOnceBtn = $("dh-auto-once-btn");
  const dhAutoAlwaysBtn = $("dh-auto-always-btn");
  const dhTimerEls = [0, 1, 2, 3].map((i) => $(`dh-timer-${i}`));
  const helperLabel = $("helper-label");
  const bigHelperLabel = $("big-helper-label");
  const passLabel = $("pass-label");
  const scoreboard = $("scoreboard");
  const arrowsLayer = $("arrows-layer");

  const seatEls = [0, 1, 2, 3].map((i) => $(`seat-${i}`));
  const playerEls = [0, 1, 2, 3].map((i) => $(`player-${i}`));
  const assetEls = [0, 1, 2, 3].map((i) => $(`asset-${i}`));
  const secEls = [0, 1, 2, 3].map((i) => $(`sec-${i}`));

  // Build avatar grid (5x4 = 20 avatars)
  const avatarChoiceEls = [];
  for (let i = 0; i < 20; i++) {
    const div = document.createElement("div");
    div.className = "avatar-choice";
    div.dataset.idx = String(i);
    const img = document.createElement("img");
    img.src = `/static/assets/Avatars/avatar${String(i).padStart(2, "0")}.png`;
    img.alt = `avatar${i}`;
    img.draggable = false;
    const mask = document.createElement("div");
    mask.className = "avatar-mask";
    div.appendChild(img);
    div.appendChild(mask);
    div.addEventListener("click", () => {
      myAvatar = i;
      updateAvatarSelection();
    });
    avatarGrid.appendChild(div);
    avatarChoiceEls.push(div);
  }

  // Build AssetPanel internal structure (exact AssetPanel.java coordinates)
  const assetRefs = assetEls.map((el) => {
    el.innerHTML = `
      <div class="asset-score"></div>
      <div class="asset-box">
        <div class="asset-sym" style="left:5px; top:5px; color:var(--club-color);">♣</div>
        <div class="asset-lit asset-c" style="left:21px; top:5px; width:42px;"></div>
        <div class="asset-sym" style="left:5px; top:35px; color:var(--diamond-color);">♦</div>
        <div class="asset-lit asset-d" style="left:21px; top:35px; width:42px;"></div>
        <div class="asset-sym" style="left:5px; top:65px; color:var(--spade-color);">♠</div>
        <div class="asset-lit asset-s" style="left:21px; top:65px; width:42px;"></div>
        <div class="asset-sym" style="left:71px; top:5px; color:var(--heart-color);">♥</div>
        <div class="asset-lit asset-h" style="left:87px; top:5px; width:108px; height:116px;"></div>
        <div class="asset-vdivider"></div>
        <div class="asset-hdivider"></div>
        <div class="asset-exp-sym">☀</div>
        <div class="asset-exp-lit"></div>
      </div>
    `;
    return {
      score: el.querySelector(".asset-score"),
      c: el.querySelector(".asset-c"),
      d: el.querySelector(".asset-d"),
      s: el.querySelector(".asset-s"),
      h: el.querySelector(".asset-h"),
      exp: el.querySelector(".asset-exp-lit"),
    };
  });

  // Build TableSectionPanel text positions (exact TableSectionPanel.java)
  secEls.forEach((el, rel) => {
    const txt = el.querySelector(".sec-text");
    if (rel === 0) {
      // BOTTOM
      Object.assign(txt.style, { left: "200px", top: "138px", textAlign: "center" });
    } else if (rel === 1) {
      // RIGHT
      Object.assign(txt.style, { left: "398px", top: "70px", textAlign: "right" });
    } else if (rel === 2) {
      // TOP
      Object.assign(txt.style, { left: "200px", top: "2px", textAlign: "center" });
    } else {
      // LEFT
      Object.assign(txt.style, { left: "2px", top: "70px", textAlign: "left" });
    }
  });

  // Build Arrows (gap 1..3 x relSeat 0..3)
  const arrowImgs = { 1: [], 2: [], 3: [] };
  for (let gap = 1; gap <= 3; gap++) {
    for (let r = 0; r < 4; r++) {
      const img = document.createElement("img");
      img.className = "trade-arrow hidden";
      img.src = `/static/assets/Arrows/${gap}${r}a.png`;
      img.draggable = false;
      arrowsLayer.appendChild(img);
      arrowImgs[gap][r] = img;
    }
  }

  // Build 4 Scoreboard rows
  const sbRowEls = [];
  const sbRows = $("sb-rows");
  for (let i = 0; i < 4; i++) {
    const row = document.createElement("div");
    row.className = "sb-row";
    row.style.top = `${50 + i * 50}px`;
    row.innerHTML = `<div class="sb-name"></div><div class="sb-total"></div><div class="sb-frame"></div>`;
    sbRows.appendChild(row);
    sbRowEls.push({
      name: row.querySelector(".sb-name"),
      total: row.querySelector(".sb-total"),
      frame: row.querySelector(".sb-frame"),
    });
  }

  // ==================== EXACT JAVA LAYOUT MATH ====================
  function proj(lo, val, hi) {
    return Math.max(lo, Math.min(val, hi));
  }

  function layoutWelcome() {
    const w = fullWindow.clientWidth - 40;
    const h = fullWindow.clientHeight - 40;
    if (w <= 0 || h <= 0) return;

    const minTab = 140;
    const maxTab = 400;
    const minAvt = 100;
    const maxAvt = 150;
    const availW = w - 40 - 320;
    const maxTabByH = h - 360;
    const maxAvtByH = Math.max(minAvt, Math.floor((h - 360) / 4) - 10);

    let tabScale, avtScale;
    if (maxTabByH <= minTab) {
      tabScale = minTab;
      avtScale = proj(minAvt, Math.floor((availW - tabScale) / 5) - 10, maxAvtByH);
    } else if (maxAvtByH <= minAvt) {
      avtScale = minAvt;
      tabScale = proj(minTab, availW - 5 * (avtScale + 10), maxTabByH);
    } else if (availW >= maxTabByH + 5 * (maxAvtByH + 10)) {
      tabScale = proj(minTab, maxTabByH, maxTab);
      avtScale = proj(minAvt, maxAvtByH, maxAvt);
    } else if (availW <= minTab + 5 * (minAvt + 10)) {
      tabScale = minTab;
      avtScale = minAvt;
    } else {
      const loT = Math.max(availW - 5 * (maxAvtByH + 10), minTab);
      const hiT = Math.min(availW - 5 * (minAvt + 10), maxTabByH);
      const loA = Math.max(Math.floor((availW - maxTabByH) / 5) - 10, minAvt);
      const hiA = Math.min(Math.floor((availW - minTab) / 5) - 10, maxAvtByH);
      tabScale = Math.min(maxTab, Math.max(minTab, Math.floor(loT + ((hiT - loT) * 4) / 5)));
      avtScale = Math.min(maxAvt, Math.max(minAvt, Math.floor(loA + (hiA - loA) / 5)));
    }
    // Guarantee 5x4 avatar grid never overflows horizontally or vertically.
    const maxAvtFitW = Math.floor((w - (minTab + 320) + 10) / 5) - 10;
    const maxAvtFitH = Math.floor((h - 320 + 10) / 4) - 10;
    avtScale = Math.max(64, Math.min(avtScale, maxAvtFitW, maxAvtFitH));
    const maxTabFitH = Math.max(minTab, h - 300);
    const maxTabFitW = Math.max(minTab, w - (5 * (avtScale + 10) - 10) - 340);
    tabScale = Math.max(minTab, Math.min(tabScale, maxTabFitW, maxTabFitH));

    let leftW = tabScale + 320;
    let rightW = 5 * (avtScale + 10) - 10;
    const extraW = w - leftW - rightW;
    if (extraW >= 0) {
      leftW += Math.floor((extraW * 4) / 5);
      rightW = w - leftW;
    } else {
      leftW = Math.max(tabScale + 280, w - rightW);
      rightW = w - leftW;
    }

    const headerH = 320;
    const avtGridH = 4 * (avtScale + 10) - 10;
    const txtGap = Math.max(0, Math.min(60, h - headerH - avtGridH));
    const rightX0 = leftW;
    const gridW = 5 * (avtScale + 10) - 10;
    const gridX = leftW + Math.max(0, Math.floor((rightW - gridW) / 2));
    const nameY = Math.max(0, Math.floor((h - headerH - txtGap - avtGridH) / 2));
    const gridY = nameY + headerH + txtGap;

    const tabX = Math.floor((leftW - tabScale) / 2);
    const tabX2 = Math.floor((leftW + tabScale) / 2);
    const tabY = Math.floor((h - tabScale) / 2);
    const tabY2 = Math.floor((h + tabScale) / 2);

    const txtW = Math.min(rightW, 700);
    const txtX = rightX0 + Math.floor((rightW - txtW) / 2);
    const fieldW = Math.min(txtW, 360);
    const leftTxtW = Math.min(leftW, 700);

    Object.assign(welcomeTableWrap.style, {
      left: `${tabX}px`,
      top: `${tabY}px`,
      width: `${tabScale}px`,
      height: `${tabScale}px`,
    });

    // Seats: 0=South, 1=East, 2=North, 3=West
    Object.assign(seatEls[0].style, {
      left: `${tabX + Math.floor((tabScale - 140) / 2)}px`,
      top: `${tabY2 + 20}px`,
    });
    Object.assign(seatEls[1].style, {
      left: `${tabX2 + 20}px`,
      top: `${tabY + Math.floor((tabScale - 130) / 2)}px`,
    });
    Object.assign(seatEls[2].style, {
      left: `${tabX + Math.floor((tabScale - 140) / 2)}px`,
      top: `${tabY - 130 - 20}px`,
    });
    Object.assign(seatEls[3].style, {
      left: `${tabX - 140 - 20}px`,
      top: `${tabY + Math.floor((tabScale - 130) / 2)}px`,
    });

    Object.assign(seatErrLabel.style, {
      left: `${Math.floor((leftW - leftTxtW) / 2)}px`,
      top: `${Math.max(0, Math.floor((tabY - 150 - 80) / 2))}px`,
      width: `${leftTxtW}px`,
      height: "80px",
    });

    Object.assign(nameLabel.style, {
      left: `${txtX}px`,
      top: `${nameY}px`,
      width: `${txtW}px`,
      height: "80px",
    });
    Object.assign(nameField.style, {
      left: `${txtX + Math.floor((txtW - fieldW) / 2)}px`,
      top: `${nameY + 95}px`,
      width: `${fieldW}px`,
    });
    Object.assign(nameErrLabel.style, {
      left: `${txtX}px`,
      top: `${nameY + 160}px`,
      width: `${txtW}px`,
      height: "80px",
    });
    Object.assign(avatarLabel.style, {
      left: `${txtX}px`,
      top: `${gridY - 80}px`,
      width: `${txtW}px`,
      height: "80px",
    });

    Object.assign(avatarGrid.style, {
      left: `${gridX}px`,
      top: `${gridY}px`,
      width: `${gridW}px`,
      height: `${avtGridH}px`,
    });

    for (let i = 0; i < 20; i++) {
      const col = i % 5;
      const row = Math.floor(i / 5);
      Object.assign(avatarChoiceEls[i].style, {
        left: `${col * (avtScale + 10)}px`,
        top: `${row * (avtScale + 10)}px`,
        width: `${avtScale}px`,
        height: `${avtScale}px`,
      });
    }

    const selCol = myAvatar % 5;
    const selRow = Math.floor(myAvatar / 5);
    Object.assign(avatarIndicator.style, {
      left: `${gridX + selCol * (avtScale + 10)}px`,
      top: `${gridY + selRow * (avtScale + 10)}px`,
      width: `${avtScale}px`,
      height: `${avtScale}px`,
    });
  }

  function computeHandLayout(n) {
    const cardW = 114;
    const minStep = 24;
    const maxStep = 32; // compact upper bound (~28% of 114px)
    const maxCards = state && state.config && state.config.numDecks === 1 ? 13 : 26;
    const fullHandStep = minStep + Math.min(4, Math.max(0, Math.floor((currentHandPanelW - 720) / 110)));
    const progress = maxCards > 2 ? Math.max(0, Math.min(1, (maxCards - n) / (maxCards - 2))) : 1;
    const byCount = fullHandStep + (maxStep - fullHandStep) * progress;
    const byScreen = n > 1 ? (currentHandPanelW - 8 - cardW) / (n - 1) : maxStep;
    const step = n > 1
      ? Math.max(minStep, Math.min(maxStep, Math.round(Math.min(byCount, byScreen))))
      : 0;
    const x0 = Math.floor((currentHandPanelW - Math.max(0, n - 1) * step - cardW) / 2);
    return { step, x0 };
  }

  let box = 1; // size of the boxes beside the table, as a share of 200 x 160

  function layoutGame() {
    const w = fullWindow.clientWidth - 40;
    const h = fullWindow.clientHeight - 40;
    if (w <= 0 || h <= 0) return;

    // The boxes are drawn 200 wide and shown at `box` times that size, smaller on small screens (see applyLayout).
    const colW = Math.ceil(200 * box);
    const infoH = Math.ceil(160 * box);
    const assetH = Math.ceil(200 * box);
    const gap = Math.ceil(10 * box);

    const topH = assetH;
    const botH = 200;
    const cy0 = topH;
    const cy1 = h - botH;
    // A player's field is as wide as its name and score need, so the table begins beside the widest of them.
    const sideW = Math.max(colW, ...[0, 1, 3].map((r) => playerEls[r].offsetWidth));
    currentHandPanelW = Math.max(720, Math.min(1160, w - 2 * sideW - 20));
    const cx0 = sideW + gap;
    const cx1 = w - sideW - gap;
    const cw = cx1 - cx0;
    const ch = cy1 - cy0;
    const midY = Math.floor((cy0 + cy1) / 2);
    const northX = Math.floor(w / 2);

    // Side columns: the cards a player has won, with the player below them.
    const sideH = playerEls[3].offsetHeight;
    const selfH = playerEls[0].offsetHeight;
    const besideHand = playerEls[0].offsetWidth <= (w - currentHandPanelW) / 2;
    const selfTop = besideHand ? h - selfH : h - 215 - selfH; // on a narrow page above the hand
    const sideTop = Math.max(
      infoH + 2 * gap,
      Math.min(midY - Math.floor((assetH + gap + sideH) / 2), selfTop - 2 * gap - assetH - gap - sideH)
    );
    const at = (el, left, top) => Object.assign(el.style, { left: `${Math.round(left)}px`, top: `${Math.round(top)}px` });
    at(assetEls[3], 0, sideTop); // West (rel 3)
    at(playerEls[3], 0, sideTop + assetH + gap);
    at(assetEls[1], w - colW, sideTop); // East (rel 1)
    at(playerEls[1], w - playerEls[1].offsetWidth, sideTop + assetH + gap);
    at(playerEls[0], 0, selfTop); // South (rel 0)
    at(assetEls[0], w - colW, h - assetH);
    at(playerEls[2], northX - Math.floor(playerEls[2].offsetWidth / 2), Math.floor((topH - playerEls[2].offsetHeight) / 2)); // North (rel 2)
    at(assetEls[2], northX + Math.floor(playerEls[2].offsetWidth / 2) + gap, 0);

    at(legendPanel, 0, 0); // top left, with the scoring rules beside it
    at(rulePanel, colW + gap, 0);
    speakerBtn.style.left = `${w - Math.ceil(60 * box)}px`;

    // HandPanel (dynamic width based on available space between side columns; 114x156 hand cards)
    Object.assign(handPanel.style, {
      left: `${Math.floor((w - currentHandPanelW) / 2)}px`,
      top: `${h - 210}px`,
      width: `${currentHandPanelW}px`,
    });
    if (handButtons) Object.assign(handButtons.style, { width: `${currentHandPanelW}px` });
    Object.assign(cardsPanel.style, { width: `${currentHandPanelW}px` });
    Object.assign(midBtn.style, { left: `${Math.floor((currentHandPanelW - 140) / 2)}px` });
    Object.assign(lastRoundBtn.style, { left: `${currentHandPanelW - 150}px` });
    const handNodes = cardsPanel.querySelectorAll(".card-hand");
    if (handNodes.length > 0) {
      const { step, x0 } = computeHandLayout(handNodes.length);
      handNodes.forEach((node, i) => {
        node.style.left = `${x0 + i * step}px`;
      });
    }
    if (state && (state.phase === "PLAYING" || state.phase === "ROUND_END" || state.phase === "FRAME_END" || state.phase === "EXHIBITING")) {
      renderCenterPanel();
    }

    // CenterPanel (PokerTableLayout)
    Object.assign(centerPanel.style, {
      left: `${cx0}px`,
      top: `${cy0}px`,
      width: `${cw}px`,
      height: `${ch}px`,
    });

    // Table sections (700x180; cards unified at 114x156)
    Object.assign(secEls[0].style, { left: `${Math.floor((cw - 700) / 2)}px`, top: `${ch - 190}px` });
    Object.assign(secEls[1].style, { left: `${cw - 700}px`, top: `${Math.floor((ch - 180) / 2)}px` });
    Object.assign(secEls[2].style, { left: `${Math.floor((cw - 700) / 2)}px`, top: "0px" });
    Object.assign(secEls[3].style, { left: "0px", top: `${Math.floor((ch - 180) / 2)}px` });

    // Table turn timers near each seat's play spot
    if (dhTimerEls[0]) Object.assign(dhTimerEls[0].style, { left: `${Math.floor(cw / 2)}px`, top: `${ch - 105}px` });
    if (dhTimerEls[1]) Object.assign(dhTimerEls[1].style, { left: `${cw - 88}px`, top: `${Math.floor(ch / 2)}px` });
    if (dhTimerEls[2]) Object.assign(dhTimerEls[2].style, { left: `${Math.floor(cw / 2)}px`, top: "90px" });
    if (dhTimerEls[3]) Object.assign(dhTimerEls[3].style, { left: "88px", top: `${Math.floor(ch / 2)}px` });

    // Helper labels & Scoreboard
    Object.assign(helperLabel.style, { left: `${Math.floor((cw - 360) / 2)}px`, top: `${Math.floor((ch - 120) / 2)}px` });
    Object.assign(bigHelperLabel.style, { left: `${Math.floor((cw - 440) / 2)}px`, top: `${Math.floor((ch - 150) / 2)}px` });
    Object.assign(passLabel.style, { left: `${Math.floor((cw - 146) / 2)}px`, top: `${Math.floor((ch - 66) / 2)}px` });
    Object.assign(scoreboard.style, { left: `${Math.floor((cw - 500) / 2)}px`, top: `${Math.floor((ch - 250) / 2)}px` });

    // Arrows (exact PokerTableLayout arrays)
    const lx = Math.floor(cw / 2) - 180;
    const rx = Math.floor(cw / 2);
    const uy = Math.floor(ch / 2) - 180;
    const dy = Math.floor(ch / 2);
    const ax = {
      1: [rx, rx, lx, lx],
      2: [rx + 100 - 23, rx - 300, rx - 100 - 23, rx - 300],
      3: [lx, rx, rx, lx],
    };
    const ay = {
      1: [dy, uy, uy, dy],
      2: [dy - 180, dy - 60 - 23, dy - 180, dy + 60 - 23],
      3: [dy, dy, uy, uy],
    };
    const aw = { 1: [180, 180, 180, 180], 2: [47, 600, 47, 600], 3: [180, 180, 180, 180] };
    const ah = { 1: [180, 180, 180, 180], 2: [360, 47, 360, 47], 3: [180, 180, 180, 180] };
    for (let gap = 1; gap <= 3; gap++) {
      for (let r = 0; r < 4; r++) {
        Object.assign(arrowImgs[gap][r].style, {
          left: `${ax[gap][r]}px`,
          top: `${ay[gap][r]}px`,
          width: `${aw[gap][r]}px`,
          height: `${ah[gap][r]}px`,
        });
      }
    }
  }

  /** Fits the page to the window: below the smallest size it was drawn for, everything is scaled down. */
  function applyLayout() {
    const seated = state.yourSeat !== null && state.yourSeat !== undefined;
    const DESIGN_W = seated ? 1120 : 1180;
    const DESIGN_H = seated ? 800 : 860;
    const vw = window.innerWidth || document.documentElement.clientWidth || DESIGN_W;
    const vh = window.innerHeight || document.documentElement.clientHeight || DESIGN_H;
    const scale = Math.min(1, vw / DESIGN_W, vh / DESIGN_H);
    if (scale < 0.999) {
      fullWindow.style.width = `${Math.ceil(vw / scale)}px`;
      fullWindow.style.height = `${Math.ceil(vh / scale)}px`;
      fullWindow.style.transform = `scale(${scale})`;
    } else {
      fullWindow.style.width = "100%";
      fullWindow.style.height = "100%";
      fullWindow.style.transform = "none";
    }
    if (!seated) {
      layoutWelcome();
      return;
    }
    // The players are as large as in Shengji, in real pixels; the boxes shrink with the screen, down to 62 %.
    // On a low page they must also leave room for each other and for the cards on the table.
    const avatar = Math.max(30, Math.min(0.044 * vh, 42));
    const share = Math.max(0.62, Math.min(1, vw / 1750, vh / 1100));
    box = Math.min(share, 1.04 * scale, (vh - 40 * scale - 1.6 * avatar) / 600) / scale;
    gamePanel.style.setProperty("--u", String(1 / scale));
    gamePanel.style.setProperty("--box", String(box));
    gamePanel.style.setProperty("--top", `${30 / scale - 20}px`); // just below the language switch, which is not scaled
    gamePanel.style.setProperty("--avatar", `${avatar / scale}px`);
    layoutGame();
  }
  window.addEventListener("resize", applyLayout);

  // ==================== HELPERS ====================
  function relLoc(absSeat) {
    if (state.yourSeat === null || state.yourSeat === undefined) return absSeat;
    return (absSeat - state.yourSeat + 4) % 4;
  }

  function updateAvatarSelection() {
    avatarChoiceEls.forEach((el, i) => {
      el.classList.toggle("selected", i === myAvatar);
    });
    if (state.yourSeat === null) layoutWelcome();
  }

  function applyStaticI18n() {
    const t = T();
    document.body.classList.toggle("lang-en", lang === "en");
    document.body.classList.toggle("lang-zh", lang === "zh");
    document.querySelectorAll(".lang-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.lang === lang);
    });
    nameLabel.textContent = t.nameHint;
    avatarLabel.textContent = t.avatarHint;
    $("legend-title").textContent = t.legendTitle;
    $("legend-base").textContent = t.legendBase;
    $("legend-2x").textContent = t.legend2x;
    $("legend-4x").textContent = t.legend4x;
    $("rule-title").textContent = t.ruleTitle;
    $("sb-title").textContent = t.scoreboardTitle;
    lastRoundBtn.textContent = t.btnLastRound;
    seatEls.forEach((el) => {
      el.querySelector(".sit-btn").textContent = t.sitButton;
    });
    connBanner.textContent = t.reconnecting;
    updatePageTitle();
  }

  function updatePageTitle() {
    const t = T();
    if (state.yourSeat !== null && state.seats[state.yourSeat]) {
      document.title = `${t.title} - ${state.seats[state.yourSeat].name}`;
    } else {
      document.title = t.title;
    }
  }

  // ==================== CARD ELEMENT FACTORY ====================
  // All card pictures are loaded at the start, so that none appears late in the middle of a game.
  window.DH_CARD_PICTURES = [..."CDSH"].flatMap((suit) => [..."23456789TJQKA"].map((rank) => {
    const img = new Image();
    img.src = `/static/assets/CardImages/${rank}${suit}.png`;
    return img;
  }));

  function createCardElement(card, opts = {}) {
    const div = document.createElement("div");
    div.className = "card" + (opts.hand ? " card-hand" : "");
    div.dataset.id = String(card.id);
    div.dataset.alias = card.alias;

    const img = document.createElement("img");
    img.className = "card-img";
    img.src = `/static/assets/CardImages/${card.alias}.png`;
    img.alt = card.alias;
    img.draggable = false;
    div.appendChild(img);

    const badge = C.levelBadgeSrc(card);
    if (badge) {
      const eff = document.createElement("img");
      eff.className = "card-effect";
      eff.src = badge;
      eff.alt = "";
      eff.draggable = false;
      div.appendChild(eff);
    }

    return div;
  }

  // ==================== RULE PANEL RENDERING ====================
  function renderRulePanel() {
    const cfg = state.config || { baseScore: 10, multExp: 0.4, multGet: 0.4 };
    const ec = state.exposedCounts || { TC: 0, JD: 0, QS: 0, AH: 0 };
    const tExp = Math.min(2, ec.TC || 0);
    const sExp = Math.min(2, ec.JD || 0);
    const pExp = Math.min(2, ec.QS || 0);
    const hExp = Math.min(2, ec.AH || 0);

    const m2 = C.transformerMult(tExp, 2, cfg.multExp, cfg.multGet);
    const m1 = C.transformerMult(tExp, 1, cfg.multExp, cfg.multGet);
    $("rule-dtrans").textContent = `♣TT${C.fmtNum(m2, 4)}×`;
    $("rule-trans").textContent = `♣T${C.fmtNum(m1, 4)}×`;
    $("rule-sheep").textContent = `♦J${String(C.cardValue("JD", sExp, cfg.baseScore)).padStart(6, " ")}`;
    $("rule-pig").textContent = `♠Q${String(C.cardValue("QS", pExp, cfg.baseScore)).padStart(6, " ")}`;
    $("rule-h24").textContent = `♥2~4${String(0).padStart(4, " ")}`;
    $("rule-h5t").textContent = `♥5~T${String(C.cardValue("5H", hExp, cfg.baseScore)).padStart(4, " ")}`;
    $("rule-jh").textContent = `♥J${String(C.cardValue("JH", hExp, cfg.baseScore)).padStart(5, " ")}`;
    $("rule-qh").textContent = `♥Q${String(C.cardValue("QH", hExp, cfg.baseScore)).padStart(5, " ")}`;
    $("rule-kh").textContent = `♥K${String(C.cardValue("KH", hExp, cfg.baseScore)).padStart(5, " ")}`;
    $("rule-ah").textContent = `♥A${String(C.cardValue("AH", hExp, cfg.baseScore)).padStart(5, " ")}`;
  }

  // ==================== ASSET PANEL RENDERING ====================
  function colorForLevel(lvl, baseColor) {
    if (lvl >= 2) return "var(--quadrupled-color)";
    if (lvl === 1) return "var(--doubled-color)";
    return baseColor;
  }

  function renderSpecialLiteral(rankChar, cards, baseColor) {
    const counts = [0, 0, 0];
    for (const c of cards) counts[Math.min(2, c.exposed || 0)]++;
    let html = "";
    if (counts[0]) html += `<span style="color:${baseColor}">${rankChar.repeat(counts[0])}</span>`;
    if (counts[1]) html += `<span style="color:var(--doubled-color)">${rankChar.repeat(counts[1])}</span>`;
    if (counts[2]) html += `<span style="color:var(--quadrupled-color)">${rankChar.repeat(counts[2])}</span>`;
    return html;
  }

  function renderHeartLiteral(cards) {
    const order = ["2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"];
    const byRank = {};
    for (const c of cards) {
      const r = c.alias[0];
      const lvl = Math.min(2, c.exposed || 0);
      if (!byRank[r]) byRank[r] = [0, 0, 0];
      byRank[r][lvl]++;
    }
    const parts = [];
    for (const r of order) {
      const cnt = byRank[r];
      if (!cnt) continue;
      let seg = "";
      if (cnt[0]) seg += `<span style="color:var(--heart-color)">${r.repeat(cnt[0])}</span>`;
      if (cnt[1]) seg += `<span style="color:var(--doubled-color)">${r.repeat(cnt[1])}</span>`;
      if (cnt[2]) seg += `<span style="color:var(--quadrupled-color)">${r.repeat(cnt[2])}</span>`;
      parts.push(seg);
    }
    return parts.join(" ");
  }

  function renderExposedSummary(aliases) {
    if (!aliases || aliases.length === 0) return "";
    let tc = 0, jd = 0, qs = 0, ah = 0;
    for (const a of aliases) {
      if (a.startsWith("TC")) tc++;
      else if (a.startsWith("JD")) jd++;
      else if (a.startsWith("QS")) qs++;
      else if (a.startsWith("AH")) ah++;
    }
    const parts = [];
    if (tc) parts.push(`<span style="color:var(--club-color)">♣${"T".repeat(tc)}</span>`);
    if (jd) parts.push(`<span style="color:var(--diamond-color)">♦${"J".repeat(jd)}</span>`);
    if (qs) parts.push(`<span style="color:var(--spade-color)">♠${"Q".repeat(qs)}</span>`);
    if (ah) parts.push(`<span style="color:var(--heart-color)">♥${"A".repeat(ah)}</span>`);
    return parts.join('<span style="display:inline-block;width:5px"></span>');
  }

  function renderAssetPanel(rel, seatInfo) {
    const r = assetRefs[rel];
    const t = T();
    if (!seatInfo) {
      r.score.innerHTML = `${t.score}<span class="num">0</span>`;
      r.c.innerHTML = "";
      r.d.innerHTML = "";
      r.s.innerHTML = "";
      r.h.innerHTML = "";
      r.exp.innerHTML = "";
      return;
    }
    r.score.innerHTML = `${t.score}<span class="num">${seatInfo.score}</span>`;
    const assets = seatInfo.assets || [];
    r.c.innerHTML = renderSpecialLiteral("T", assets.filter((c) => c.alias === "TC"), "var(--club-color)");
    r.d.innerHTML = renderSpecialLiteral("J", assets.filter((c) => c.alias === "JD"), "var(--diamond-color)");
    r.s.innerHTML = renderSpecialLiteral("Q", assets.filter((c) => c.alias === "QS"), "var(--spade-color)");
    r.h.innerHTML = renderHeartLiteral(assets.filter((c) => c.alias[1] === "H"));
    r.exp.innerHTML = renderExposedSummary(seatInfo.exposedCards || []);
  }

  // ==================== SCOREBOARD ====================
  function renderScoreboard() {
    if (!state.showScoreboard) {
      scoreboard.classList.add("hidden");
      const ov = $("dh-end-hands");
      if (ov) ov.classList.add("hidden");
      return;
    }
    scoreboard.classList.remove("hidden");
    const frameScores = state.lastFrameScores || [0, 0, 0, 0];
    const totalScores = state.seats.map((s) => (s ? s.totalScore : 0));
    const names = state.seats.map((s) => (s ? s.name : ""));

    const order = [0, 1, 2, 3].sort((a, b) => frameScores[b] - frameScores[a]);
    const bestFrame = Math.max(...frameScores);
    const bestTotal = Math.max(...totalScores);

    for (let i = 0; i < 4; i++) {
      const idx = order[i];
      const f = frameScores[idx];
      const fStr = f >= 0 ? `(+${f})` : `(${f})`;
      const row = sbRowEls[i];
      row.name.textContent = names[idx];
      row.total.textContent = String(totalScores[idx]);
      row.total.classList.toggle("sb-winner", totalScores[idx] === bestTotal);
      row.frame.textContent = fStr;
      row.frame.classList.toggle("sb-winner", f === bestFrame);
    }
    renderDhEndHands(order, frameScores, totalScores, bestFrame, bestTotal);
  }

  function renderDhEndHands(order, frameScores, totalScores, bestFrame, bestTotal) {
    const overlay = $("dh-end-hands");
    if (!overlay) return;
    const hands = state.lastInitialHands;
    if (!state.showScoreboard || !Array.isArray(hands) || hands.length !== 4 || hands.every((h) => !h || h.length === 0)) {
      overlay.classList.add("hidden");
      return;
    }
    overlay.classList.remove("hidden");

    const t = T();
    const me = state.yourSeat !== null && state.yourSeat !== undefined ? state.yourSeat : 0;
    const suitOrder = ["S", "H", "C", "D"];
    const suitMeta = {
      S: { sym: "♠", cls: "black" },
      H: { sym: "♥", cls: "red" },
      C: { sym: "♣", cls: "black" },
      D: { sym: "♦", cls: "red" },
    };
    const cardHtml = (c, idx, extraCls = "") =>
      `<span class="dh-end-card${c.exposed > 0 ? " exposed" : ""}${extraCls}" style="z-index:${idx + 1}" title="${c.alias}"><img src="/static/assets/CardImages/${c.alias}.png" alt="${c.alias}" /></span>`;
    const headHtml = (absSeat, dirLbl) => {
      const s = state.seats[absSeat];
      const cards = hands[absSeat] || [];
      return `<div class="dh-end-head"><span class="dh-end-dir">${dirLbl}</span><span>${s ? escapeHtml(s.name) : absSeat}</span><span class="dh-end-cnt">${cards.length} ${lang === "zh" ? "张" : "cards"}</span></div>`;
    };
    const fitOverlap = (rowEl, availW) => {
      const cards = rowEl.querySelectorAll(".dh-end-card");
      const n = cards.length;
      if (n <= 1) return;
      const cw = cards[0].getBoundingClientRect().width || 40;
      let gaps = 0;
      for (let i = 1; i < n; i++) if (cards[i].classList.contains("suit-gap")) gaps++;
      let step = cw * 0.48;
      let ge = cw * 0.30;
      if (cw + (n - 1) * step + gaps * ge > availW) {
        ge = Math.min(ge, cw * 0.14);
        step = Math.max(12, Math.min(cw * 0.48, (availW - cw - gaps * ge) / (n - 1)));
      }
      for (let i = 0; i < n; i++) {
        cards[i].style.marginLeft = i === 0 ? "0px" : `${(-(cw - step - (cards[i].classList.contains("suit-gap") ? ge : 0))).toFixed(1)}px`;
      }
    };
    const sortBySuit = (cards) => cards.slice().sort((a, b) => {
      const sa = suitOrder.indexOf(C.suitOf(a));
      const sb = suitOrder.indexOf(C.suitOf(b));
      if (sa !== sb) return sa - sb;
      return C.rankVal(b) - C.rankVal(a);
    });
    const availW = overlay.clientWidth || fullWindow.clientWidth || window.innerWidth;
    const renderFlat = (el, absSeat, dirLbl) => {
      const sorted = sortBySuit(hands[absSeat] || []);
      let prev = null;
      const inner = sorted.map((c, idx) => {
        const s = C.suitOf(c);
        const gapCls = prev !== null && s !== prev ? " suit-gap" : "";
        prev = s;
        return cardHtml(c, idx, gapCls);
      }).join("");
      el.innerHTML = `${headHtml(absSeat, dirLbl)}<div class="dh-end-row">${inner}</div>`;
      const row = el.querySelector(".dh-end-row");
      if (row) fitOverlap(row, Math.max(300, availW - 64));
    };
    const renderSuitRows = (el, absSeat, dirLbl) => {
      const sorted = sortBySuit(hands[absSeat] || []);
      const grouped = new Map(suitOrder.map((s) => [s, []]));
      for (const c of sorted) {
        const s = C.suitOf(c);
        if (!grouped.has(s)) grouped.set(s, []);
        grouped.get(s).push(c);
      }
      const rows = [];
      for (const s of suitOrder) {
        const list = grouped.get(s) || [];
        if (!list.length) continue;
        rows.push(`<div class="dh-suit-row"><span class="dh-suit-tag ${suitMeta[s].cls}">${suitMeta[s].sym}</span><div class="dh-suit-cards">${list.map((c, idx) => cardHtml(c, idx)).join("")}</div></div>`);
      }
      el.innerHTML = `${headHtml(absSeat, dirLbl)}${rows.join("")}`;
      const centerW = Math.max(340, Math.min(480, availW * 0.40));
      const sideAvail = Math.max(120, Math.min(255, (availW - centerW) / 2 - 58));
      el.querySelectorAll(".dh-suit-cards").forEach((row) => fitOverlap(row, sideAvail));
    };

    const dirs = lang === "zh" ? ["南", "东", "北", "西"] : ["S", "E", "N", "W"];
    renderFlat($("dh-end-south"), me, dirs[0]);
    renderSuitRows($("dh-end-east"), (me + 1) % 4, dirs[1]);
    renderFlat($("dh-end-north"), (me + 2) % 4, dirs[2]);
    renderSuitRows($("dh-end-west"), (me + 3) % 4, dirs[3]);

    const centerBox = overlay.querySelector(".dh-end-center-spacer");
    if (centerBox) {
      const hdrHtml = `<div class="dh-end-sb-row dh-end-sb-head"><span class="dh-end-sb-name">${lang === "zh" ? "玩家" : "Player"}</span><span class="dh-end-sb-num">${lang === "zh" ? "总分" : "Total"}</span><span class="dh-end-sb-num">${lang === "zh" ? "本局" : "Frame"}</span></div>`;
      const rowsHtml = order.map((idx) => {
        const s = state.seats[idx];
        const f = frameScores[idx];
        const fStr = f >= 0 ? `(+${f})` : `(${f})`;
        return `<div class="dh-end-sb-row"><span class="dh-end-sb-name">${s ? escapeHtml(s.name) : idx}</span><span class="dh-end-sb-num${totalScores[idx] === bestTotal ? " win" : ""}">${totalScores[idx]}</span><span class="dh-end-sb-num${f === bestFrame ? " win" : ""}">${fStr}</span></div>`;
      }).join("");
      const meReady = state.yourSeat !== null && state.seats[state.yourSeat] && state.seats[state.yourSeat].ready;
      const readyLabel = watch ? (lang === "zh" ? "下一局" : "Next frame") : meReady ? (lang === "zh" ? "已准备" : "Ready!") : (lang === "zh" ? "准备下一局" : "Ready");
      centerBox.innerHTML = `<div class="dh-end-sb-title">${escapeHtml(t.scoreboardTitle)}</div><div class="dh-end-sb-table">${hdrHtml}${rowsHtml}</div><button type="button" id="dh-end-sb-ready-btn" class="dh-end-sb-ready" ${meReady ? "disabled" : ""}>${readyLabel}</button>`;
      const rb = $("dh-end-sb-ready-btn");
      if (rb) rb.onclick = () => (watch ? watch.next() : sendAction("READY", {}));
    }
  }

  // ==================== TABLE SECTIONS ====================
  function renderSectionCards(el, rel, cards, isWinner = false) {
    // Remove old cards and winner badge only
    el.querySelectorAll(".card, .trick-win-badge").forEach((n) => n.remove());
    if (!cards || cards.length === 0) return;
    const sorted = C.sortCards(cards);
    const n = sorted.length;
    const cardW = 114;
    const handCount = (state.myHand || []).length;
    const handStep = handCount > 1 ? computeHandLayout(handCount).step : computeHandLayout(2).step;
    const step = n > 1 ? Math.min(handStep, Math.floor((696 - cardW) / (n - 1))) : 0;
    let x0;
    if (rel === 3) x0 = 2; // LEFT
    else if (rel === 1) x0 = 700 - 2 - cardW - step * (n - 1); // RIGHT
    else x0 = Math.floor((700 - cardW - step * (n - 1)) / 2); // TOP/BOTTOM
    sorted.forEach((card, i) => {
      const node = createCardElement(card, {});
      if (isWinner) node.classList.add("trick-winner");
      node.style.left = `${x0 + i * step}px`;
      node.style.top = "20px";
      node.style.zIndex = String(i + 1);
      el.appendChild(node);
    });
    if (isWinner) {
      const badge = document.createElement("span");
      badge.className = "trick-win-badge";
      badge.textContent = lang === "zh" ? "👑 最大" : "👑 Best";
      const centerX = x0 + Math.floor((step * (n - 1) + cardW) / 2);
      badge.style.left = `${centerX}px`;
      badge.style.top = "0px";
      badge.style.zIndex = String(n + 5);
      el.appendChild(badge);
    }
  }

  function renderSectionText(el, text) {
    const txt = el.querySelector(".sec-text");
    if (text) {
      txt.textContent = text;
      txt.classList.remove("hidden");
    } else {
      txt.textContent = "";
      txt.classList.add("hidden");
    }
  }

  function renderCenterPanel() {
    const t = T();
    const phase = state.phase;

    // Clear all arrows first
    for (let g = 1; g <= 3; g++) {
      for (let r = 0; r < 4; r++) {
        arrowImgs[g][r].classList.add("hidden");
      }
    }

    // Helper labels default hidden
    helperLabel.classList.add("hidden");
    bigHelperLabel.classList.add("hidden");
    passLabel.classList.add("hidden");

    // Reset sections
    secEls.forEach((el) => {
      renderSectionCards(el, Number(el.dataset.rel), []);
      renderSectionText(el, "");
    });

    if (activeConnErrName) {
      helperLabel.querySelector(".lwbg-text").innerHTML = t.connErr(escapeHtml(activeConnErrName));
      helperLabel.classList.remove("hidden");
    }

    if (phase === "LOBBY" || phase === "READY_CHECK") {
      for (let abs = 0; abs < 4; abs++) {
        const s = state.seats[abs];
        const r = relLoc(abs);
        if (s && s.ready) {
          renderSectionText(secEls[r], t.readyLabel);
        }
      }
    } else if (phase === "DEALING") {
      const prog = state.dealProgress || 0;
      const tot = state.dealTotal || 0;
      const startSeat = state.dealStartSeat || 0;
      const startName = state.seats[startSeat] ? state.seats[startSeat].name : "";
      const line1 = lang === "zh" ? `发牌中 ${prog}/${tot}` : `Dealing ${prog}/${tot}`;
      const line2 = startName
        ? (lang === "zh" ? `先发：${escapeHtml(startName)}` : `First: ${escapeHtml(startName)}`)
        : "";
      helperLabel.querySelector(".lwbg-text").innerHTML = line2 ? `${line1}<br/>${line2}` : line1;
      helperLabel.classList.remove("hidden");
    } else if (phase === "TRADING") {
      const gap = state.tradeGap;
      if (gap >= 1 && gap <= 3) {
        for (let abs = 0; abs < 4; abs++) {
          const r = relLoc(abs);
          const s = state.seats[abs];
          const img = arrowImgs[gap][r];
          img.src = `/static/assets/Arrows/${gap}${r}${s && s.tradeSubmitted ? "b" : "a"}.png`;
          img.classList.remove("hidden");
        }
      }
      if (!state.myTradeSubmitted && !watch) {
        passLabel.querySelector(".lwbg-text").textContent = t.passingHint;
        passLabel.classList.remove("hidden");
      }
    } else if (phase === "EXHIBITING" || phase === "OPENING_PAUSE") {
      for (let abs = 0; abs < 4; abs++) {
        const s = state.seats[abs];
        const r = relLoc(abs);
        if (s && s.hasShown) {
          if (s.exposedCards && s.exposedCards.length > 0) {
            const shownCards = s.exposedCards.map((fa, idx) => ({
              id: -1000 - abs * 10 - idx,
              alias: fa.slice(0, 2),
              exposed: fa.length === 3 ? (fa[2] === "x" ? 1 : 2) : 0,
            }));
            renderSectionCards(secEls[r], r, shownCards);
          } else {
            renderSectionText(secEls[r], t.passLabel);
          }
        }
      }
      if (phase === "EXHIBITING" && !watch && state.yourSeat !== null && !state.seats[state.yourSeat]?.hasShown) {
        const flags = getHandExposableFlags();
        const cfg = state.config;
        const msg = pendingErrHtml || getExposureHint(lang, flags, cfg.multGet, cfg.multExp);
        bigHelperLabel.querySelector(".lwbg-text").innerHTML = msg;
        bigHelperLabel.classList.remove("hidden");
      }
    } else if (phase === "PLAYING" || phase === "ROUND_END" || phase === "FRAME_END") {
      if (historyShown) {
        for (let abs = 0; abs < 4; abs++) {
          const cards = state.lastTrick[String(abs)] || [];
          const isWin = cards.length > 0 && state.lastTrickWinner === abs;
          renderSectionCards(secEls[relLoc(abs)], relLoc(abs), cards, isWin);
        }
      } else {
        for (const item of state.currentTrick || []) {
          const r = relLoc(item.seat);
          const isWin = item.cards && item.cards.length > 0 && state.currentTrickWinner === item.seat;
          renderSectionCards(secEls[r], r, item.cards, isWin);
        }
      }
      if (pendingErrHtml) {
        helperLabel.querySelector(".lwbg-text").innerHTML = pendingErrHtml;
        helperLabel.classList.remove("hidden");
      }
    }

    renderScoreboard();
  }

  function getHandExposableFlags() {
    const flags = [false, false, false, false];
    for (const c of state.myHand) {
      if (c.alias === "TC") flags[0] = true;
      else if (c.alias === "JD") flags[1] = true;
      else if (c.alias === "QS") flags[2] = true;
      else if (c.alias === "AH") flags[3] = true;
    }
    return flags;
  }

  // ==================== HAND PANEL ====================
  function currentButtonMode() {
    const me = state.yourSeat !== null ? state.seats[state.yourSeat] : null;
    if (!me || watch) return "NONE";
    if (state.phase === "LOBBY" || state.phase === "READY_CHECK") {
      return me.ready ? "NONE" : "READY";
    }
    if (state.phase === "TRADING") {
      return me.tradeSubmitted ? "NONE" : "TRADE";
    }
    if (state.phase === "EXHIBITING") {
      return me.hasShown ? "NONE" : "EXPOSE";
    }
    if (state.phase === "PLAYING" && state.currentTurn === state.yourSeat && state.myHand.length > 0) {
      return "PLAY";
    }
    return "NONE";
  }

  function getDhAutoMode(s) {
    if (!s) return "off";
    if (s.autoPlayMode) return s.autoPlayMode;
    if (s.autoPlay) return "always";
    if (s.autoPlayOnce) return "once";
    return "off";
  }

  function updateDhAutoAndTimer() {
    dhTimerEls.forEach((el) => el && el.classList.add("hidden"));
    if (!dhAutoBtn) return;
    const me = state.yourSeat !== null ? state.seats[state.yourSeat] : null;
    if (!me) {
      if (dhAutoWrap) dhAutoWrap.classList.add("hidden");
      dhAutoBtn.classList.add("hidden");
      if (dhAutoMenu) dhAutoMenu.classList.add("hidden");
      return;
    }
    if (dhAutoWrap) dhAutoWrap.classList.remove("hidden");
    dhAutoBtn.classList.remove("hidden");
    const mode = getDhAutoMode(me);
    dhAutoBtn.classList.toggle("active", mode === "always");
    dhAutoBtn.classList.toggle("once-active", mode === "once");
    if (mode !== "off" && dhAutoMenu) dhAutoMenu.classList.add("hidden");
    dhAutoBtn.textContent = mode === "always"
      ? (lang === "zh" ? "取消托管" : "Cancel Auto")
      : mode === "once"
        ? (lang === "zh" ? "取消本局" : "Cancel Frame")
        : (lang === "zh" ? "托管" : "Auto");
    if (dhAutoOnceBtn) dhAutoOnceBtn.textContent = lang === "zh" ? "托管本局" : "Auto This Frame";
    if (dhAutoAlwaysBtn) dhAutoAlwaysBtn.textContent = lang === "zh" ? "长期托管" : "Auto Always";

    if (state.phase === "PLAYING" && state.currentTurn !== null && state.currentTurn !== undefined) {
      const dl = state.turnDeadlineTs;
      const hasDeadline = !!(dl && dl > 0);
      const isInfinite = !(state.config && state.config.turnTimeout > 0);
      if (hasDeadline || isInfinite) {
        const rel = relLoc(state.currentTurn);
        const target = dhTimerEls[rel];
        if (target) {
          if (hasDeadline) {
            const rem = Math.max(0, Math.ceil((dl - Date.now()) / 1000));
            target.textContent = `⏱ ${rem}s`;
            target.classList.toggle("urgent", rem <= 5);
            target.classList.remove("infinite");
          } else {
            target.textContent = "⏱ ♾️";
            target.classList.remove("urgent");
            target.classList.add("infinite");
          }
          target.classList.remove("hidden");
        }
      }
    }
  }

  function computeSelectableIds(mode) {
    const hand = state.myHand;
    if (mode === "TRADE") {
      if (selectedCardIds.size >= 3) return new Set();
      return new Set(hand.map((c) => c.id));
    }
    if (mode === "EXPOSE") {
      return new Set(hand.filter((c) => C.isExposable(c)).map((c) => c.id));
    }
    if (mode === "PLAY") {
      return C.getHintFeasibleIds(hand, state.leadCards, Array.from(selectedCardIds), state.firstRound);
    }
    return null; // null => all cards unmasked (wait/idle)
  }

  function canPreselectPlay() {
    if (watch || state.phase !== "PLAYING") return false;
    if (state.yourSeat === null || state.yourSeat === undefined) return false;
    if (state.currentTurn === state.yourSeat) return false;
    if (!state.myHand || state.myHand.length === 0) return false;
    if (!state.leadCards || state.leadCards.length === 0) return false;
    if ((state.currentTrick || []).some((e) => e && e.seat === state.yourSeat)) return false;
    return true;
  }

  function renderHandPanel() {
    const t = T();
    const mode = currentButtonMode();
    const picking = cardMode();

    // Update midButton
    if (mode === "NONE") {
      midBtn.classList.add("hidden");
      midBtn.disabled = true;
    } else if (mode === "READY") {
      midBtn.classList.remove("hidden");
      midBtn.textContent = t.btnReady;
      midBtn.disabled = false;
    } else if (mode === "TRADE") {
      midBtn.classList.remove("hidden");
      midBtn.textContent = t.btnTrade;
      midBtn.disabled = selectedCardIds.size !== 3;
    } else if (mode === "EXPOSE") {
      midBtn.classList.remove("hidden");
      midBtn.textContent = selectedCardIds.size > 0 ? t.btnShow : t.btnPass;
      midBtn.disabled = false;
    } else if (mode === "PLAY") {
      midBtn.classList.remove("hidden");
      midBtn.textContent = t.btnPlay;
      const need = state.leadCards && state.leadCards.length > 0 ? state.leadCards.length : 1;
      midBtn.disabled = selectedCardIds.size < need;
    }

    // Update Last Round button
    const showLast = state.phase === "PLAYING" || state.phase === "ROUND_END" || state.phase === "FRAME_END";
    lastRoundBtn.classList.toggle("hidden", !showLast);
    lastRoundBtn.disabled = !showLast || Object.keys(state.lastTrick || {}).length === 0;

    // Render cards in hand (114x156, +20% over table cards, responsive spacing)
    const hand = C.sortCards(state.myHand || []);
    const n = hand.length;
    const { step, x0 } = computeHandLayout(n);

    const isInteractive = picking === "TRADE" || picking === "EXPOSE" || picking === "PLAY";
    let maskSet = null; // cards that stay UNMASKED
    if (picking === "PLAY") {
      maskSet = C.getHintFeasibleIds(hand, state.leadCards, Array.from(selectedCardIds), state.firstRound);
    } else if (picking === "EXPOSE") {
      maskSet = new Set(hand.filter((c) => C.isExposable(c)).map((c) => c.id));
    } else if (picking === "TRADE") {
      maskSet = selectedCardIds.size < 3 ? new Set(hand.map((c) => c.id)) : new Set();
    } else if (!watch && (state.phase === "PLAYING" || state.phase === "ROUND_END")) {
      maskSet = new Set(); // dimmed while waiting for first lead / after playing / round end
    }

    // Prune any selectedCardIds no longer in hand
    const handIdSet = new Set(hand.map((c) => c.id));
    for (const id of Array.from(selectedCardIds)) {
      if (!handIdSet.has(id)) selectedCardIds.delete(id);
    }

    // A card keeps its element as long as it is in the hand: a click is not lost when news from the table arrives between
    // pressing and releasing the button, and no picture is loaded again.
    const old = new Map();
    cardsPanel.querySelectorAll(".card-hand").forEach((el) => old.set(el.dataset.key, el));
    hand.forEach((card, i) => {
      const isSelected = selectedCardIds.has(card.id) || highlightedTradeInIds.has(card.id);
      const isMasked = maskSet !== null && !isSelected && !maskSet.has(card.id);
      const key = `${card.id}:${card.alias}:${card.exposed}`;
      let el = old.get(key);
      old.delete(key);
      if (!el) {
        el = createCardElement(card, { hand: true });
        el.dataset.key = key;
      }
      el.classList.toggle("disabled", !isInteractive);
      el.classList.toggle("card-selected-in", highlightedTradeInIds.has(card.id));
      const mask = el.querySelector(".card-mask");
      if (isMasked && !mask) {
        const m = document.createElement("div");
        m.className = "card-mask";
        el.appendChild(m);
      } else if (!isMasked && mask) {
        mask.remove();
      }
      el.style.left = `${x0 + i * step}px`;
      el.style.top = isSelected ? "0px" : "24px";
      el.style.zIndex = String(i + 1);
      if (cardsPanel.children[i] !== el) cardsPanel.insertBefore(el, cardsPanel.children[i] || null);
    });
    old.forEach((el) => el.remove());
  }

  /** What a click on a hand card does now; also while the others play to a trick that has been led ("PLAY" in advance). */
  function cardMode() {
    const mode = currentButtonMode();
    return mode === "NONE" && canPreselectPlay() ? "PLAY" : mode;
  }

  cardsPanel.addEventListener("click", (ev) => {
    const el = ev.target.closest(".card-hand");
    const mode = cardMode();
    if (!el || !["TRADE", "EXPOSE", "PLAY"].includes(mode)) return;
    const card = (state.myHand || []).find((c) => c.id === Number(el.dataset.id));
    if (card) onCardClick(card, mode);
  });

  function onCardClick(card, mode) {
    pendingErrHtml = "";
    highlightedTradeInIds.clear();

    if (selectedCardIds.has(card.id)) {
      selectedCardIds.delete(card.id);
      renderHandPanel();
      renderCenterPanel();
      return;
    }

    if (mode === "TRADE") {
      if (selectedCardIds.size >= 3) return;
      selectedCardIds.add(card.id);
    } else if (mode === "EXPOSE") {
      if (!C.isExposable(card)) return;
      selectedCardIds.add(card.id);
    } else if (mode === "PLAY") {
      const feasible = C.getFeasibleIds(state.myHand, state.leadCards, Array.from(selectedCardIds), state.firstRound);
      if (!feasible.has(card.id)) {
        // Check if swapping single selection works nicely
        const soloFeasible = C.getFeasibleIds(state.myHand, state.leadCards, [], state.firstRound);
        if (selectedCardIds.size > 0 && soloFeasible.has(card.id)) {
          selectedCardIds.clear();
          selectedCardIds.add(card.id);
        } else {
          return;
        }
      } else {
        selectedCardIds.add(card.id);
      }
    }

    renderHandPanel();
    renderCenterPanel();
  }

  if (typeof window.attachCardDragSelect === "function") {
    window.attachCardDragSelect({
      container: cardsPanel,
      cardSelector: ".card-hand",
      getId: (el) => parseInt(el.dataset.id, 10),
      isEnabled: () => ["TRADE", "EXPOSE", "PLAY"].includes(cardMode()),
      onToggle: (el, cid) => {
        const mode = cardMode();
        const card = (state.myHand || []).find((c) => c.id === cid);
        if (!card) return;
        pendingErrHtml = "";
        highlightedTradeInIds.clear();
        if (selectedCardIds.has(cid)) {
          selectedCardIds.delete(cid);
          el.style.top = "24px";
          return;
        }
        if (mode === "TRADE") {
          if (selectedCardIds.size >= 3) return;
          selectedCardIds.add(cid);
          el.style.top = "0px";
        } else if (mode === "EXPOSE") {
          if (!C.isExposable(card)) return;
          selectedCardIds.add(cid);
          el.style.top = "0px";
        } else if (mode === "PLAY") {
          const feasible = C.getFeasibleIds(state.myHand, state.leadCards, Array.from(selectedCardIds), state.firstRound);
          if (!feasible.has(cid)) return;
          selectedCardIds.add(cid);
          el.style.top = "0px";
        }
      },
      onFinish: (count) => {
        if (count > 0) {
          renderHandPanel();
          renderCenterPanel();
        }
      },
    });
  }

  function getForcedFollowIds(hand, leadCards, firstRound) {
    if (!leadCards || leadCards.length === 0 || !hand || hand.length === 0) return [];
    const need = leadCards.length;
    if (hand.length <= need) return hand.map((c) => c.id);
    const ls = C.suitOf(leadCards[0]);
    const same = hand.filter((c) => C.suitOf(c) === ls);
    const safeNonScoring = (cards) => cards.filter((c) => !(firstRound && C.scoringInRound1(c)));

    if (need === 1) {
      if (same.length === 1) return [same[0].id];
      if (same.length > 1 && new Set(same.map((c) => c.alias)).size === 1) return [same[0].id];
      if (same.length === 0) {
        const safe = safeNonScoring(hand);
        if (safe.length === 1) return [safe[0].id];
        if (safe.length === 0 && hand.length === 1) return [hand[0].id];
      }
      return [];
    }

    // need === 2 (following a pair)
    if (same.length >= 2) {
      const byAlias = new Map();
      for (const c of same) {
        if (!byAlias.has(c.alias)) byAlias.set(c.alias, []);
        byAlias.get(c.alias).push(c);
      }
      const pairs = [];
      for (const grp of byAlias.values()) {
        if (grp.length >= 2) pairs.push(grp.slice(0, 2));
      }
      if (pairs.length === 1) {
        // DoubleHearts enforces pair follow when holding a pair of the led suit
        return [pairs[0][0].id, pairs[0][1].id];
      }
      if (same.length === 2 || new Set(same.map((c) => c.alias)).size === 1) {
        return [same[0].id, same[1].id];
      }
      return [];
    }

    // Insufficient cards of led suit: all cards in `same` MUST be played
    const forced = same.map((c) => c.id);
    const forcedSet = new Set(forced);
    const rest = hand.filter((c) => !forcedSet.has(c.id));
    const remNeed = need - forced.length;
    const safeRest = safeNonScoring(rest);
    if (safeRest.length === remNeed) {
      return forced.concat(safeRest.map((c) => c.id));
    }
    return forced;
  }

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

  function shouldAutoMonoSweep(st) {
    if (!st || st.phase !== "PLAYING" || st.firstRound) return false;
    const me = st.yourSeat;
    if (me === null || me === undefined) return false;
    if (st.currentTurn !== me) return false;
    if (st.leadCards && st.leadCards.length > 0) return false;
    const meInfo = st.seats && st.seats[me];
    if (!meInfo || meInfo.autoPlay || meInfo.autoPlayOnce) return false;
    const hand = st.myHand || [];
    if (hand.length < 2) return false;
    const suit = C.suitOf(hand[0]);
    if (hand.some((c) => C.suitOf(c) !== suit)) return false;
    const voids = st.seatVoids;
    if (!Array.isArray(voids) || voids.length !== 4) return false;
    for (let opp = 0; opp < 4; opp++) {
      if (opp === me) continue;
      if (!Array.isArray(voids[opp]) || !voids[opp].includes(suit)) return false;
    }
    return true;
  }

  function shouldAutoLeadSingle2C(st) {
    if (!st || st.phase !== "PLAYING" || !st.firstRound) return false;
    const me = st.yourSeat;
    if (me === null || me === undefined) return false;
    if (st.currentTurn !== me) return false;
    if (st.leadCards && st.leadCards.length > 0) return false;
    const meInfo = st.seats && st.seats[me];
    if (!meInfo || meInfo.autoPlay || meInfo.autoPlayOnce) return false;
    const c2s = (st.myHand || []).filter((c) => c.alias === "2C");
    return c2s.length === 1;
  }

  function getAutoPlayTargetIds(st) {
    if (shouldAutoFollowAll(st) || shouldAutoMonoSweep(st)) {
      return (st.myHand || []).map((c) => c.id);
    }
    if (shouldAutoLeadSingle2C(st)) {
      const c2 = (st.myHand || []).find((c) => c.alias === "2C");
      return c2 ? [c2.id] : null;
    }
    return null;
  }

  function shouldAutoPlayAll(st) {
    return shouldAutoFollowAll(st) || shouldAutoMonoSweep(st) || shouldAutoLeadSingle2C(st);
  }

  function cancelAutoFollowAll() {
    if (autoFollowAllTimer) {
      clearTimeout(autoFollowAllTimer);
      autoFollowAllTimer = null;
    }
    autoFollowAllKey = "";
  }

  function maybeAutoFollowAll() {
    const targetIds = getAutoPlayTargetIds(state);
    if (!targetIds || targetIds.length === 0) {
      cancelAutoFollowAll();
      return false;
    }
    const key = `${state.frameId}:${state.turnSeq}`;
    if (autoFollowAllKey === key) return true;
    cancelAutoFollowAll();
    cancelTestAction(false);
    autoFollowAllKey = key;
    const capturedFid = state.frameId;
    const capturedTseq = state.turnSeq;
    selectedCardIds = new Set(targetIds);
    renderHandPanel();
    autoFollowAllTimer = setTimeout(() => {
      autoFollowAllTimer = null;
      if (autoFollowAllKey !== key) return;
      if (!ws || ws.readyState !== WebSocket.OPEN) return;
      if (state.frameId !== capturedFid || state.turnSeq !== capturedTseq) return;
      const playIds = getAutoPlayTargetIds(state);
      if (!playIds || playIds.length === 0) return;
      selectedCardIds.clear();
      sendAction("PLAY", { cardIds: playIds, turnSeq: state.turnSeq });
    }, 350);
    return true;
  }

  function maybeAutoSelectAndPlay() {
    if (maybeAutoFollowAll()) return;
    if (testConfig.enabled) return; // Test mode handles auto-actions with configured latency
    if (currentButtonMode() !== "PLAY") return;
    if (!state.leadCards || state.leadCards.length === 0) return; // Only auto-select when following
    const key = `${state.frameId}:${state.turnSeq}`;
    if (key === lastAutoSelectedKey) return;
    const hand = state.myHand;
    if (!hand || hand.length === 0) return;

    const forced = getForcedFollowIds(hand, state.leadCards, state.firstRound);
    lastAutoSelectedKey = key;
    if (forced.length > 0 && selectedCardIds.size === 0) {
      selectedCardIds = new Set(forced);
      renderHandPanel();
    }
  }

  // ==================== FULL RENDER ====================
  function renderWelcome() {
    document.body.classList.remove("mode-game");
    document.body.classList.add("mode-welcome");
    welcomePanel.classList.remove("hidden");
    gamePanel.classList.add("hidden");

    const t = T();
    for (let i = 0; i < 4; i++) {
      const s = state.seats[i];
      const el = seatEls[i];
      const avt = el.querySelector(".seat-avatar");
      const nm = el.querySelector(".seat-name");
      const btn = el.querySelector(".sit-btn");
      if (s) {
        avt.classList.remove("empty");
        avt.style.backgroundImage = `url('/static/assets/Avatars/avatar${String(s.avatar).padStart(2, "0")}.png')`;
        const aMode = getDhAutoMode(s);
        avt.classList.toggle("auto-always", aMode === "always");
        avt.classList.toggle("auto-once", aMode === "once");
        avt.title = aMode === "always"
          ? (lang === "zh" ? "长期托管中" : "Auto Always")
          : aMode === "once"
            ? (lang === "zh" ? "本局托管中" : "Auto This Frame")
            : "";
        nm.textContent = s.name;
        nm.classList.remove("hidden");
        btn.classList.add("hidden");
      } else {
        avt.classList.add("empty");
        avt.classList.remove("auto-always", "auto-once");
        avt.title = "";
        avt.style.backgroundImage = "none";
        nm.textContent = "";
        nm.classList.add("hidden");
        btn.textContent = t.sitButton;
        btn.classList.remove("hidden");
        btn.disabled = false;
      }
    }

    if (activeConnErrName) {
      seatErrLabel.textContent = t.connErr(activeConnErrName);
    }
    updateAvatarSelection();
    applyLayout();
  }

  function renderGame() {
    document.body.classList.remove("mode-welcome");
    document.body.classList.add("mode-game");
    welcomePanel.classList.add("hidden");
    gamePanel.classList.remove("hidden");

    const t = T();
    for (let abs = 0; abs < 4; abs++) {
      const r = relLoc(abs);
      const s = state.seats[abs];
      const pel = playerEls[r];
      const tscore = pel.querySelector(".player-tscore");
      const avt = pel.querySelector(".player-avatar");
      const nm = pel.querySelector(".player-name");
      if (s) {
        tscore.innerHTML = `${t.totalScore}<span class="num">${s.totalScore}</span>`;
        avt.classList.remove("empty");
        avt.classList.toggle("disconnected", !s.connected);
        avt.style.backgroundImage = `url('/static/assets/Avatars/avatar${String(s.avatar).padStart(2, "0")}.png')`;
        const aMode = getDhAutoMode(s);
        avt.classList.toggle("auto-always", aMode === "always");
        avt.classList.toggle("auto-once", aMode === "once");
        avt.title = aMode === "always"
          ? (lang === "zh" ? "长期托管中" : "Auto Always")
          : aMode === "once"
            ? (lang === "zh" ? "本局托管中" : "Auto This Frame")
            : "";
        nm.textContent = s.name;
      } else {
        tscore.innerHTML = `${t.totalScore}<span class="num">0</span>`;
        avt.classList.add("empty");
        avt.classList.remove("disconnected", "auto-always", "auto-once");
        avt.title = "";
        avt.style.backgroundImage = "none";
        nm.textContent = "";
      }
      renderAssetPanel(r, s);
    }

    renderRulePanel();
    renderCenterPanel();
    renderHandPanel();
    renderGodPanel();
    updateDhAutoAndTimer();
    updatePageTitle();
    applyLayout();
  }

  function renderGodPanel() {
    const badge = $("god-badge");
    const panel = $("god-panel");
    const body = $("god-panel-body");
    const title = $("god-panel-title");
    if (!badge || !panel || !body || !title) return;
    const active = Boolean(godModeActive && state.godMode);
    if (!active) {
      badge.classList.add("hidden");
      panel.classList.add("hidden");
      return;
    }
    badge.textContent = lang === "zh" ? "👁 上帝模式" : "👁 GOD MODE";
    badge.classList.toggle("shift-right", testConfig.enabled);
    badge.classList.remove("hidden");
    const seated = state.yourSeat !== null && state.yourSeat !== undefined;
    title.textContent = lang === "zh"
      ? (seated ? "👁 上帝模式 · 其他玩家手牌" : "👁 上帝观战 · 全部玩家手牌")
      : (seated ? "👁 God Mode · Other Hands" : "👁 God View · All Hands");

    const order = seated
      ? [(state.yourSeat + 2) % 4, (state.yourSeat + 3) % 4, (state.yourSeat + 1) % 4]
      : [0, 1, 2, 3];
    const dirLabel = (absSeat) => {
      if (!seated) {
        const namesZh = ["南 0", "东 1", "北 2", "西 3"];
        const namesEn = ["S 0", "E 1", "N 2", "W 3"];
        return lang === "zh" ? namesZh[absSeat] : namesEn[absSeat];
      }
      const r = relLoc(absSeat);
      const mapZh = { 0: "南", 1: "东", 2: "北", 3: "西" };
      const mapEn = { 0: "S", 1: "E", 2: "N", 3: "W" };
      return lang === "zh" ? mapZh[r] : mapEn[r];
    };

    const rows = [];
    for (const abs of order) {
      const s = state.seats[abs];
      if (!s) continue;
      const cards = Array.isArray(s.hand) ? s.hand : [];
      const cardsHtml = cards.length > 0
        ? cards.map((c, idx) => `<span class="god-card-wrap${c.exposed > 0 ? " exposed" : ""}" style="z-index:${idx + 1}" title="${c.alias}"><img src="/static/assets/CardImages/${c.alias}.png" alt="${c.alias}" /></span>`).join("")
        : `<span class="god-empty">${lang === "zh" ? "无手牌" : "No cards"}</span>`;
      rows.push(`
        <div class="god-row">
          <div class="god-row-head">
            <span class="god-dir">${dirLabel(abs)}</span>
            <span>${escapeHtml(s.name)}</span>
            <span class="god-cnt">${cards.length} ${lang === "zh" ? "张" : "cards"}</span>
          </div>
          <div class="god-cards">${cardsHtml}</div>
        </div>
      `);
    }
    if (rows.length === 0) {
      rows.push(`<div class="god-empty">${lang === "zh" ? "暂无玩家入座" : "No players seated"}</div>`);
    }
    body.innerHTML = rows.join("");
    panel.classList.toggle("hidden", !godPanelOpen);
  }

  function render() {
    if (state.yourSeat === null || state.yourSeat === undefined) {
      renderWelcome();
      renderGodPanel();
    } else {
      renderGame();
    }
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (ch) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[ch]));
  }

  // ==================== UI EVENT HANDLERS ====================
  nameField.value = myName;
  nameField.addEventListener("input", () => {
    myName = nameField.value;
    sessionStorage.setItem("dh_player_name", myName);
    nameErrLabel.textContent = "";
  });

  function validateNameClient(raw) {
    const t = T();
    if (!raw || !raw.trim()) return t.welcomeErr[1];
    if (new TextEncoder().encode(raw).length > 24) return t.welcomeErr[2];
    if (raw.includes("==") || raw.includes("~~")) return t.welcomeErr[3];
    return null;
  }

  document.querySelectorAll(".sit-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const seat = Number(btn.dataset.seat);
      const rawName = nameField.value.trim();
      const err = validateNameClient(rawName);
      if (err) {
        nameErrLabel.textContent = err;
        return;
      }
      nameErrLabel.textContent = "";
      seatErrLabel.textContent = "";
      myName = rawName;
      sessionStorage.setItem("dh_player_name", myName);
      sendAction("SITDOWN", { seat, avatar: myAvatar, name: rawName });
    });
  });

  midBtn.addEventListener("click", () => {
    const mode = currentButtonMode();
    pendingErrHtml = "";
    highlightedTradeInIds.clear();

    if (mode === "READY") {
      sendAction("READY", {});
    } else if (mode === "TRADE") {
      if (selectedCardIds.size !== 3) {
        pendingErrHtml = T().tableErr[8];
        renderCenterPanel();
        return;
      }
      const ids = Array.from(selectedCardIds);
      sendAction("TRADE", { cardIds: ids });
    } else if (mode === "EXPOSE") {
      const ids = Array.from(selectedCardIds);
      sendAction("SHOW", { cardIds: ids });
    } else if (mode === "PLAY") {
      const ids = Array.from(selectedCardIds);
      sendAction("PLAY", { cardIds: ids, turnSeq: state.turnSeq });
    }
  });

  lastRoundBtn.addEventListener("click", () => {
    if (Object.keys(state.lastTrick || {}).length === 0) return;
    historyShown = true;
    renderCenterPanel();
    if (historyTimer) clearTimeout(historyTimer);
    historyTimer = setTimeout(() => {
      historyShown = false;
      renderCenterPanel();
    }, 1500);
  });

  speakerBtn.addEventListener("click", () => {
    const muted = AUDIO.toggleMute();
    speakerBtn.textContent = muted ? "🔇" : "🔊";
  });

  document.querySelectorAll(".lang-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      lang = btn.dataset.lang;
      localStorage.setItem("dh_lang", lang);
      applyStaticI18n();
      render();
      if (watch) watch.refresh();
    });
  });

  // ==================== WEBSOCKET & SYNC ====================
  function sendAction(type, extra = {}) {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    if (type !== "SITDOWN") cancelTestAction(false);
    actionCounter += 1;
    const msg = {
      type,
      frameId: state.frameId,
      actionId: `${state.yourSeat ?? "x"}-${Date.now()}-${actionCounter}`,
      ...extra,
    };
    ws.send(JSON.stringify(msg));
  }

  function showConnErr(name) {
    activeConnErrName = name;
    if (connErrTimer) clearTimeout(connErrTimer);
    connErrTimer = setTimeout(() => {
      activeConnErrName = null;
      render();
    }, 5000);
  }

  function showWatched(seen) {
    state = seen;
    render();
  }

  function handleServerMessage(msg) {
    if (watch && (msg.type === "SYNC" || msg.type === "REPLAY")) {
      watch.receive(msg);
      return;
    }
    switch (msg.type) {
      case "WELCOME":
        setToken(msg.token);
        if (msg.config) state.config = msg.config;
        godModeActive = Boolean(msg.godMode);
        if (msg.godDenied) {
          alert(lang === "zh" ? "上帝模式仅限服务器本机客户端使用，已自动降级为普通模式。" : "God mode is restricted to localhost clients on the server machine.");
        }
        break;
      case "TAKESEAT":
        selectedCardIds.clear();
        highlightedTradeInIds.clear();
        pendingErrHtml = "";
        break;
      case "DONOTSIT":
        seatErrLabel.textContent = T().seatingErr;
        if (testConfig.enabled) {
          cancelTestAction(true);
          maybeScheduleTestAction();
        }
        break;
      case "DEAL_START":
        if (msg.frameId !== lastDealtFrameId) {
          lastDealtFrameId = msg.frameId;
          selectedCardIds.clear();
          highlightedTradeInIds.clear();
          pendingErrHtml = "";
          historyShown = false;
          lastAutoPlayedTurnSeq = -1;
          lastAutoSelectedKey = "";
          cancelTestAction(true);
          AUDIO.play("deal");
        }
        break;
      case "DEAL_CARD":
        if (msg.seat === state.yourSeat) {
          AUDIO.play("deal");
        }
        break;
      case "TRADE_READY":
        AUDIO.play("deal");
        break;
      case "TRADE_IN":
        selectedCardIds.clear();
        highlightedTradeInIds = new Set(msg.cardIds || []);
        setTimeout(() => {
          highlightedTradeInIds.clear();
          renderHandPanel();
        }, 2500);
        break;
      case "SHOWN":
        if (msg.cards && msg.cards.length > 0) {
          AUDIO.play("drop");
        }
        if (msg.seat === state.yourSeat) {
          selectedCardIds.clear();
        }
        break;
      case "PLAYED":
        historyShown = false;
        if (historyTimer) {
          clearTimeout(historyTimer);
          historyTimer = null;
        }
        if (msg.seat === state.yourSeat) {
          selectedCardIds.clear();
          highlightedTradeInIds.clear();
        }
        AUDIO.play("play");
        break;
      case "OPENING":
        pendingErrHtml = "";
        selectedCardIds.clear();
        break;
      case "ASSET":
        break;
      case "ENDFRAME":
        selectedCardIds.clear();
        highlightedTradeInIds.clear();
        pendingErrHtml = "";
        lastAutoPlayedTurnSeq = -1;
        lastAutoSelectedKey = "";
        cancelAutoFollowAll();
        cancelTestAction(true);
        break;
      case "CONNRESET":
        selectedCardIds.clear();
        highlightedTradeInIds.clear();
        pendingErrHtml = "";
        historyShown = false;
        lastAutoPlayedTurnSeq = -1;
        lastAutoSelectedKey = "";
        cancelAutoFollowAll();
        cancelTestAction(true);
        showConnErr(msg.name || "");
        break;
      case "REJECT": {
        const reason = msg.reason || "";
        if (reason.startsWith("err:")) {
          const code = Number(reason.slice(4));
          if (code === 9) {
            pendingErrHtml = getExposureErr(lang, getHandExposableFlags(), state.config.multGet, state.config.multExp);
          } else {
            pendingErrHtml = T().tableErr[code] || "";
          }
          renderCenterPanel();
        }
        break;
      }
      case "SYNC": {
        // Monotonic guard: ignore stale snapshots unless frameId advanced
        if (msg.frameId < state.frameId) return;
        if (msg.frameId === state.frameId && msg.stateSeq < state.stateSeq) return;
        const prevPhase = state.phase;
        const prevSeat = state.yourSeat;
        state = msg;

        // Clear local selections on phase transitions
        if (prevPhase !== state.phase || prevSeat !== state.yourSeat) {
          if (state.phase === "PLAYING" && prevPhase !== "ROUND_END") {
            pendingErrHtml = "";
          }
          if (state.phase === "TRADING" || state.phase === "EXHIBITING" || state.phase === "READY_CHECK") {
            if (prevPhase !== state.phase) selectedCardIds.clear();
          }
          if (state.phase === "PLAYING" && prevPhase === "OPENING_PAUSE") {
            lastPlayFrameId = state.frameId;
          }
        }
        render();
        maybeAutoSelectAndPlay();
        if (!shouldAutoPlayAll(state)) {
          maybeScheduleTestAction();
        }
        break;
      }
      case "AI_ACTION": {
        if (!testConfig.enabled) break;
        if (msg.frameId !== state.frameId) break;
        const mode = msg.mode;
        const ids = Array.isArray(msg.cardIds) ? msg.cardIds : [];
        if (mode === "TRADE" && currentButtonMode() === "TRADE") {
          const finalIds = ids.length === 3 ? ids : shuffleArray((state.myHand || []).map((c) => c.id)).slice(0, 3);
          if (finalIds.length === 3) {
            selectedCardIds = new Set(finalIds);
            renderHandPanel();
            sendAction("TRADE", { cardIds: finalIds });
          }
        } else if (mode === "EXPOSE" && currentButtonMode() === "EXPOSE") {
          selectedCardIds = new Set(ids);
          renderHandPanel();
          sendAction("SHOW", { cardIds: ids });
        } else if (mode === "PLAY" && currentButtonMode() === "PLAY" && msg.turnSeq === state.turnSeq) {
          const finalIds = ids.length > 0 ? ids : pickTestPlayCardIds();
          if (finalIds.length > 0) {
            selectedCardIds = new Set(finalIds);
            renderHandPanel();
            sendAction("PLAY", { cardIds: finalIds, turnSeq: state.turnSeq });
          }
        }
        break;
      }
      case "PONG":
        break;
    }
  }

  function connect() {
    if (reconnectTimer) {
      clearTimeout(reconnectTimer);
      reconnectTimer = null;
    }
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const tok = getToken();
    const q = new URLSearchParams();
    if (tok) q.set("token", tok);
    if (godRequested) q.set("god", "1");
    const qs = q.toString() ? `?${q.toString()}` : "";
    const url = `${proto}//${window.location.host}/ws${qs}`;

    ws = new WebSocket(url);

    ws.addEventListener("open", () => {
      reconnectDelay = 500;
      connBanner.classList.add("hidden");
      if (pingTimer) clearInterval(pingTimer);
      pingTimer = setInterval(() => {
        if (ws && ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: "PING", ts: Date.now() }));
        }
      }, 10000);
    });

    ws.addEventListener("message", (ev) => {
      let msg;
      try {
        msg = JSON.parse(ev.data);
      } catch (_) {
        return;
      }
      handleServerMessage(msg);
    });

    ws.addEventListener("close", () => {
      cancelAutoFollowAll();
      cancelTestAction(true);
      if (pingTimer) {
        clearInterval(pingTimer);
        pingTimer = null;
      }
      connBanner.classList.remove("hidden");
      reconnectTimer = setTimeout(connect, reconnectDelay);
      reconnectDelay = Math.min(4000, reconnectDelay * 2);
    });

    ws.addEventListener("error", () => {
      try {
        ws.close();
      } catch (_) {}
    });
  }

  // ==================== BOOT ====================
  if (testConfig.enabled) {
    const badge = $("test-badge");
    badge.textContent = `TEST (IS-CFR AI) · ${testConfig.latencyMs}ms`;
    badge.classList.remove("hidden");
    if (testConfig.preferredName && !myName) {
      myName = testConfig.preferredName;
      nameField.value = myName;
      sessionStorage.setItem("dh_player_name", myName);
    }
  }
  let dhAutoHoverTimer = null;
  function clearDhAutoHoverTimer() {
    if (dhAutoHoverTimer !== null) {
      clearTimeout(dhAutoHoverTimer);
      dhAutoHoverTimer = null;
    }
  }
  function openDhAutoMenuIfOff() {
    clearDhAutoHoverTimer();
    const me = state.yourSeat !== null ? state.seats[state.yourSeat] : null;
    if (!me || !dhAutoMenu) return;
    if (getDhAutoMode(me) === "off") {
      dhAutoMenu.classList.remove("hidden");
    }
  }
  function scheduleCloseDhAutoMenu() {
    clearDhAutoHoverTimer();
    dhAutoHoverTimer = setTimeout(() => {
      dhAutoHoverTimer = null;
      if (dhAutoMenu) dhAutoMenu.classList.add("hidden");
    }, 120);
  }
  if (dhAutoWrap) {
    dhAutoWrap.addEventListener("mouseenter", openDhAutoMenuIfOff);
    dhAutoWrap.addEventListener("mouseleave", scheduleCloseDhAutoMenu);
  }
  if (dhAutoBtn) {
    dhAutoBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const me = state.yourSeat !== null ? state.seats[state.yourSeat] : null;
      if (!me) return;
      const mode = getDhAutoMode(me);
      if (mode !== "off") {
        clearDhAutoHoverTimer();
        if (dhAutoMenu) dhAutoMenu.classList.add("hidden");
        sendAction("SET_AUTO", { enabled: false, mode: "off" });
      } else {
        openDhAutoMenuIfOff();
      }
    });
  }
  if (dhAutoOnceBtn) {
    dhAutoOnceBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      clearDhAutoHoverTimer();
      if (dhAutoMenu) dhAutoMenu.classList.add("hidden");
      const me = state.yourSeat !== null ? state.seats[state.yourSeat] : null;
      if (me && me.autoPlayMode === undefined) {
        window.alert(lang === "zh" ? "当前服务端版本较旧，请先重启服务端以启用「托管本局」。" : "Please restart the server to enable Auto This Frame.");
        return;
      }
      sendAction("SET_AUTO", { enabled: false, mode: "once" });
    });
  }
  if (dhAutoAlwaysBtn) {
    dhAutoAlwaysBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      clearDhAutoHoverTimer();
      if (dhAutoMenu) dhAutoMenu.classList.add("hidden");
      sendAction("SET_AUTO", { enabled: true, mode: "always" });
    });
  }
  document.addEventListener("click", (ev) => {
    if (dhAutoMenu && dhAutoWrap && !dhAutoWrap.contains(ev.target)) {
      dhAutoMenu.classList.add("hidden");
    }
  });
  window.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && dhAutoMenu) {
      dhAutoMenu.classList.add("hidden");
    }
  });
  const godBadge = $("god-badge");
  const godPanel = $("god-panel");
  const godHeader = $("god-panel-header");
  const godClose = $("god-panel-close");
  if (godBadge) {
    godBadge.addEventListener("click", () => {
      godPanelOpen = !godPanelOpen;
      renderGodPanel();
    });
  }
  if (godClose) {
    godClose.addEventListener("click", (ev) => {
      ev.stopPropagation();
      godPanelOpen = false;
      renderGodPanel();
    });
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
  setInterval(updateDhAutoAndTimer, 200);
  if (watch) {
    playerEls.forEach((el, rel) => {
      el.querySelector(".player-avatar").addEventListener("click", () => watch.look((state.yourSeat + rel) % 4));
    });
    watch.attach({
      window,
      lang: () => lang,
      send: (msg) => ws && ws.readyState === WebSocket.OPEN && ws.send(JSON.stringify(msg)),
      show: showWatched,
      sorted: (cards) => C.sortCards(cards),
      suit: (card) => C.suitOf(card),
      trump: () => false,
    });
  }

  applyStaticI18n();
  renderWelcome();
  connect();
})();
