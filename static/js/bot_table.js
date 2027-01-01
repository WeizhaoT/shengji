/* Watching four bots: whose place the table is seen from, stopping the game, and stepping back through what was played.
   The table itself is the ordinary game page in the frame on the right. It passes on what the server sends (receive)
   and draws the state it is given (client.show). */
window.BotTable = (function () {
  "use strict";

  const TEXT = {
    zh: {
      title: "4-Bot 对打", pause: "暂停", resume: "继续", live: "回到现场", start: "始",
      prevTrick: "上一墩", prevMove: "上一手", nextMove: "下一手", nextTrick: "下一墩",
      frame: (n) => `第 ${n} 局`, running: "进行中", paused: "已暂停", replay: "回放",
      at: (trick, move) => (trick ? `第 ${trick} 墩 第 ${move} 手` : "开局手牌"),
      dirs: ["南", "东", "北", "西"], count: (n) => `${n} 张`, dealer: "庄", caller: "主", kitty: "底牌", none: "无手牌",
      versions: "AI 版本", all: "全部改为", mixed: "各不相同", loading: "加载中…", change: "从下一手起生效",
    },
    en: {
      title: "Four bots", pause: "Pause", resume: "Resume", live: "Back to live", start: "0",
      prevTrick: "« Trick", prevMove: "‹ Play", nextMove: "Play ›", nextTrick: "Trick »",
      frame: (n) => `Frame ${n}`, running: "Running", paused: "Paused", replay: "Replay",
      at: (trick, move) => (trick ? `trick ${trick}, play ${move}` : "opening hands"),
      dirs: ["S", "E", "N", "W"], count: (n) => `${n} cards`, dealer: "D", caller: "T", kitty: "Kitty", none: "No cards",
      versions: "AI versions", all: "Set all to", mixed: "mixed", loading: "loading…", change: "Takes effect with the next play",
    },
  };
  const $ = (id) => document.getElementById(id);

  let client = null; // the game page
  let live = null; // the last state from the server, with every hand
  let past = null; // {frameId, step, view} while an earlier moment is shown
  let wanted = null; // the moment that was asked for last: {frameId, step}
  let seat = 0; // whose place the table is seen from

  // Step 0 is the start of play and step 4k the k-th trick once it is complete.
  const trickOf = (step) => Math.ceil(step / 4);
  const frames = () => (live ? live.botTable.frames : []);
  const newest = () => frames()[frames().length - 1];
  const stopped = () => Boolean(live && live.botTable.paused);

  /** The moment on screen. Between two tricks the live table is one step further than the last one kept. */
  function position() {
    if (wanted) return wanted;
    const f = newest();
    return f ? { frameId: f.frameId, step: live.currentTrick.length ? f.steps - 1 : f.steps } : null;
  }

  function stepsOf(frameId) {
    const f = frames().find((x) => x.frameId === frameId);
    return f ? f.steps : 0;
  }

  /** Which AI each seat has, or had at the moment on screen. */
  const versions = () => (past && past.view.versions) || live.botTable.versions;

  /** The state as the game page expects it for the seat we look from. The names on the table say which AI plays there. */
  function seen() {
    const s = past ? past.view : live;
    const ai = versions();
    const me = s.seats[seat];
    return {
      ...s,
      seats: s.seats.map((info, i) => info && { ...info, name: `${info.name} ${ai[i]}` }),
      yourSeat: seat,
      myHand: me ? me.hand : [],
      myTradeSubmitted: Boolean(me && me.tradeSubmitted),
      kitty: s.kitty || (s.dealer === seat ? s.godKitty : null),
      ...(past ? { turnDeadlineTs: null, callDeadlineTs: null } : {}),
    };
  }

  function redraw() {
    if (!client || !live) return;
    client.show(seen());
    refresh();
  }

  function receive(msg) {
    if (msg.type === "SYNC") {
      live = msg;
      if (wanted && wanted.step >= stepsOf(wanted.frameId)) wanted = past = null; // the server has started afresh
      if (past) refresh();
      else redraw();
    } else if (wanted && msg.frameId === wanted.frameId && msg.step === wanted.step) {
      past = msg;
      redraw();
    }
  }

  function go(frameId, step) {
    const last = stepsOf(frameId) - 1;
    if (last < 0) return;
    wanted = { frameId, step: Math.max(0, Math.min(last, step)) };
    if (!stopped()) client.send({ type: "PAUSE", paused: true });
    client.send({ type: "REPLAY", ...wanted });
  }

  function move(target) {
    const at = position();
    if (at) go(at.frameId, target(at.step));
  }
  const prevTrick = () => move((step) => 4 * (trickOf(step) - 1));
  const prevMove = () => move((step) => step - 1);
  const nextMove = () => wanted && move((step) => step + 1);
  const nextTrick = () => wanted && move((step) => 4 * (Math.floor(step / 4) + 1));

  function backToLive() {
    wanted = past = null;
    redraw();
  }

  function pauseOrResume() {
    if (!live) return;
    const resume = stopped();
    if (resume && wanted) backToLive();
    client.send({ type: "PAUSE", paused: !resume });
  }

  function look(at) {
    seat = at;
    redraw();
  }

  // ==================== The panel ====================
  function make(tag, cls, text) {
    const el = document.createElement(tag);
    if (cls) el.className = cls;
    if (text !== undefined) el.textContent = text;
    return el;
  }

  function cardRow(cards) {
    const row = make("div", "cards");
    let before = null;
    cards.forEach((card) => {
      const suit = client.suit(card);
      const el = make("span", [
        before !== null && suit !== before ? "gap" : "", card.exposed > 0 ? "shown" : "", client.trump(card) ? "trump" : "",
      ].join(" ").trim());
      const img = make("img");
      img.src = `/static/assets/CardImages/${card.alias}.png`;
      img.alt = card.alias;
      img.draggable = false;
      el.appendChild(img);
      row.appendChild(el);
      before = suit;
    });
    return row;
  }

  function refreshHands(t) {
    const s = past ? past.view : live;
    const ai = versions();
    const rows = s.seats.map((info, i) => {
      if (!info) return null;
      const box = make("div", `hand seat${i === seat ? " me" : ""}`);
      const head = make("div", "hand-head");
      head.appendChild(make("span", "dir", t.dirs[(i - seat + 4) % 4]));
      if (info.team !== undefined) head.appendChild(make("span", `team ${info.team ? "b" : "a"}`));
      head.appendChild(make("span", "", info.name));
      head.appendChild(make("span", "version", ai[i]));
      if (s.dealer === i) head.appendChild(make("span", "tag", t.dealer));
      if (s.callSeat === i) head.appendChild(make("span", "tag", t.caller));
      head.appendChild(make("span", "count", t.count(info.hand.length)));
      box.append(head, cardRow(client.sorted(info.hand)));
      box.addEventListener("click", () => look(i));
      return box;
    });
    if (s.godKitty && s.godKitty.length) {
      const box = make("div", "hand");
      const head = make("div", "hand-head");
      head.append(make("span", "dir", t.kitty), make("span", "count", t.count(s.godKitty.length)));
      box.append(head, cardRow(s.godKitty));
      rows.push(box);
    }
    $("hands").replaceChildren(...rows.filter(Boolean));
  }

  /** Lists to choose the AI of each seat from. They are only changed, never made anew, because one may be open. */
  function fill(select, options) {
    const key = JSON.stringify(options);
    if (select.dataset.options === key) return;
    select.dataset.options = key;
    select.replaceChildren(...options.map(([value, name]) => {
      const el = make("option", "", name);
      el.value = value;
      el.disabled = el.hidden = value === "";
      return el;
    }));
  }

  const choose = (list) => client.send({ type: "VERSIONS", versions: list });

  const seatLists = [0, 1, 2, 3].map((i) => {
    const label = make("label");
    const list = make("select");
    label.append(make("span"), list);
    list.addEventListener("change", () => {
      choose(seatLists.map((x) => x.value));
      list.blur();
    });
    $("versions").appendChild(label);
    return list;
  });
  $("version-all").addEventListener("change", (ev) => {
    choose(Array(4).fill(ev.target.value));
    ev.target.blur();
  });

  function refreshVersions(t) {
    const { chosen, choices, loading } = live.botTable;
    $("versions-title").textContent = `${t.versions} · ${loading ? t.loading : t.change}`;
    $("all-label").textContent = t.all;
    fill($("version-all"), [["", t.mixed], ...choices]);
    $("version-all").value = chosen.every((v) => v === chosen[0]) ? chosen[0] : "";
    seatLists.forEach((list, i) => {
      const info = live.seats[i];
      list.previousSibling.textContent = `${t.dirs[(i - seat + 4) % 4]} ${info ? info.name : ""}`;
      fill(list, choices);
      list.value = chosen[i];
    });
  }

  function refresh() {
    if (!client || !live) return;
    const t = TEXT[client.lang()] || TEXT.zh;
    const at = position();
    const listed = at ? at.frameId : null;
    const steps = listed === null ? 0 : stepsOf(listed);
    document.body.classList.toggle("stopped", stopped());
    document.title = t.title;
    $("title").textContent = t.title;
    $("where").textContent = wanted
      ? `${t.replay} · ${t.at(trickOf(wanted.step), ((wanted.step - 1) % 4) + 1)}`
      : stopped() ? t.paused : t.running;
    $("pause").textContent = stopped() ? t.resume : t.pause;
    $("back-to-live").textContent = t.live;
    $("back-to-live").disabled = !wanted;
    $("prev-trick").textContent = t.prevTrick;
    $("prev-move").textContent = t.prevMove;
    $("next-move").textContent = t.nextMove;
    $("next-trick").textContent = t.nextTrick;
    $("prev-trick").disabled = $("prev-move").disabled = !at || at.step <= 0;
    $("next-trick").disabled = $("next-move").disabled = !wanted || wanted.step >= steps - 1;

    const select = $("frame");
    const options = frames().map((f) => `${f.frameId}:${t.frame(f.frameNum)}`).join();
    if (select.dataset.options !== options) {
      select.dataset.options = options;
      select.replaceChildren(...frames().map((f) => {
        const el = make("option", "", t.frame(f.frameNum));
        el.value = String(f.frameId);
        return el;
      }));
    }
    select.disabled = steps === 0;
    if (listed !== null) select.value = String(listed);

    const tricks = [];
    for (let k = 0; steps > 0 && k <= trickOf(steps - 1); k++) {
      const el = make("button", wanted && trickOf(wanted.step) === k ? "now" : "", k ? String(k) : t.start);
      el.type = "button";
      el.title = k ? "" : t.at(0);
      el.addEventListener("click", () => go(listed, 4 * k));
      tricks.push(el);
    }
    $("tricks").replaceChildren(...tricks);
    refreshVersions(t);
    refreshHands(t);
  }

  $("pause").addEventListener("click", pauseOrResume);
  $("back-to-live").addEventListener("click", backToLive);
  $("prev-trick").addEventListener("click", prevTrick);
  $("prev-move").addEventListener("click", prevMove);
  $("next-move").addEventListener("click", nextMove);
  $("next-trick").addEventListener("click", nextTrick);
  $("frame").addEventListener("change", (ev) => {
    go(Number(ev.target.value), 0);
    ev.target.blur();
  });

  const KEYS = { " ": pauseOrResume, ArrowLeft: prevMove, ArrowRight: nextMove, ArrowUp: prevTrick, ArrowDown: nextTrick };
  function onKey(ev) {
    if (!KEYS[ev.key] || !client || !live || ev.target.tagName === "SELECT") return;
    ev.preventDefault();
    KEYS[ev.key]();
  }
  window.addEventListener("keydown", onKey);
  window.addEventListener("keyup", (ev) => ev.key === " " && ev.preventDefault()); // or the button in focus is pressed too

  function attach(page) {
    client = page;
    page.window.addEventListener("keydown", onKey);
  }

  // A browser that has seen an older version of the game page must not show that one here.
  const files = ["js/app.js", "js/shengji.js", "css/style.css", "css/shengji.css"];
  Promise.all(files.map((f) => fetch(`/static/${f}`, { cache: "reload" }).catch(() => null)))
    .then(() => { $("table").src = "/table"; });

  return { attach, receive, refresh, look, next: () => client.send({ type: "NEXT" }) };
})();
