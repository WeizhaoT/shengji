/* Exact bilingual strings from Java ui/MyText.java */
(function () {
  const COLORS = {
    heart: "rgb(224, 10, 40)",
    spade: "rgb(0, 50, 160)",
    diamond: "rgb(200, 100, 30)",
    club: "rgb(0, 60, 30)",
  };

  function c(txt, color) {
    return `<span style="color:${color}">${txt}</span>`;
  }

  const TWO_CLUBS = c("♣2", COLORS.club);
  const SHEEP = c("♦J", COLORS.diamond);
  const PIG = c("♠Q", COLORS.spade);
  const HEARTS = c("♥5~A", COLORS.heart);

  function fmtNum(v) {
    if (Math.abs(v - Math.round(v)) < 0.05) return String(Math.round(v));
    return v.toFixed(1);
  }

  function makeExposureEffects(lang, multGet, multExp) {
    if (lang === "en") {
      return [
        c("the Transformer ", COLORS.club) +
          c(`<b>♣T</b>`, COLORS.club) +
          c(` (total×(1+N_taken×${fmtNum(multGet)}+N_exposed×${fmtNum(multExp)}))`, COLORS.club),
        c("the Sheep ", COLORS.diamond) +
          c(`<b>♦J</b>`, COLORS.diamond) +
          c(" (×2 for each exposed)", COLORS.diamond),
        c("the Pig ", COLORS.spade) +
          c(`<b>♠Q</b>`, COLORS.spade) +
          c(" (×2 for each exposed)", COLORS.spade),
        c("Ace of Hearts ", COLORS.heart) +
          c(`<b>♥A</b>`, COLORS.heart) +
          c(" (all ", COLORS.heart) +
          c(`<b>♥</b>`, COLORS.heart) +
          c("×2 for each exposed)", COLORS.heart),
      ];
    }
    return [
      c("“变压器”", COLORS.club) +
        c(`<b>♣T</b>`, COLORS.club) +
        c(`(总分×(1+获得数×${fmtNum(multGet)}+亮牌数×${fmtNum(multExp)}))`, COLORS.club),
      c("“羊”", COLORS.diamond) +
        c(`<b>♦J</b>`, COLORS.diamond) +
        c("(每亮一张，所有羊×2)", COLORS.diamond),
      c("“猪”", COLORS.spade) +
        c(`<b>♠Q</b>`, COLORS.spade) +
        c("(每亮一张，所有猪×2)", COLORS.spade),
      c("“红桃A”", COLORS.heart) +
        c(`<b>♥A</b>`, COLORS.heart) +
        c("(每亮一张，所有", COLORS.heart) +
        c(`<b>♥</b>`, COLORS.heart) +
        c("×2)", COLORS.heart),
    ];
  }

  const TEXT = {
    en: {
      title: "Double Hearts",
      sitButton: "Sit",
      nameHint: "Please Input Your Name:",
      avatarHint: "Please Choose Your Avatar:",
      seatingErr: "Failed to sit down",
      passingHint: "Pass 3 cards along arrows",
      readyLabel: "READY",
      passLabel: "PASS",
      totalScore: "Total: ",
      score: "Score: ",
      ruleTitle: "Round Effects",
      legendTitle: "Legend",
      legendBase: "Base",
      legend2x: "Doubled",
      legend4x: "Quadrupled",
      scoreboardTitle: "Scoreboard",
      effectDelim: " and ",
      btnReady: "READY",
      btnPlay: "PLAY",
      btnTrade: "TRADE",
      btnShow: "SHOW",
      btnPass: "PASS",
      btnLastRound: "Last Round",
      reconnecting: "Connection lost — reconnecting...",
      welcomeErr: [
        "",
        "Name should NOT be empty or blank!",
        "Name should be at most 24-byte long!",
        'Name should NOT contain delimiters "==" or "~~"!',
        "Name is not encodable with Unicode",
      ],
      tableErr: [
        "",
        "You must choose at most 2 cards to play",
        "You must choose the same number of cards to follow",
        `You must lead the first round with only (double) ${TWO_CLUBS}`,
        "You must lead two cards only if they are a pair",
        `You cannot follow ${SHEEP}, ${PIG}, or ${HEARTS} in the first round unless you have to`,
        "You must not discard when the leading suit is not empty",
        "You must follow a pair when you have one in the leading suit",
        "You must trade out exactly 3 cards",
      ],
      exposureErrPrefix: "Only ",
      exposureErrSuffix: " are exposable.",
      exposureHintPrefix: "Expose ",
      exposureHintSuffix: " for upgraded effects.",
      exposureNone: "No card in your hand can be exposed. Choose to PASS this phase.",
      connErr: (name) => `Player "${name}" has left the table`,
    },
    zh: {
      title: "拱猪牵羊",
      sitButton: "坐下",
      nameHint: "请输入用户名：",
      avatarHint: "请选择头像：",
      seatingErr: "无法选择此座位",
      passingHint: "沿箭头传3张牌",
      readyLabel: "开始",
      passLabel: "不亮",
      totalScore: "总分：",
      score: "本局分：",
      ruleTitle: "本局效果",
      legendTitle: "得分栏图例",
      legendBase: "基础效果",
      legend2x: "双倍效果",
      legend4x: "四倍效果",
      scoreboardTitle: "积分榜",
      effectDelim: "和",
      btnReady: "准备",
      btnPlay: "出牌",
      btnTrade: "传牌",
      btnShow: "亮牌",
      btnPass: "不亮",
      btnLastRound: "上一轮",
      reconnecting: "连接已断开，正在重连……",
      welcomeErr: [
        "",
        "用户名不能为空！",
        "用户名不可超过24字节！",
        '用户名不可包含分隔符“==”或“~~”！',
        "用户名不可包含非Unicode字符",
      ],
      tableErr: [
        "",
        "最多只能打出2张牌",
        "跟牌数必须和领牌数一致",
        `第一轮领牌必须出单或双张${TWO_CLUBS}`,
        "双张领牌必须为一对",
        `非必要时，首轮不允许跟${SHEEP}，${PIG}以及${HEARTS}`,
        "领套非空时不可垫牌",
        "领套有对子时必须跟对",
        "传牌数量必须为3张",
      ],
      exposureErrPrefix: "亮牌必须在",
      exposureErrSuffix: "中选择",
      exposureHintPrefix: "选择亮出",
      exposureHintSuffix: "以升级其效果",
      exposureNone: "你没有可以亮出的牌，请选择不亮",
      connErr: (name) => `玩家“${name}”离开了牌桌`,
    },
  };

  function joinEffects(lang, flags, multGet, multExp) {
    const effs = makeExposureEffects(lang, multGet, multExp);
    const items = [];
    for (let i = 0; i < 4; i++) {
      if (flags[i]) items.push(effs[i]);
    }
    if (items.length === 0) return "";
    if (items.length === 1) return items[0];
    return items.slice(0, -1).join(", ") + TEXT[lang].effectDelim + items[items.length - 1];
  }

  window.DH_I18N = {
    COLORS,
    TEXT,
    getExposureHint(lang, flags, multGet, multExp) {
      if (!flags.some(Boolean)) return TEXT[lang].exposureNone;
      return TEXT[lang].exposureHintPrefix + joinEffects(lang, flags, multGet, multExp) + TEXT[lang].exposureHintSuffix;
    },
    getExposureErr(lang, flags, multGet, multExp) {
      if (!flags.some(Boolean)) return TEXT[lang].exposureNone;
      return TEXT[lang].exposureErrPrefix + joinEffects(lang, flags, multGet, multExp) + TEXT[lang].exposureErrSuffix;
    },
  };
})();
