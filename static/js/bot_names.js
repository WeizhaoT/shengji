/* Random bot name pool: ancient Chinese emperors' real personal names (本名) for Chinese mode. */
(function () {
  "use strict";

  const EMPEROR_BOT_NAMES = [
    "嬴政", "胡亥",
    "刘邦", "刘盈", "刘恒", "刘启", "刘彻", "刘询", "刘骜", "刘欣",
    "刘秀", "刘庄", "刘肇", "刘宏", "刘协",
    "曹丕", "曹睿", "刘备", "刘禅", "孙权",
    "司马炎", "司马衷", "司马睿", "司马绍",
    "刘裕", "萧道成", "萧衍", "陈霸先", "元宏", "高洋", "宇文邕",
    "杨坚", "杨广",
    "李渊", "李世民", "李治", "武曌", "李显", "李旦", "李隆基",
    "李亨", "李豫", "李纯", "李忱", "李晔",
    "朱温", "李存勖", "石敬瑭", "郭威", "柴荣", "李煜",
    "赵匡胤", "赵光义", "赵恒", "赵桢", "赵曙", "赵顼", "赵煦", "赵佶", "赵构", "赵昀",
    "完颜雍", "完颜亮", "忽必烈",
    "朱元璋", "朱允炆", "朱棣", "朱高炽", "朱瞻基", "朱祁镇", "朱祁钰",
    "朱见深", "朱厚照", "朱翊钧", "朱常洛", "朱由校", "朱由检",
    "福临", "玄烨", "胤禛", "弘历", "旻宁", "载淳", "溥仪",
  ];

  function pickRandomBotName(lang, usedNames, enFallback) {
    if (lang !== "zh") {
      return enFallback || `Test-${Math.floor(100 + Math.random() * 900)}`;
    }
    const blocked = new Set(Array.isArray(usedNames) ? usedNames : []);
    const avail = EMPEROR_BOT_NAMES.filter((n) => !blocked.has(n));
    const pool = avail.length > 0 ? avail : EMPEROR_BOT_NAMES;
    return pool[Math.floor(Math.random() * pool.length)];
  }

  window.EMPEROR_BOT_NAMES = EMPEROR_BOT_NAMES;
  window.pickRandomBotName = pickRandomBotName;
})();
