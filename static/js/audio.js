/* Sound effects. They are decoded once and played through Web Audio: starting an <audio> element for every card can
   make some browsers, Safari above all, ignore clicks for a moment. */
(function () {
  const NAMES = ["deal", "play", "drop", "alarm2"];
  const Context = window.AudioContext || window.webkitAudioContext;
  const sounds = {};
  let context = null;
  let muted = false;

  function load() {
    context = new Context();
    for (const name of NAMES) {
      fetch(`/static/assets/Sounds/${name}.wav`)
        .then((r) => r.arrayBuffer())
        .then((data) => new Promise((done, fail) => context.decodeAudioData(data, done, fail)))
        .then((sound) => { sounds[name] = sound; })
        .catch(() => {}); // the game goes on without this sound
    }
  }

  // Browsers allow sound only after the page has been clicked or a key was pressed.
  function wake() {
    if (!Context) return;
    if (!context) load();
    if (context.state !== "running") context.resume().catch(() => {});
  }
  for (const kind of ["pointerdown", "touchend", "keydown"]) {
    window.addEventListener(kind, wake, { capture: true, passive: true });
  }

  window.DH_AUDIO = {
    play(name) {
      if (muted || !sounds[name] || context.state !== "running") return;
      const source = context.createBufferSource();
      source.buffer = sounds[name];
      source.connect(context.destination);
      source.start();
    },
    isMuted() {
      return muted;
    },
    toggleMute() {
      muted = !muted;
      return muted;
    },
  };
})();
