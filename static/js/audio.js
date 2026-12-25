/* Sound effect manager matching Java ClientView.loadAllSoundEffects */
(function () {
  const clips = {};
  const NAMES = ["deal", "play", "drop", "alarm2"];
  let muted = false;

  for (const name of NAMES) {
    const audio = new Audio(`/static/assets/Sounds/${name}.wav`);
    audio.preload = "auto";
    clips[name] = audio;
  }

  window.DH_AUDIO = {
    play(name) {
      if (muted || !clips[name]) return;
      try {
        const a = clips[name];
        a.currentTime = 0;
        const p = a.play();
        if (p && typeof p.catch === "function") p.catch(() => {});
      } catch (_) {}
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
