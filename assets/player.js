// Custom audio player: a big play button and a waveform that fills with amber while the
// speech plays. Click (or use the arrow keys on) the waveform to jump to a position.
// Each player is set up only once (data-ready), even if this script runs again.
(function () {
  function formatTime(seconds) {
    seconds = Math.max(0, Math.floor(seconds || 0));
    return Math.floor(seconds / 60) + ":" + String(seconds % 60).padStart(2, "0");
  }

  document.querySelectorAll("[data-player]:not([data-ready])").forEach(function (player) {
    player.dataset.ready = "1";
    var audio = player.querySelector("audio");
    var button = player.querySelector(".play-btn");
    var wave = player.querySelector(".wave");
    var played = player.querySelector(".wave-played");
    var timeLabel = player.querySelector(".time-current");
    var frame = null;

    function duration() {
      return isFinite(audio.duration) && audio.duration > 0
        ? audio.duration
        : Number(player.dataset.duration) || 1;
    }

    // Show progress: reveal the amber waveform up to the current position.
    function showProgress() {
      var fraction = Math.min(1, audio.currentTime / duration());
      played.style.clipPath = "inset(0 " + (100 - fraction * 100).toFixed(2) + "% 0 0)";
      timeLabel.textContent = formatTime(audio.currentTime);
      wave.setAttribute("aria-valuenow", Math.round(audio.currentTime));
      wave.setAttribute("aria-valuetext",
        formatTime(audio.currentTime) + " of " + formatTime(duration()));
    }

    // While playing, update every animation frame so the fill moves smoothly.
    function loop() {
      showProgress();
      frame = audio.paused ? null : requestAnimationFrame(loop);
    }

    function setPlaying(isPlaying) {
      player.classList.toggle("is-playing", isPlaying);
      button.setAttribute("aria-label", isPlaying ? "Pause speech" : "Play speech");
      if (isPlaying && !frame) { frame = requestAnimationFrame(loop); }
    }

    function seekTo(seconds) {
      audio.currentTime = Math.max(0, Math.min(duration(), seconds));
      showProgress();
    }

    button.addEventListener("click", function () {
      if (audio.paused) { audio.play(); } else { audio.pause(); }
    });
    audio.addEventListener("play", function () { setPlaying(true); });
    audio.addEventListener("pause", function () { setPlaying(false); });
    audio.addEventListener("ended", function () { setPlaying(false); showProgress(); });
    audio.addEventListener("timeupdate", showProgress);

    wave.addEventListener("click", function (event) {
      var box = wave.getBoundingClientRect();
      seekTo(((event.clientX - box.left) / box.width) * duration());
    });
    wave.addEventListener("keydown", function (event) {
      var keys = {
        ArrowRight: audio.currentTime + 5, ArrowUp: audio.currentTime + 5,
        ArrowLeft: audio.currentTime - 5, ArrowDown: audio.currentTime - 5,
        Home: 0, End: duration()
      };
      if (event.key in keys) { event.preventDefault(); seekTo(keys[event.key]); }
      if (event.key === " " || event.key === "Enter") { event.preventDefault(); button.click(); }
    });
  });
})();
