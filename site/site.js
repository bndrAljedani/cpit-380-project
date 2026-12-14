// Builds the demo section of index.html from window.DEMOS (site/demo.js, written by
// scripts/build_site.py): one tab per sample image, and a panel with the input, the
// speech player, the extracted text, every preprocessing stage, the Otsu histogram and
// the timings. The player markup matches the app, so assets/player.js drives it.
(function () {
  var demos = window.DEMOS || [];
  var tabsBox = document.getElementById("demo-tabs");
  var panelsBox = document.getElementById("demo-panels");

  // Small helper: create an element with attributes and children.
  function el(tag, attrs, children) {
    var node = document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (key) {
      if (key === "text") { node.textContent = attrs[key]; }
      else if (key === "html") { node.innerHTML = attrs[key]; }  // only for our own markup
      else { node.setAttribute(key, attrs[key]); }
    });
    (children || []).forEach(function (child) { if (child) { node.appendChild(child); } });
    return node;
  }

  function formatTime(seconds) {
    seconds = Math.max(0, Math.round(seconds));
    return Math.floor(seconds / 60) + ":" + String(seconds % 60).padStart(2, "0");
  }

  // Same structure and class names as player_html() in ui/components.py.
  function player(demo) {
    var icons =
      '<svg class="i-play" viewBox="0 0 24 24" aria-hidden="true"><path d="M7 4.5v15l13-7.5z"/></svg>' +
      '<svg class="i-pause" viewBox="0 0 24 24" aria-hidden="true"><path d="M6 4h4v16H6zM14 4h4v16h-4z"/></svg>';
    var wave = el("div", {
      "class": "wave", role: "slider", tabindex: "0", "aria-label": "Playback position",
      "aria-valuemin": "0", "aria-valuemax": String(Math.ceil(demo.duration)),
      "aria-valuenow": "0", "aria-valuetext": "0:00 of " + formatTime(demo.duration)
    }, [
      el("img", { "class": "wave-dim", src: demo.waveDim, alt: "" }),
      el("img", { "class": "wave-played", src: demo.waveLit, alt: "" })
    ]);
    var meta = el("div", { "class": "player-meta" }, [
      el("span", { "class": "player-title", text: "Speech" }),
      el("span", { "class": "voice-chip", text: demo.voice }),
      el("span", { "class": "player-time", html:
        '<span class="time-current">0:00</span> / ' + formatTime(demo.duration) })
    ]);
    return el("div", { "class": "player", "data-player": demo.id, "data-duration": String(demo.duration) }, [
      el("button", { type: "button", "class": "play-btn", "aria-label": "Play speech", html: icons }),
      el("div", { "class": "player-body" }, [meta, wave]),
      el("audio", { preload: "metadata", src: demo.audio })
    ]);
  }

  // Extracted text: one paragraph per block, right-to-left for Arabic.
  function readingText(demo) {
    var arabic = demo.script === "ara";
    var box = el("div", { "class": "reading", dir: arabic ? "rtl" : "ltr", lang: arabic ? "ar" : "en" });
    demo.text.split(/\n\s*\n/).forEach(function (para) {
      box.appendChild(el("p", { text: para.replace(/\s+/g, " ").trim() }));
    });
    return box;
  }

  // The five image stages, each one links to the full-size picture.
  function stages(demo) {
    var list = el("ol", { "class": "stages-strip" });
    demo.stages.forEach(function (stage, i) {
      list.appendChild(el("li", {}, [
        el("a", { href: stage.src, target: "_blank", rel: "noopener",
                  "aria-label": stage.title + " stage, open full size" }, [
          el("img", { src: stage.src, alt: stage.title + " stage of the " + demo.id + " sample" })
        ]),
        el("p", { "class": "stage-title", html: '<span class="n">' + (i + 1) + "</span> " }),
        el("p", { "class": "stage-detail", text: stage.detail })
      ]));
      list.lastChild.querySelector(".stage-title").appendChild(document.createTextNode(stage.title));
    });
    return list;
  }

  // Stacked bar: each stage's width is its share of the total time (as in the app).
  function timings(demo) {
    var names = Object.keys(demo.timings);
    var total = names.reduce(function (sum, n) { return sum + demo.timings[n]; }, 0) || 1e-9;
    var shades = [100, 45, 75, 35, 90, 60];
    var bar = el("div", { "class": "timing-bar", role: "img", "aria-label": names.map(function (n) {
      return n + " " + demo.timings[n].toFixed(2) + " seconds";
    }).join(", ") + ". Total " + total.toFixed(2) + " seconds." });
    var legend = el("ul", { "class": "timing-legend", "aria-hidden": "true" });
    names.forEach(function (n, i) {
      var seconds = demo.timings[n];
      var seg = el("span", { "class": "seg", title: n + ": " + seconds.toFixed(2) + " s" });
      seg.style.flex = seconds + " 0 4px";
      seg.style.setProperty("--shade", shades[i % shades.length] + "%");
      bar.appendChild(seg);
      var item = el("li", { html: '<i class="swatch"></i>' });
      item.firstChild.style.setProperty("--shade", shades[i % shades.length] + "%");
      item.appendChild(document.createTextNode(n + " "));
      item.appendChild(el("b", { text: seconds.toFixed(2) + " s" }));
      legend.appendChild(item);
    });
    return el("div", { "class": "timing" }, [
      el("div", { "class": "timing-head" }, [
        el("h4", { text: "Processing time" }),
        el("p", { html: "Total <b>" + total.toFixed(2) + " s</b>" })
      ]),
      bar, legend
    ]);
  }

  function panel(demo, index) {
    var input = el("figure", { "class": "demo-input" }, [
      el("span", { "class": "mini-label", text: "Input image" }),
      el("img", { src: demo.image, alt: "Sample input: " + demo.title + ", " + demo.note.toLowerCase() }),
      el("figcaption", { text: demo.note + " · " + demo.size })
    ]);
    var output = el("div", { "class": "demo-output card" }, [
      player(demo),
      el("span", { "class": "mini-label", text: "Extracted text" }),
      readingText(demo)
    ]);
    var otsu = el("div", { "class": "otsu" }, [
      el("div", {}, [
        el("h4", { text: "Otsu threshold" }),
        el("p", { html: "Otsu's method tried every grey level and chose " +
          '<b class="accent">t = ' + demo.threshold + "</b>: the split that best separates " +
          "ink from paper. Pixels at or below t become black, the rest white." })
      ]),
      el("img", { src: demo.histogram,
        alt: "Grey-level histogram of the denoised image with the Otsu threshold at " + demo.threshold })
    ]);
    return el("section", {
      "class": "demo-panel", id: "panel-" + demo.id, role: "tabpanel",
      "aria-labelledby": "tab-" + demo.id, tabindex: "0"
    }, [
      el("div", { "class": "demo-io" }, [input, el("span", { "class": "io-arrow", "aria-hidden": "true", text: "→" }), output]),
      el("h3", { "class": "sub", text: "Inside the pipeline" }),
      stages(demo),
      otsu,
      timings(demo)
    ]);
  }

  // Build the tabs and panels.
  demos.forEach(function (demo, i) {
    var tab = el("button", {
      type: "button", role: "tab", id: "tab-" + demo.id, "aria-controls": "panel-" + demo.id,
      "aria-selected": i === 0 ? "true" : "false", tabindex: i === 0 ? "0" : "-1", text: demo.title
    });
    tabsBox.appendChild(tab);
    var p = panel(demo, i);
    if (i) { p.hidden = true; } else { p.removeAttribute("hidden"); }
    panelsBox.appendChild(p);
  });

  function select(index) {
    var tabs = tabsBox.querySelectorAll("[role=tab]");
    tabs.forEach(function (tab, i) {
      var on = i === index;
      tab.setAttribute("aria-selected", on ? "true" : "false");
      tab.tabIndex = on ? 0 : -1;
      document.getElementById(tab.getAttribute("aria-controls")).hidden = !on;
    });
    // Stop any audio that is still playing in a hidden panel.
    panelsBox.querySelectorAll("audio").forEach(function (audio) { audio.pause(); });
    tabs[index].focus();
  }

  tabsBox.addEventListener("click", function (event) {
    var tab = event.target.closest("[role=tab]");
    if (tab) { select(Array.prototype.indexOf.call(tabsBox.children, tab)); }
  });
  // Arrow keys move between tabs (standard tab-list keyboard behaviour).
  tabsBox.addEventListener("keydown", function (event) {
    var count = tabsBox.children.length;
    var current = Array.prototype.indexOf.call(tabsBox.children, document.activeElement);
    var next = { ArrowRight: current + 1, ArrowLeft: current - 1, Home: 0, End: count - 1 }[event.key];
    if (next !== undefined) { event.preventDefault(); select((next + count) % count); }
  });

  // Now that the players exist, load the app's own player script to bring them to life.
  document.body.appendChild(el("script", { src: "assets/player.js" }));

  // Copy button for the install commands (copies the commands without the # comments).
  document.querySelectorAll(".copy-btn").forEach(function (button) {
    button.addEventListener("click", function () {
      var code = button.parentNode.querySelector("pre").innerText;
      var commands = code.split("\n").filter(function (line) {
        return line.trim() && line.trim().charAt(0) !== "#";
      }).join("\n");
      navigator.clipboard.writeText(commands).then(function () {
        button.textContent = "Copied";
        setTimeout(function () { button.textContent = "Copy"; }, 2000);
      });
    });
  });
})();
