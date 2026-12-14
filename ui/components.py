"""Small functions that build the HTML pieces of the page.

Every function returns an HTML string that app.py passes to st.html(). The styling for
all class names used here is in assets/styles.css (and assets/accessible.css).
Text that comes from the user or from OCR is always escaped with html.escape().
"""

from __future__ import annotations

import base64
import html
import math
from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"


def read_asset(name: str) -> str:
    """Read a file from assets/ (read every time, so CSS edits show up after a refresh)."""
    return (ASSETS_DIR / name).read_text(encoding="utf-8")


def data_url(data: bytes, mime: str) -> str:
    """Embed bytes directly in the page (e.g. an image) as a base64 data URL."""
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def format_time(seconds: float) -> str:
    """Format seconds as m:ss, e.g. 67 -> '1:07'."""
    seconds = max(0, int(seconds))
    return f"{seconds // 60}:{seconds % 60:02d}"


# Icons are empty <span>s; their shapes are drawn in CSS (assets/styles.css, "Icons").
# (st.html removes inline <svg> elements, so we cannot put SVG code here.)
def icon(name: str) -> str:
    return f'<span class="ui-icon i-{name}" aria-hidden="true"></span>'


# ---------------------------------------------------------------------------------------
# Hero
# ---------------------------------------------------------------------------------------

def hero_html(online: bool = False) -> str:
    """Title, one-line description (English + Arabic) and the animated sound-wave line.

    online=True is the online demo: the image goes to a server, so we do not promise
    that nothing leaves the device.

    The wave starts as a flat line of "light" on the left and grows into "sound" bars on
    the right: our concept "from light to sound". It is decorative, so aria-hidden.
    """
    bars = []
    count = 56
    for i in range(count):
        growth = (i / (count - 1)) ** 1.6  # 0 on the left -> 1 on the right
        height = 2 + 26 * growth * (0.55 + 0.45 * abs(math.sin(i * 1.7)))
        bars.append(
            f'<span style="--h:{height:.1f}px; --mix:{int(growth * 100)}%; '
            f'--delay:{(i % 9) * -0.17:.2f}s"></span>'
        )
    privacy = ("The same pipeline, running on a server." if online
               else "Nothing leaves your device.")
    return f"""
<header class="hero">
  <p class="eyebrow">{"Online demo" if online else "Offline"} &middot; English &amp; العربية</p>
  <h1 class="hero-title">Image to Speech</h1>
  <p class="hero-lede">Turn printed text in any photo into natural speech. {privacy}</p>
  <p class="hero-lede-ar" dir="rtl" lang="ar">حوّل النص المطبوع في الصور إلى كلام مسموع</p>
  <div class="hero-wave" aria-hidden="true">{''.join(bars)}</div>
</header>
"""


def section_label(text: str) -> str:
    """Small uppercase label above a section, e.g. 'RESULT'."""
    return f'<p class="section-label">{html.escape(text)}</p>'


# ---------------------------------------------------------------------------------------
# Input card
# ---------------------------------------------------------------------------------------

def preview_html(image_url: str, width: int, height: int, file_type: str, settings: str) -> str:
    """Small preview of the chosen image with its size and the current settings."""
    return f"""
<div class="preview">
  <img class="preview-img" src="{image_url}" alt="Preview of the selected image">
  <div class="preview-meta">
    <p class="preview-title">Ready to read</p>
    <p class="preview-detail">{width} &times; {height} px &middot; {html.escape(file_type)}</p>
    <p class="preview-settings">{html.escape(settings)}</p>
  </div>
</div>
"""


# ---------------------------------------------------------------------------------------
# Progress stepper (shown while converting)
# ---------------------------------------------------------------------------------------

def stepper_html(steps: list[tuple[str, str]], active: int) -> str:
    """Horizontal list of the pipeline steps; steps before `active` are done.

    steps: list of (short label, status sentence) pairs.
    """
    items = []
    for i, (label, _) in enumerate(steps):
        if i < active:
            state, marker, current = "done", icon("check"), ""
        elif i == active:
            state, marker, current = "active", str(i + 1), ' aria-current="step"'
        else:
            state, marker, current = "todo", str(i + 1), ""
        items.append(
            f'<li class="step {state}"{current}><span class="step-dot">{marker}</span>'
            f'<span class="step-label">{html.escape(label)}</span></li>'
        )
    status = steps[active][1] if active < len(steps) else "Done"
    return f"""
<div class="stepper">
  <ol class="steps" aria-label="Conversion progress">{''.join(items)}</ol>
  <p class="step-status" role="status">Step {min(active + 1, len(steps))} of {len(steps)}
     &middot; {html.escape(status)}</p>
</div>
"""


# ---------------------------------------------------------------------------------------
# Result: audio player and reading card
# ---------------------------------------------------------------------------------------

def player_html(token: str, wav: bytes, duration: float, voice: str,
                wave_dim_png: bytes, wave_lit_png: bytes) -> str:
    """Audio card: big play button, voice label, and a waveform that fills while playing.

    The behaviour (play/pause, progress, seeking) is in assets/player.js.
    """
    return f"""
<div class="player" data-player="{token}" data-duration="{duration:.2f}">
  <button type="button" class="play-btn" aria-label="Play speech">
    {icon("play")}{icon("pause")}
  </button>
  <div class="player-body">
    <div class="player-meta">
      <span class="player-title">Speech</span>
      <span class="voice-chip">{html.escape(voice)}</span>
      <span class="player-time"><span class="time-current">0:00</span> / {format_time(duration)}</span>
    </div>
    <div class="wave" role="slider" tabindex="0" aria-label="Playback position"
         aria-valuemin="0" aria-valuemax="{math.ceil(duration)}" aria-valuenow="0"
         aria-valuetext="0:00 of {format_time(duration)}">
      <img class="wave-dim" src="{data_url(wave_dim_png, 'image/png')}" alt="">
      <img class="wave-played" src="{data_url(wave_lit_png, 'image/png')}" alt="">
    </div>
  </div>
  <audio preload="auto" src="{data_url(wav, 'audio/wav')}"></audio>
</div>
<script>{read_asset("player.js")}</script>
"""


def autoplay_html(token: str) -> str:
    """Script that starts the player once (used in accessibility mode after converting)."""
    return f"""<script>
(function tryPlay(attempt) {{
  var audio = document.querySelector('[data-player="{token}"] audio');
  if (audio) {{ audio.play().catch(function () {{}}); }}
  else if (attempt < 40) {{ setTimeout(function () {{ tryPlay(attempt + 1); }}, 100); }}
}})(0);
</script>"""


def reading_card_html(token: str, text: str, script: str) -> str:
    """The extracted text in a clean reading card, with a Copy button (assets/copy.js)."""
    is_arabic = script == "ara"
    direction, lang = ("rtl", "ar") if is_arabic else ("ltr", "en")
    script_name = {"ara": "Arabic &middot; right-to-left", "eng": "English",
                   "unknown": "Unknown script"}.get(script, html.escape(script))
    text_id = f"ocr-text-{token}"
    paragraphs = "".join(f"<p>{html.escape(part)}</p>" for part in text.split("\n\n"))
    return f"""
<section class="card reading-card" aria-labelledby="{text_id}-title">
  <div class="card-head">
    <div>
      <h2 class="card-title" id="{text_id}-title">Extracted text</h2>
      <p class="card-sub">Detected script: {script_name}</p>
    </div>
    <button type="button" class="ghost-btn" data-copy="{text_id}" aria-label="Copy extracted text">
      {icon("copy")}<span class="copy-label">Copy text</span>
    </button>
  </div>
  <div class="reading-text{' is-rtl' if is_arabic else ''}" id="{text_id}" dir="{direction}"
       lang="{lang}">{paragraphs}</div>
  <span class="sr-only" aria-live="polite" data-copy-status></span>
</section>
<script>{read_asset("copy.js")}</script>
"""


def empty_result_html() -> str:
    return """
<section class="card empty-card" role="status">
  <h2 class="card-title">No text found</h2>
  <p class="card-sub">Try a sharper, larger or better-lit photo of printed text.
     Handwriting is not supported.</p>
</section>
"""


# ---------------------------------------------------------------------------------------
# How it works: image pipeline + histogram
# ---------------------------------------------------------------------------------------

def pipeline_html(token: str, stages: list[dict], aspect_ratio: float) -> str:
    """Row of equal-size stage thumbnails with arrows; clicking one enlarges it.

    stages: list of dicts with keys title, detail, alt, thumb (data URL), full (data URL).
    aspect_ratio: width / height of the image; every thumbnail box gets this shape so the
    five thumbnails are equal in size (limited so very tall or wide images still fit).
    The enlarged view uses the HTML "popover" feature, so it needs no JavaScript:
    click outside it or press Esc to close.
    """
    items = []
    for i, stage in enumerate(stages):
        pop_id = f"stage-{token}-{i}"
        title = html.escape(stage["title"])
        detail = html.escape(stage["detail"])
        alt = html.escape(stage["alt"])
        items.append(f"""
<li class="stage">
  <button type="button" class="stage-thumb" popovertarget="{pop_id}"
          aria-label="Enlarge stage {i + 1}: {title}" title="{detail}">
    <img src="{stage['thumb']}" alt="{alt}" loading="lazy">
  </button>
  <p class="stage-title"><span class="stage-num">{i + 1}</span>{title}</p>
  <p class="stage-detail">{detail}</p>
  <div class="lightbox" id="{pop_id}" popover>
    <img src="{stage['full']}" alt="{alt}">
    <div class="lightbox-bar">
      <p><strong>{i + 1}. {title}</strong> &middot; {detail}</p>
      <button type="button" class="ghost-btn" popovertarget="{pop_id}"
              popovertargetaction="hide">Close</button>
    </div>
  </div>
</li>""")
    ratio = min(2.4, max(0.75, aspect_ratio))
    return (f'<ol class="pipeline" style="--ratio:{ratio:.3f}" '
            f'aria-label="Image processing stages">{"".join(items)}</ol>')


def histogram_html(histogram_png: bytes, threshold: int | None) -> str:
    if threshold is None:
        explanation = "The image has only one grey level, so no threshold was needed."
        alt = "Grey-level histogram of the denoised image"
    else:
        explanation = (
            f"Otsu's method tried every grey level and chose <strong>t&nbsp;=&nbsp;{threshold}</strong>: "
            "the split that best separates the two groups of pixels (ink and paper). "
            "Pixels at or below t become black, the rest white."
        )
        alt = f"Grey-level histogram of the denoised image with the Otsu threshold at {threshold}"
    return f"""
<div class="otsu">
  <div class="otsu-text">
    <h3 class="otsu-title">Otsu threshold</h3>
    <p>{explanation}</p>
    <p class="otsu-note">Histogram of the denoised image (the input to Otsu), log scale.</p>
  </div>
  <img class="otsu-chart" src="{data_url(histogram_png, 'image/png')}" alt="{alt}">
</div>
"""


# ---------------------------------------------------------------------------------------
# Timings
# ---------------------------------------------------------------------------------------

def timings_html(timings: dict[str, float]) -> str:
    """One slim stacked bar: each segment's width is that stage's share of the total."""
    total = sum(timings.values()) or 1e-9
    shades = [100, 45, 75, 35, 90, 60]  # amber strength per segment; neighbours differ
    segments, legend, spoken = [], [], []
    for i, (stage, seconds) in enumerate(timings.items()):
        share = seconds / total * 100
        shade = shades[i % len(shades)]
        label = f"{html.escape(stage)}: {seconds:.2f} s ({share:.0f}%)"
        segments.append(
            # flex: <grow> 0 4px -> width proportional to the time, but at least 4px
            f'<span class="seg" style="flex:{seconds:.4f} 0 4px; --shade:{shade}%" '
            f'title="{label}"></span>'
        )
        legend.append(
            f'<li><i class="swatch" style="--shade:{shade}%"></i>{html.escape(stage)} '
            f'<b>{seconds:.2f} s</b></li>'
        )
        spoken.append(f"{stage} {seconds:.2f} seconds")
    summary = html.escape(", ".join(spoken) + f". Total {total:.2f} seconds.")
    return f"""
<div class="timing">
  <div class="timing-head">
    <h3 class="timing-title">Processing time</h3>
    <p class="timing-total">Total <b>{total:.2f} s</b></p>
  </div>
  <div class="timing-bar" role="img" aria-label="{summary}">{''.join(segments)}</div>
  <ul class="timing-legend" aria-hidden="true">{''.join(legend)}</ul>
</div>
"""
