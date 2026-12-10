"""
Shared full-page Slideshow Player component for Streamlit modules.
Supports 1, 2, 3, and 4 FPS playback, Pause/Play, Prev/Next, and Close (X).
"""

import json
import os
from typing import Dict, List

import streamlit as st
import streamlit.components.v1 as components

from modules.image_cache import get_cached_thumbnail_b64


def render_slideshow_button_and_player(
    frame_items: List[Dict],
    state_key: str,
    title: str = "Slideshow Player",
    button_label: str = "▶ Play Slideshow",
) -> None:
    """
    Renders a Play button; when active, displays a full-page slideshow player
    with 1-4 FPS selector at the top and an X button to close.

    Each item in `frame_items` should have:
      - `img_path`: str
      - `label`: str (optional, defaults to filename)
    """
    play_key = f"slideshow_open_{state_key}"
    if play_key not in st.session_state:
        st.session_state[play_key] = False

    n_frames = len(frame_items)
    if st.button(f"{button_label} ({n_frames})", key=f"btn_play_{state_key}", disabled=(n_frames == 0)):
        st.session_state[play_key] = True
        st.rerun()

    if not st.session_state[play_key] or n_frames == 0:
        return

    # Top bar: Title + FPS selector + Close (X) button
    st.markdown("---")
    top_l, top_fps, top_x = st.columns([3, 1.5, 0.7])
    with top_fps:
        fps = st.selectbox("Speed (FPS)", [0.5, 1, 2, 3, 4], index=1, format_func=lambda x: f"{x} FPS", key=f"fps_{state_key}")
    total_est_sec = n_frames / max(0.1, float(fps))
    est_m, est_s = divmod(int(round(total_est_sec)), 60)
    with top_l:
        st.markdown(f"### {title} ({n_frames} frames · {est_m:02d}:{est_s:02d} @ {fps} FPS)")
    with top_x:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        if st.button("✕", key=f"btn_close_{state_key}", use_container_width=True, help="Close Slideshow"):
            st.session_state[play_key] = False
            st.rerun()

    # Encode frames as base64 data URIs for smooth client-side FPS playback
    slides = []
    for idx, item in enumerate(frame_items):
        path = item.get("img_path", "")
        if not path or not os.path.isfile(path):
            continue
        b64 = get_cached_thumbnail_b64(path, max_dim=None)
        if not b64:
            continue
        if not b64.startswith("data:"):
            b64 = f"data:image/jpeg;base64,{b64}"
        slides.append({
            "src": b64,
            "label": item.get("label") or os.path.basename(path),
            "idx": idx + 1,
        })

    if not slides:
        st.warning("No readable images to play.")
        return

    slides_json = json.dumps(slides)
    fps_val = float(fps)
    interval_ms = int(round(1000.0 / max(0.1, fps_val)))

    components.html(
        f"""
        <div id="ss-wrap" style="background:#0e1117;border:1px solid #2b2f36;border-radius:10px;padding:12px;color:#fff;font-family:sans-serif;">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;flex-wrap:wrap;gap:8px;">
            <div>
              <div id="ss-caption" style="font-size:14px;font-weight:600;color:#e5e7eb;"></div>
              <div style="font-size:11px;color:#9ca3af;margin-top:2px;">Shortcuts: Space = Play/Pause &nbsp;|&nbsp; &larr; / &rarr; = Prev / Next &nbsp;|&nbsp; Esc = Close</div>
            </div>
            <div style="display:flex;gap:8px;">
              <button onclick="prevSlide()" style="padding:6px 14px;border-radius:6px;border:1px solid #444;background:#1f2937;color:#fff;cursor:pointer;">◀ Prev</button>
              <button id="ss-toggle" onclick="togglePlay()" style="padding:6px 14px;border-radius:6px;border:1px solid #10b981;background:#10b981;color:#fff;font-weight:600;cursor:pointer;">⏸ Pause</button>
              <button onclick="nextSlide()" style="padding:6px 14px;border-radius:6px;border:1px solid #444;background:#1f2937;color:#fff;cursor:pointer;">Next ▶</button>
            </div>
          </div>
          <div style="text-align:center;background:#000;border-radius:8px;overflow:hidden;">
            <img id="ss-img" style="max-width:100%;max-height:72vh;object-fit:contain;display:inline-block;" />
          </div>
        </div>
        <script>
          const slides = {slides_json};
          let cur = 0;
          let playing = true;
          const fpsVal = {fps_val};
          const intervalMs = {interval_ms};
          let timer = null;

          function fmtTime(sec) {{
            const s = Math.max(0, Math.round(sec));
            const m = Math.floor(s / 60);
            const r = s % 60;
            return `${{String(m).padStart(2, '0')}}:${{String(r).padStart(2, '0')}}`;
          }}
          function render() {{
            if (!slides.length) return;
            const s = slides[cur];
            const curSec = (cur + 1) / fpsVal;
            const totSec = slides.length / fpsVal;
            document.getElementById('ss-img').src = s.src;
            document.getElementById('ss-caption').innerText =
              `Frame ${{s.idx}} / ${{slides.length}}  —  ${{s.label}}  |  ⏱ ${{fmtTime(curSec)}} / ${{fmtTime(totSec)}} (${{fpsVal}} FPS)`;
          }}
          function nextSlide() {{
            cur = (cur + 1) % slides.length;
            render();
            if (playing) startTimer();
          }}
          function prevSlide() {{
            cur = (cur - 1 + slides.length) % slides.length;
            render();
            if (playing) startTimer();
          }}
          function startTimer() {{
            if (timer) clearInterval(timer);
            timer = setInterval(() => {{ if (playing) nextSlide(); }}, intervalMs);
          }}
          function togglePlay() {{
            playing = !playing;
            const btn = document.getElementById('ss-toggle');
            btn.innerText = playing ? '⏸ Pause' : '▶ Play';
            btn.style.background = playing ? '#10b981' : '#3b82f6';
            btn.style.borderColor = playing ? '#10b981' : '#3b82f6';
            if (playing) startTimer();
          }}
          function closeSlideshow() {{
            try {{
              const btns = window.parent.document.querySelectorAll('button');
              for (const b of btns) {{
                if (b.innerText && b.innerText.trim() === '✕') {{
                  b.click();
                  break;
                }}
              }}
            }} catch (err) {{}}
          }}
          function handleKey(e) {{
            if (!document.getElementById('ss-img')) {{
              cleanupKeys();
              return;
            }}
            const tag = (e.target && e.target.tagName) ? e.target.tagName.toUpperCase() : '';
            if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || (e.target && e.target.isContentEditable)) return;
            if (e.code === 'Space' || e.key === ' ') {{
              e.preventDefault();
              e.stopPropagation();
              togglePlay();
            }} else if (e.key === 'ArrowRight') {{
              e.preventDefault();
              e.stopPropagation();
              nextSlide();
            }} else if (e.key === 'ArrowLeft') {{
              e.preventDefault();
              e.stopPropagation();
              prevSlide();
            }} else if (e.key === 'Escape') {{
              e.preventDefault();
              e.stopPropagation();
              closeSlideshow();
            }}
          }}
          function cleanupKeys() {{
            window.removeEventListener('keydown', handleKey, true);
            try {{
              if (window.parent && window.parent._ssKeyHandler) {{
                window.parent.document.removeEventListener('keydown', window.parent._ssKeyHandler, true);
                window.parent._ssKeyHandler = null;
              }}
            }} catch (err) {{}}
          }}
          cleanupKeys();
          window.addEventListener('keydown', handleKey, true);
          try {{
            window.parent._ssKeyHandler = handleKey;
            window.parent.document.addEventListener('keydown', handleKey, true);
          }} catch (err) {{}}
          window.addEventListener('beforeunload', cleanupKeys);
          render();
          startTimer();
        </script>
        """,
        height=680,
    )
    st.markdown("---")

