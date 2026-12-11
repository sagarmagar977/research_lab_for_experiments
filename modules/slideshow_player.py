"""
Shared full-page Slideshow Player component for Streamlit modules.
Supports 0.5, 1, 2, 3, and 4 FPS playback, Pause/Play, Prev/Next, Close (X),
keyboard shortcuts (Space, Left/Right, S, Esc), and optional Mark/Select toggling.
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
import threading
from typing import Callable, Dict, List, Optional, Set
from urllib.parse import parse_qs, quote, unquote, urlparse

import streamlit as st
import streamlit.components.v1 as components

_COMPONENT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "slideshow_component")
_slideshow_comp = components.declare_component("slideshow_player_comp", path=_COMPONENT_DIR)

_VALID_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
_MIME_MAP = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".bmp": "image/bmp",
    ".webp": "image/webp",
}


@st.cache_resource
def _get_slideshow_image_server_port() -> int:
    """Start a lightweight loopback HTTP image server so slides don't re-send 100MB base64 over WebSocket."""
    sessions_root = os.path.realpath("sessions")

    class _FrameHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path != "/frame":
                self.send_error(404)
                return
            qs = parse_qs(parsed.query)
            rel_or_abs = unquote((qs.get("p") or [""])[0])
            real_p = os.path.realpath(rel_or_abs)
            if not (real_p.startswith(sessions_root + os.sep) and real_p.lower().endswith(_VALID_EXTS) and os.path.isfile(real_p)):
                self.send_error(403)
                return
            try:
                with open(real_p, "rb") as f:
                    data = f.read()
                ext = os.path.splitext(real_p)[1].lower()
                self.send_response(200)
                self.send_header("Content-Type", _MIME_MAP.get(ext, "image/jpeg"))
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "public, max-age=3600")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(data)
            except Exception:
                self.send_error(500)

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _FrameHandler)
    server.daemon_threads = True
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return port


def render_slideshow_button_and_player(
    frame_items: List[Dict],
    state_key: str,
    title: str = "Slideshow Player",
    button_label: str = "▶ Play Slideshow",
    allow_select: bool = False,
    selected_filenames: Optional[Set[str]] = None,
    on_toggle: Optional[Callable[[str], None]] = None,
    select_label: str = "Mark",
    selected_label: str = "✓ Selected",
    badge_text: str = "✓ SELECTED",
    mutually_exclusive_keys: Optional[List[str]] = None,
    render_button: bool = True,
) -> None:
    """
    Renders a Play button (if `render_button=True`); when active, displays a full-page
    slideshow player with 0.5-4 FPS selector, estimated duration, keyboard shortcuts,
    optional Mark/Selected button (`allow_select=True`), and an X button to close.

    Each item in `frame_items` should have:
      - `img_path`: str
      - `label`: str (optional, defaults to filename)
      - `filename`: str (optional, defaults to basename of `img_path`)
    """
    play_key = f"slideshow_open_{state_key}"
    cur_key = f"slideshow_cur_{state_key}"
    playing_key = f"slideshow_playing_{state_key}"
    nonce_key = f"slideshow_nonce_{state_key}"

    if play_key not in st.session_state:
        st.session_state[play_key] = False

    n_frames = len(frame_items)
    if render_button:
        if st.button(f"{button_label} ({n_frames})", key=f"btn_play_{state_key}", disabled=(n_frames == 0)):
            if mutually_exclusive_keys:
                for other_k in mutually_exclusive_keys:
                    st.session_state[f"slideshow_open_{other_k}"] = False
            st.session_state[play_key] = True
            st.session_state[cur_key] = 0
            st.session_state[playing_key] = False
            st.rerun()

    if not st.session_state.get(play_key, False) or n_frames == 0:
        return

    # Top bar: Title + FPS selector + Close (X) button
    st.markdown("---")
    top_l, top_fps, top_x = st.columns([3, 1.5, 0.7])
    with top_fps:
        fps = st.selectbox(
            "Speed (FPS)",
            [0.5, 1, 2, 3, 4],
            index=1,
            format_func=lambda x: f"{x} FPS",
            key=f"fps_{state_key}",
        )
    fps_val = float(fps)
    total_est_sec = n_frames / max(0.1, fps_val)
    est_m, est_s = divmod(int(round(total_est_sec)), 60)
    with top_l:
        sel_suffix = f" · {len(selected_filenames)} selected" if (allow_select and selected_filenames is not None) else ""
        st.markdown(f"### {title} ({n_frames} frames · {est_m:02d}:{est_s:02d} @ {fps} FPS{sel_suffix})")
    with top_x:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        if st.button("✕", key=f"btn_close_{state_key}", use_container_width=True, help="Close Slideshow"):
            st.session_state[play_key] = False
            st.rerun()

    port = _get_slideshow_image_server_port()
    slides = []
    for idx, item in enumerate(frame_items):
        path = item.get("img_path", "")
        if not path or not os.path.isfile(path):
            continue
        fname = item.get("filename") or os.path.basename(path)
        slides.append({
            "src": f"http://127.0.0.1:{port}/frame?p={quote(path)}",
            "label": item.get("label") or fname,
            "filename": fname,
            "idx": idx + 1,
        })

    if not slides:
        st.warning("No readable images to play.")
        return

    selected_map = {fn: True for fn in (selected_filenames or set())}
    interval_ms = int(round(1000.0 / max(0.1, fps_val)))

    comp_val = _slideshow_comp(
        slides=slides,
        selected_map=selected_map,
        allow_select=bool(allow_select),
        select_label=select_label,
        selected_label=selected_label,
        badge_text=badge_text,
        fps_val=fps_val,
        interval_ms=interval_ms,
        initial_idx=int(st.session_state.get(cur_key, 0)),
        initial_playing=bool(st.session_state.get(playing_key, False)),
        key=f"ss_comp_{state_key}",
    )

    if isinstance(comp_val, dict) and comp_val.get("nonce") is not None:
        if comp_val.get("nonce") != st.session_state.get(nonce_key):
            st.session_state[nonce_key] = comp_val.get("nonce")
            st.session_state[cur_key] = int(comp_val.get("cur", 0))
            st.session_state[playing_key] = bool(comp_val.get("playing", True))
            fname = comp_val.get("filename")
            if fname and on_toggle is not None:
                on_toggle(fname)
                st.rerun()

    st.markdown("---")
