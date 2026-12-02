"""AppTest harness: same wiring as app/streamlit_app.py, but renders the page named in session_state['_page'] directly and records navigation
requests in session_state['_went'] (AppTest cannot follow st.switch_page between callable pages)."""
import importlib
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "app")]
import streamlit as st
from ui import navigation, state, theme
S = st.session_state
navigation.go = lambda key: S.__setitem__("_went", key)
theme.inject_css()
state.bootstrap()
pages = navigation.build_pages()
st.navigation(pages, position="hidden")
navigation.render_sidebar()
navigation.consume_goto()
mod = {k: m for k, _, _, m, _ in navigation.PAGE_DEFS}[S.get("_page", "dashboard")]
importlib.import_module(f"pages.{mod}").render()
