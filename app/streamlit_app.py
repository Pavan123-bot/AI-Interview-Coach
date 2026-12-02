"""AI Interview Coach - entry point.   Run:  streamlit run app/streamlit_app.py

Only wiring lives here: page config, the single theme, navigation and the shared sidebar.  Pages are in app/pages/, UI helpers in app/ui/,
all ML / RAG / scoring logic in the coach/ package."""
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(APP_DIR.parent), str(APP_DIR)]

import streamlit as st

st.set_page_config(page_title="AI Interview Coach", page_icon="🎯", layout="wide", initial_sidebar_state="expanded")

from coach.logging_setup import setup_logging  # noqa: E402
from ui import navigation, state, theme  # noqa: E402

setup_logging()
theme.inject_css()
try:
    state.bootstrap()
except Exception as e:                                   # missing models that could not be rebuilt
    state.log.exception("startup failed")
    st.error(str(e) if isinstance(e, state.ValidationError) else "The app could not start. Please check the terminal log and run `python scripts/train_all.py`.", icon="⚠️")
    st.stop()
pages = navigation.build_pages()
current = st.navigation(pages, position="hidden")
navigation.render_sidebar()
navigation.consume_goto()
current.run()
