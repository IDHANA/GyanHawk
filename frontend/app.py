"""Minimal, production-grade Streamlit UI for the Telugu-English-Tenglish Study Assistant."""

from __future__ import annotations

import base64
import html
import os
import re
import sys
import uuid
from pathlib import Path
from typing import Any

import requests
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
EAGLE_LOGO_PATH = Path(__file__).resolve().parent / "assets" / "eagle_sketch.png"

THEMES: dict[str, dict[str, str]] = {
    "light": {
        "label": "Light",
        "bg": "#FAFAFC",
        "sidebar_bg": "#FFFFFF",
        "surface": "#FFFFFF",
        "surface_alt": "#F1F5F9",
        "border": "#EAECEF",
        "text": "#0F172A",
        "muted": "#64748B",
        "subtle": "#94A3B8",
        "accent": "#4F46E5",
        "accent_2": "#6366F1",
        "user_bubble": "#F1F5F9",
        "math_bg": "#F8FAFC",
        "wm_opacity": "0.14",
    },
    "dark": {
        "label": "Dark",
        "bg": "#0B1120",
        "sidebar_bg": "#0F172A",
        "surface": "#131C31",
        "surface_alt": "#1E293B",
        "border": "#24324A",
        "text": "#F1F5F9",
        "muted": "#94A3B8",
        "subtle": "#64748B",
        "accent": "#818CF8",
        "accent_2": "#6366F1",
        "user_bubble": "#1E293B",
        "math_bg": "#0F172A",
        "wm_opacity": "0.16",
    },
    "sunset": {
        "label": "Eagle Sunset",
        "bg": "#FFFBF5",
        "sidebar_bg": "#FFFFFF",
        "surface": "#FFFFFF",
        "surface_alt": "#FEF3C7",
        "border": "#F3E5D0",
        "text": "#1C1917",
        "muted": "#78716C",
        "subtle": "#A8A29E",
        "accent": "#D97706",
        "accent_2": "#B45309",
        "user_bubble": "#FEF3C7",
        "math_bg": "#FFFBEB",
        "wm_opacity": "0.15",
    },
    "ocean": {
        "label": "Ocean",
        "bg": "#F2F8FD",
        "sidebar_bg": "#FFFFFF",
        "surface": "#FFFFFF",
        "surface_alt": "#E0F2FE",
        "border": "#DCE9F5",
        "text": "#0F172A",
        "muted": "#475569",
        "subtle": "#94A3B8",
        "accent": "#0284C7",
        "accent_2": "#0369A1",
        "user_bubble": "#E0F2FE",
        "math_bg": "#F0F9FF",
        "wm_opacity": "0.14",
    },
}

LANGUAGE_OPTIONS = {
    "auto": "Auto",
    "english": "English",
    "telugu": "తెలుగు",
    "tenglish": "Tenglish",
}

LANGUAGE_LABELS = {
    "english": "English",
    "telugu": "తెలుగు",
    "tenglish": "Tenglish",
    "mixed": "Mixed",
    "auto": "Auto",
}

st.set_page_config(
    page_title="GyanHawk",
    page_icon="🦅",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# Clean, Minimal Design System (Notion / Claude inspired, 100% Streamlit)
# =============================================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Noto+Sans+Telugu:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    :root {
        --bg: #FAFAFC;
        --surface: #FFFFFF;
        --border: #EAECEF;
        --border-strong: #D6DAE3;
        --text: #0F172A;
        --muted: #64748B;
        --subtle: #94A3B8;
        --accent: #4F46E5;
        --accent-soft: #EEF2FF;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', 'Noto Sans Telugu', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Clean centered reading column */
    .block-container {
        padding-top: 1rem !important;
        padding-bottom: 2.2rem !important;
        max-width: 900px;
    }

    /* Minimal Streamlit chrome */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    header[data-testid="stHeader"] {
        background: transparent;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid var(--border);
    }
    section[data-testid="stSidebar"] > div {
        padding-top: 1.1rem;
    }

    .brand {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 1rem;
    }
    .brand-left {
        display: flex;
        align-items: center;
        gap: 0.55rem;
    }
    .brand-mark {
        width: 30px;
        height: 30px;
        border-radius: 8px;
        background: linear-gradient(135deg, #4F46E5 0%, #6366F1 100%);
        color: #FFFFFF;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.95rem;
    }
    .brand-title {
        font-size: 0.96rem;
        font-weight: 700;
        color: var(--text);
        letter-spacing: -0.01em;
    }
    .status-chip {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        font-size: 0.72rem;
        font-weight: 500;
        color: var(--muted);
        background: #F8FAFC;
        border: 1px solid var(--border);
        border-radius: 999px;
        padding: 0.16rem 0.52rem;
    }
    .dot {
        width: 6px;
        height: 6px;
        border-radius: 999px;
        display: inline-block;
    }
    .dot-ok { background: #10B981; }
    .dot-warn { background: #F59E0B; }
    .dot-err { background: #EF4444; }

    .section-cap {
        font-size: 0.69rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--subtle);
        margin: 0.85rem 0 0.4rem 0;
    }

    .doc-item {
        padding: 0.42rem 0.58rem;
        border-radius: 8px;
        border: 1px solid var(--border);
        background: #FAFAFC;
        margin-bottom: 0.3rem;
    }
    .doc-item-name {
        font-size: 0.81rem;
        font-weight: 500;
        color: var(--text);
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .doc-item-sub {
        font-size: 0.7rem;
        color: var(--subtle);
    }

    .sidebar-foot {
        font-size: 0.71rem;
        color: var(--subtle);
        line-height: 1.4;
        margin-top: 0.75rem;
    }

    /* Compact Page Header */
    .top-header {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-bottom: 0.75rem;
    }
    .top-title {
        font-size: 1.38rem;
        font-weight: 700;
        color: var(--text);
        letter-spacing: -0.025em;
        margin: 0;
    }
    .top-sub {
        font-size: 0.84rem;
        color: var(--muted);
        margin: 0;
    }

    /* Tabs polish */
    button[data-baseweb="tab"] {
        font-size: 0.86rem !important;
        font-weight: 500 !important;
        padding: 0.45rem 0.1rem !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        font-weight: 600 !important;
    }

    /* Chat messages */
    [data-testid="stChatMessage"] {
        background: transparent;
        border: none;
        padding: 0.65rem 0.25rem !important;
        margin-bottom: 0.35rem;
        gap: 0.75rem;
    }
    /* User message bubble */
    div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"]) {
        background: #F1F5F9;
        border-radius: 14px;
        padding: 0.75rem 1rem !important;
        margin-bottom: 0.6rem;
    }
    /* Assistant message card */
    div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarAssistant"]) {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 0.95rem 1.15rem !important;
        margin-bottom: 0.8rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }

    /* Clean textbook display equations (KaTeX) */
    .katex-display {
        background: #F8FAFC;
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 0.75rem 1rem !important;
        margin: 0.75rem 0 !important;
        overflow-x: auto;
    }

    /* Subtle response footer */
    .ans-meta {
        font-size: 0.72rem;
        color: var(--subtle);
        margin-top: 0.45rem;
    }
    .ans-followup {
        font-size: 0.76rem;
        color: var(--muted);
        margin-bottom: 0.35rem;
    }

    /* Smooth animated skeleton while generating */
    @keyframes shimmer {
        0% { background-position: -400px 0; }
        100% { background-position: 400px 0; }
    }
    .thinking-wrap {
        padding: 0.25rem 0;
    }
    .thinking-label {
        font-size: 0.82rem;
        font-weight: 500;
        color: var(--muted);
        margin-bottom: 0.55rem;
        display: flex;
        align-items: center;
        gap: 0.45rem;
    }
    @keyframes pulseDot {
        0%, 100% { opacity: 0.3; transform: scale(0.85); }
        50% { opacity: 1; transform: scale(1.1); }
    }
    .pulse-dot {
        width: 7px;
        height: 7px;
        border-radius: 999px;
        background: var(--accent);
        animation: pulseDot 1.1s ease-in-out infinite;
        display: inline-block;
    }
    .skel-line {
        height: 11px;
        border-radius: 6px;
        margin-bottom: 0.45rem;
        background: linear-gradient(90deg, #F1F5F9 25%, #E2E8F0 50%, #F1F5F9 75%);
        background-size: 800px 100%;
        animation: shimmer 1.4s infinite linear;
    }

    /* Source cards inside expander */
    .src-card {
        background: #FAFAFC;
        border: 1px solid var(--border);
        border-left: 3px solid var(--accent);
        border-radius: 0 8px 8px 0;
        padding: 0.6rem 0.8rem;
        margin-bottom: 0.45rem;
    }
    .src-head {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.4rem;
        font-size: 0.78rem;
        font-weight: 600;
        color: var(--text);
        margin-bottom: 0.3rem;
    }
    .src-score {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.68rem;
        font-weight: 500;
        color: var(--muted);
    }
    .src-body {
        font-size: 0.82rem;
        line-height: 1.5;
        color: #334155;
        white-space: pre-wrap;
        word-break: break-word;
    }

    /* Empty-state welcome */
    .empty-state {
        text-align: center;
        padding: 2.1rem 1rem 1.2rem 1rem;
    }
    .empty-title {
        font-size: 1.18rem;
        font-weight: 600;
        color: var(--text);
        margin-bottom: 0.25rem;
    }
    .empty-sub {
        font-size: 0.86rem;
        color: var(--muted);
        margin-bottom: 0.4rem;
    }

    /* Buttons */
    div.stButton > button {
        border-radius: 9px;
        font-size: 0.83rem;
        font-weight: 500;
        border-color: var(--border);
        transition: border-color 0.15s ease, background 0.15s ease;
    }
    div.stButton > button:hover {
        border-color: var(--accent);
    }

    /* Remove bulky border noise on upload dropzone */
    [data-testid="stFileUploaderDropzone"] {
        border-radius: 10px;
        padding: 0.75rem;
        background: #FAFAFC;
    }

    /* Make chat input crisp and floating */
    [data-testid="stChatInput"] {
        border-radius: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def _load_eagle_watermark_b64() -> str | None:
    if not EAGLE_LOGO_PATH.exists():
        return None
    return base64.b64encode(EAGLE_LOGO_PATH.read_bytes()).decode("ascii")


def _inject_theme_and_watermark(theme_key: str, show_watermark: bool) -> None:
    t = THEMES.get(theme_key, THEMES["light"])
    is_dark = theme_key == "dark"

    wm_css = ""
    wm_html = ""
    if show_watermark:
        b64 = _load_eagle_watermark_b64()
        if b64:
            wm_filter = "filter: invert(1) brightness(1.8);" if is_dark else ""
            wm_css = f"""
            .eagle-watermark {{
                position: fixed;
                inset: 0;
                width: 100vw;
                height: 100vh;
                background-image: url("data:image/png;base64,{b64}");
                background-size: cover;
                background-position: center center;
                background-repeat: no-repeat;
                opacity: {t["wm_opacity"]};
                {wm_filter}
                pointer-events: none;
                z-index: 0;
            }}
            """
            wm_html = '<div class="eagle-watermark" aria-hidden="true"></div>'

    dark_overrides = ""
    if is_dark:
        dark_overrides = f"""
        [data-testid="stAppViewContainer"], .stApp {{
            background-color: {t["bg"]} !important;
            color: {t["text"]} !important;
        }}
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li,
        [data-testid="stMarkdownContainer"] h1,
        [data-testid="stMarkdownContainer"] h2,
        [data-testid="stMarkdownContainer"] h3,
        [data-testid="stMarkdownContainer"] strong,
        [data-testid="stCaptionContainer"],
        [data-testid="stWidgetLabel"] p,
        [data-testid="stCheckbox"] p,
        [data-testid="stCheckbox"] span,
        .stRadio label, .stCheckbox label, .stSelectbox label {{
            color: {t["text"]} !important;
        }}

        /* All secondary buttons (including Upload "Browse files", Download, Quick starters, Citations) */
        button[data-testid="stBaseButton-secondary"],
        button[data-testid="stBaseButton-secondaryFormSubmit"],
        [data-testid="stFileUploaderDropzone"] button,
        [data-testid="stDownloadButton"] button,
        div.stButton > button:not([kind="primary"]) {{
            background-color: {t["surface_alt"]} !important;
            color: {t["text"]} !important;
            border: 1px solid {t["border"]} !important;
        }}
        button[data-testid="stBaseButton-secondary"]:hover,
        [data-testid="stFileUploaderDropzone"] button:hover,
        [data-testid="stDownloadButton"] button:hover,
        div.stButton > button:not([kind="primary"]):hover {{
            background-color: #273449 !important;
            border-color: {t["accent"]} !important;
            color: #FFFFFF !important;
        }}

        /* Primary buttons */
        button[data-testid="stBaseButton-primary"],
        div.stButton > button[kind="primary"] {{
            background-color: {t["accent"]} !important;
            border-color: {t["accent"]} !important;
            color: #FFFFFF !important;
        }}
        button[data-testid="stBaseButton-primary"] * {{
            color: #FFFFFF !important;
        }}

        /* Language segmented control (Auto / English / Telugu / Tenglish) */
        [data-testid="stButtonGroup"],
        [data-testid="stSegmentedControl"],
        [data-baseweb="button-group"] {{
            background-color: {t["surface"]} !important;
            border: 1px solid {t["border"]} !important;
            border-radius: 10px !important;
        }}
        [data-testid="stButtonGroup"] button,
        [data-testid="stSegmentedControl"] button,
        [data-baseweb="button-group"] button,
        button[data-testid*="segmented_control"] {{
            background-color: {t["surface_alt"]} !important;
            color: {t["text"]} !important;
            border-color: {t["border"]} !important;
        }}
        [data-testid="stButtonGroup"] button *,
        [data-testid="stSegmentedControl"] button *,
        [data-baseweb="button-group"] button *,
        button[data-testid*="segmented_control"] * {{
            color: {t["text"]} !important;
        }}
        [data-testid="stButtonGroup"] button:hover,
        [data-testid="stSegmentedControl"] button:hover,
        [data-baseweb="button-group"] button:hover,
        button[data-testid*="segmented_control"]:hover {{
            background-color: #273449 !important;
            color: #FFFFFF !important;
        }}
        button[data-testid="stBaseButton-segmented_controlActive"],
        [data-testid="stButtonGroup"] button[aria-checked="true"],
        [data-testid="stButtonGroup"] button[aria-pressed="true"],
        [data-testid="stSegmentedControl"] button[aria-checked="true"],
        [data-testid="stSegmentedControl"] button[aria-pressed="true"],
        [data-baseweb="button-group"] button[aria-checked="true"],
        [data-baseweb="button-group"] button[aria-pressed="true"] {{
            background-color: {t["accent"]} !important;
            border-color: {t["accent"]} !important;
            color: #FFFFFF !important;
        }}
        button[data-testid="stBaseButton-segmented_controlActive"] *,
        [data-testid="stButtonGroup"] button[aria-checked="true"] *,
        [data-testid="stButtonGroup"] button[aria-pressed="true"] *,
        [data-testid="stSegmentedControl"] button[aria-checked="true"] *,
        [data-testid="stSegmentedControl"] button[aria-pressed="true"] *,
        [data-baseweb="button-group"] button[aria-checked="true"] *,
        [data-baseweb="button-group"] button[aria-pressed="true"] * {{
            color: #FFFFFF !important;
        }}

        /* File uploader dropzone & uploaded file list */
        [data-testid="stFileUploaderDropzone"] {{
            background-color: {t["surface"]} !important;
            border: 1px dashed {t["border"]} !important;
            color: {t["text"]} !important;
        }}
        [data-testid="stFileUploaderDropzone"] small,
        [data-testid="stFileUploaderDropzone"] span,
        [data-testid="stFileUploaderDropzoneInstructions"] div {{
            color: {t["muted"]} !important;
        }}
        [data-testid="stFileUploaderDropzone"] svg {{
            fill: {t["muted"]} !important;
            color: {t["muted"]} !important;
        }}
        [data-testid="stFileUploaderFile"],
        [data-testid="stFileUploaderFileName"] {{
            color: {t["text"]} !important;
        }}

        /* Selectbox, multiselect, & dropdown popovers */
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        textarea, input {{
            background-color: {t["surface"]} !important;
            color: {t["text"]} !important;
            border-color: {t["border"]} !important;
        }}
        div[data-baseweb="select"] span,
        div[data-baseweb="select"] svg {{
            color: {t["text"]} !important;
            fill: {t["text"]} !important;
        }}
        div[data-baseweb="popover"],
        div[data-baseweb="popover"] > div,
        ul[role="listbox"] {{
            background-color: {t["surface"]} !important;
            border: 1px solid {t["border"]} !important;
        }}
        li[role="option"] {{
            background-color: {t["surface"]} !important;
            color: {t["text"]} !important;
        }}
        li[role="option"]:hover,
        li[role="option"][aria-selected="true"] {{
            background-color: {t["surface_alt"]} !important;
            color: {t["text"]} !important;
        }}

        /* Tabs */
        button[data-baseweb="tab"] {{
            color: {t["muted"]} !important;
            background: transparent !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: {t["text"]} !important;
        }}

        /* Chat input & bottom dock */
        [data-testid="stChatInput"] > div,
        [data-testid="stChatInput"] textarea {{
            background-color: {t["surface"]} !important;
            color: {t["text"]} !important;
            border-color: {t["border"]} !important;
        }}
        [data-testid="stChatInput"] textarea::placeholder {{
            color: {t["muted"]} !important;
        }}
        [data-testid="stChatInputSubmitButton"] {{
            background-color: {t["accent"]} !important;
            color: #FFFFFF !important;
        }}
        [data-testid="stBottomBlockContainer"] {{
            background-color: {t["bg"]} !important;
        }}

        /* Expanders, containers, dialogs, code */
        [data-testid="stExpander"],
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: {t["surface"]} !important;
            border-color: {t["border"]} !important;
        }}
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary span {{
            color: {t["text"]} !important;
        }}
        [data-testid="stDialog"] div[role="dialog"] {{
            background-color: {t["surface"]} !important;
            color: {t["text"]} !important;
        }}
        pre, code {{
            background-color: {t["math_bg"]} !important;
            color: {t["text"]} !important;
        }}
        """

    st.markdown(
        f"""
        <style>
        :root {{
            --bg: {t["bg"]};
            --surface: {t["surface"]};
            --border: {t["border"]};
            --text: {t["text"]};
            --muted: {t["muted"]};
            --subtle: {t["subtle"]};
            --accent: {t["accent"]};
        }}
        [data-testid="stAppViewContainer"], .stApp {{
            background-color: {t["bg"]};
            color: {t["text"]};
        }}
        .block-container {{
            position: relative;
            z-index: 1;
        }}
        section[data-testid="stSidebar"] {{
            background: {t["sidebar_bg"]} !important;
            border-right: 1px solid {t["border"]} !important;
        }}
        .brand-mark {{
            background: linear-gradient(135deg, {t["accent"]} 0%, {t["accent_2"]} 100%) !important;
        }}
        .status-chip, .doc-item, .src-card, [data-testid="stFileUploaderDropzone"] {{
            background: {t["surface"]} !important;
            border-color: {t["border"]} !important;
        }}
        div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"]) {{
            background: {t["user_bubble"]} !important;
        }}
        div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarAssistant"]) {{
            background: {t["surface"]} !important;
            border-color: {t["border"]} !important;
        }}
        .katex-display {{
            background: {t["math_bg"]} !important;
            border-color: {t["border"]} !important;
        }}
        .src-card {{
            border-left-color: {t["accent"]} !important;
        }}
        .src-body {{
            color: {t["text"]} !important;
        }}
        .pulse-dot {{
            background: {t["accent"]} !important;
        }}
        div.stButton > button {{
            background-color: {t["surface"]};
            color: {t["text"]};
            border-color: {t["border"]};
        }}
        div.stButton > button[kind="primary"] {{
            background-color: {t["accent"]} !important;
            border-color: {t["accent"]} !important;
            color: #FFFFFF !important;
        }}
        div.stButton > button:hover {{
            border-color: {t["accent"]} !important;
        }}
        /* Consistent accent across ALL 4 themes (Light, Dark, Eagle Sunset, Ocean) */
        [data-baseweb="tab-highlight"] {{
            background-color: {t["accent"]} !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: {t["accent"]} !important;
        }}
        button[data-testid="stBaseButton-segmented_controlActive"],
        [data-testid="stButtonGroup"] button[aria-checked="true"],
        [data-testid="stButtonGroup"] button[aria-pressed="true"],
        [data-baseweb="button-group"] button[aria-checked="true"],
        [data-baseweb="button-group"] button[aria-pressed="true"] {{
            background-color: {t["accent"]} !important;
            border-color: {t["accent"]} !important;
            color: #FFFFFF !important;
        }}
        button[data-testid="stBaseButton-segmented_controlActive"] *,
        [data-testid="stButtonGroup"] button[aria-checked="true"] *,
        [data-testid="stButtonGroup"] button[aria-pressed="true"] * {{
            color: #FFFFFF !important;
        }}
        [data-testid="stSegmentedControl"],
        [data-testid="stButtonGroup"] {{
            margin-left: auto;
        }}
        [data-testid="stChatInputSubmitButton"] {{
            background-color: {t["accent"]} !important;
            color: #FFFFFF !important;
        }}
        div.stButton > button {{
            min-height: 40px;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}
        {dark_overrides}
        {wm_css}
        </style>
        {wm_html}
        """,
        unsafe_allow_html=True,
    )


def _init_state() -> None:
    if "session_id" not in st.session_state:
        st.session_state.session_id = f"stu-{uuid.uuid4().hex[:10]}"
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "active_question" not in st.session_state:
        st.session_state.active_question = None
    if "is_generating" not in st.session_state:
        st.session_state.is_generating = False
    if "answer_language" not in st.session_state:
        st.session_state.answer_language = "auto"
    if "answer_lang_selector" not in st.session_state:
        st.session_state.answer_lang_selector = "auto"
    if "retrieval_mode" not in st.session_state:
        st.session_state.retrieval_mode = "hybrid"
    if "ui_theme" not in st.session_state:
        st.session_state.ui_theme = "light"
    if "show_watermark" not in st.session_state:
        st.session_state.show_watermark = True


def _undo_last_turn() -> None:
    """Remove the most recent user+assistant Q&A pair (or dangling user message)."""
    msgs = st.session_state.messages
    if not msgs or st.session_state.is_generating:
        return
    if msgs[-1]["role"] == "assistant":
        msgs.pop()
    if msgs and msgs[-1]["role"] == "user":
        msgs.pop()


def _sync_streamlit_secrets() -> None:
    """Bridge Streamlit Cloud secrets (st.secrets) into environment variables."""
    try:
        items = dict(st.secrets)
    except Exception:
        return

    def _set_if_useful(k: str, v: Any) -> None:
        if not isinstance(v, (str, int, float, bool)):
            return
        cur = os.environ.get(str(k), "").strip()
        if not cur or cur.startswith("your_"):
            os.environ[str(k)] = str(v).strip()

    for key, val in items.items():
        if isinstance(val, dict) or hasattr(val, "items"):
            for sub_k, sub_v in dict(val).items():
                _set_if_useful(str(sub_k), sub_v)
        else:
            _set_if_useful(str(key), val)


@st.cache_resource(show_spinner="Loading GyanHawk AI engine...")
def _get_local_service(_secrets_sig: str = ""):
    """In-process backend fallback for standalone Streamlit Cloud deployment."""
    _sync_streamlit_secrets()
    from backend.config import get_settings
    from backend.service import StudyAssistantService

    return StudyAssistantService(get_settings())


def _local_service():
    _sync_streamlit_secrets()
    sig = "|".join(
        [
            os.environ.get("LLM_PROVIDER", ""),
            os.environ.get("LLM_MODEL", ""),
            "1" if os.environ.get("GEMINI_API_KEY", "").strip() else "0",
            "1" if os.environ.get("OPENAI_API_KEY", "").strip() else "0",
        ]
    )
    return _get_local_service(sig)


@st.cache_data(ttl=15, show_spinner=False)
def _use_remote_api() -> bool:
    """Use external FastAPI when reachable; otherwise run in-process for Streamlit Cloud."""
    try:
        resp = requests.get(f"{API_BASE_URL}/health", timeout=1.5)
        return resp.ok
    except requests.RequestException:
        return False


def _api_health() -> dict[str, Any] | None:
    if _use_remote_api():
        try:
            resp = requests.get(f"{API_BASE_URL}/health", timeout=4)
            if resp.ok:
                return resp.json()
        except requests.RequestException:
            return None
        return None
    svc = _local_service()
    cfg = svc.settings
    return {
        "status": "ok",
        "embedding_model": cfg.embedding_model,
        "llm_provider": cfg.llm_provider,
        "llm_model": cfg.llm_model,
        "llm_configured": cfg.llm_configured,
        "max_file_size_mb": cfg.max_file_size_mb,
        "max_questions_per_session": cfg.max_questions_per_session,
        "chunk_size_tokens": cfg.chunk_size_tokens,
        "chunk_overlap_tokens": cfg.chunk_overlap_tokens,
        "top_k": cfg.top_k,
    }


def _api_list_docs(session_id: str) -> dict[str, Any] | None:
    if _use_remote_api():
        try:
            resp = requests.get(
                f"{API_BASE_URL}/documents",
                params={"session_id": session_id},
                timeout=10,
            )
            if resp.ok:
                return resp.json()
        except requests.RequestException:
            return None
        return None
    return _local_service().list_documents(session_id).model_dump()


def _api_upload(session_id: str, filename: str, data: bytes) -> tuple[bool, dict[str, Any] | str]:
    if _use_remote_api():
        try:
            resp = requests.post(
                f"{API_BASE_URL}/upload",
                data={"session_id": session_id},
                files={"file": (filename, data, "application/pdf")},
                timeout=180,
            )
            if resp.ok:
                return True, resp.json()
            detail = resp.json().get("detail", resp.text) if resp.content else resp.reason
            return False, str(detail)
        except requests.RequestException as exc:
            return False, f"Backend unreachable: {exc}"
    try:
        res = _local_service().upload_pdf(session_id=session_id, filename=filename, content=data)
        return True, res.model_dump()
    except Exception as exc:
        return False, str(exc)


def _api_delete(session_id: str, doc_id: str) -> tuple[bool, str]:
    if _use_remote_api():
        try:
            resp = requests.delete(
                f"{API_BASE_URL}/documents/{doc_id}",
                params={"session_id": session_id},
                timeout=30,
            )
            if resp.ok:
                return True, "Removed."
            detail = resp.json().get("detail", resp.text) if resp.content else resp.reason
            return False, str(detail)
        except requests.RequestException as exc:
            return False, f"Backend unreachable: {exc}"
    deleted = _local_service().delete_document(session_id, doc_id)
    return (True, "Removed.") if deleted else (False, "Document not found.")


def _api_ask(
    session_id: str,
    question: str,
    mode: str,
    answer_language: str,
    top_k: int = 5,
    doc_ids: list[str] | None = None,
    chat_history: list[dict[str, str]] | None = None,
) -> tuple[bool, dict[str, Any] | str]:
    if _use_remote_api():
        try:
            resp = requests.post(
                f"{API_BASE_URL}/ask",
                json={
                    "session_id": session_id,
                    "question": question,
                    "mode": mode,
                    "answer_language": answer_language,
                    "top_k": top_k,
                    "doc_ids": doc_ids,
                    "chat_history": chat_history or [],
                },
                timeout=90,
            )
            if resp.ok:
                return True, resp.json()
            detail = resp.json().get("detail", resp.text) if resp.content else resp.reason
            return False, str(detail)
        except requests.RequestException as exc:
            return False, f"Backend unreachable: {exc}"
    try:
        from backend.models import ChatTurn

        turns = [ChatTurn(**t) for t in (chat_history or [])]
        res = _local_service().ask(
            session_id=session_id,
            question=question,
            mode=mode,
            answer_language=answer_language,
            top_k=top_k,
            doc_ids=doc_ids,
            chat_history=turns,
        )
        return True, res.model_dump()
    except Exception as exc:
        return False, str(exc)


def _api_study(
    session_id: str,
    tool: str,
    answer_language: str,
    doc_ids: list[str] | None = None,
    topic: str | None = None,
    num_items: int = 5,
) -> tuple[bool, dict[str, Any] | str]:
    if _use_remote_api():
        try:
            resp = requests.post(
                f"{API_BASE_URL}/study",
                json={
                    "session_id": session_id,
                    "tool": tool,
                    "answer_language": answer_language,
                    "doc_ids": doc_ids,
                    "topic": topic or None,
                    "num_items": num_items,
                },
                timeout=120,
            )
            if resp.ok:
                return True, resp.json()
            detail = resp.json().get("detail", resp.text) if resp.content else resp.reason
            return False, str(detail)
        except requests.RequestException as exc:
            return False, f"Backend unreachable: {exc}"
    try:
        from backend.models import StudyRequest

        req = StudyRequest(
            session_id=session_id,
            tool=tool,
            answer_language=answer_language,
            doc_ids=doc_ids,
            topic=topic or None,
            num_items=num_items,
        )
        res = _local_service().generate_study_material(req)
        return True, res.model_dump()
    except Exception as exc:
        return False, str(exc)


def _api_page_preview(session_id: str, doc_id: str, page_number: int, dpi: int = 150) -> bytes | None:
    if _use_remote_api():
        try:
            resp = requests.get(
                f"{API_BASE_URL}/documents/{doc_id}/page/{page_number}",
                params={"session_id": session_id, "dpi": dpi},
                timeout=30,
            )
            if resp.ok:
                return resp.content
        except requests.RequestException:
            return None
        return None
    try:
        return _local_service().render_document_page(session_id, doc_id, page_number, dpi=dpi)
    except Exception:
        return None


@st.dialog("Source Page", width="large")
def _show_page_preview_dialog(session_id: str, doc_id: str, filename: str, page_number: int) -> None:
    st.caption(f"{filename} · Page {page_number}")
    png_bytes = _api_page_preview(session_id, doc_id, page_number)
    if png_bytes:
        st.image(png_bytes, use_container_width=True)
    else:
        st.error("Could not load this page.")


def _render_thinking_skeleton(label: str = "Searching your notes...") -> str:
    return (
        f'<div class="thinking-wrap">'
        f'<div class="thinking-label"><span class="pulse-dot"></span>{html.escape(label)}</div>'
        f'<div class="skel-line" style="width:94%;"></div>'
        f'<div class="skel-line" style="width:82%;"></div>'
        f'<div class="skel-line" style="width:58%;margin-bottom:0;"></div>'
        f"</div>"
    )


def _extract_formulas(markdown_text: str) -> list[str]:
    formulas: list[str] = []
    for match in re.finditer(r"\$\$([\s\S]*?)\$\$", markdown_text):
        expr = match.group(1).strip()
        if expr and expr not in formulas:
            formulas.append(expr)
    stripped = re.sub(r"\$\$[\s\S]*?\$\$", "", markdown_text).replace(r"\$", "")
    for match in re.finditer(r"\$(?!\s)([^$\n]{2,120}?)(?<!\s)\$", stripped):
        expr = match.group(1).strip()
        if expr and expr not in formulas:
            formulas.append(expr)
    return formulas[:10]


def _build_chat_history_payload(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    turns: list[dict[str, str]] = []
    for msg in messages[-4:]:
        if msg["role"] == "user":
            turns.append({"role": "user", "content": str(msg["content"])[:500]})
        elif "payload" in msg:
            turns.append({"role": "assistant", "content": str(msg["payload"].get("answer", ""))[:500]})
    return turns


def _export_chat_markdown(messages: list[dict[str, Any]]) -> str:
    lines = ["# TelEng Study — Notes Q&A", ""]
    for msg in messages:
        if msg["role"] == "user":
            lines.append(f"## {msg['content']}")
            lines.append("")
        elif "payload" in msg:
            p = msg["payload"]
            lines.append(p.get("answer", ""))
            cites = p.get("citations") or []
            if cites:
                cite_str = ", ".join(f"{c['filename']} p.{c['page']}" for c in cites)
                lines.append(f"\n*Sources: {cite_str}*")
            lines.append("\n---\n")
    return "\n".join(lines).strip() + "\n"


def _render_assistant_payload(
    payload: dict[str, Any],
    msg_key: str = "live",
    doc_id_by_name: dict[str, str] | None = None,
) -> None:
    not_found = bool(payload.get("not_found"))
    rewritten_q = payload.get("rewritten_question")
    has_math = bool(payload.get("has_math"))

    if rewritten_q:
        st.markdown(
            f'<div class="ans-followup">↪ Searched for: <i>{html.escape(rewritten_q)}</i></div>',
            unsafe_allow_html=True,
        )

    answer_text = payload.get("answer", "")
    if not_found:
        st.warning(answer_text)
    else:
        st.markdown(answer_text)

    # Single clean row of clickable citation buttons (no duplicate pills)
    citations = payload.get("citations") or []
    sources = payload.get("sources") or []
    name_to_doc_id = dict(doc_id_by_name or {})
    for s in sources:
        if s.get("filename") and s.get("doc_id"):
            name_to_doc_id[str(s["filename"])] = str(s["doc_id"])

    if citations:
        c_cols = st.columns(min(4, len(citations)) + 1)
        for idx, c in enumerate(citations[:4]):
            fname = str(c["filename"])
            pnum = int(c["page"])
            did = name_to_doc_id.get(fname)
            short_name = fname if len(fname) <= 22 else fname[:19] + "..."
            label = f"📄 {short_name} · p.{pnum}"
            if did:
                if c_cols[idx].button(
                    label,
                    key=f"cite_{msg_key}_{idx}_{did}_{pnum}",
                    help=f"Preview page {pnum} of {fname}",
                ):
                    _show_page_preview_dialog(st.session_state.session_id, did, fname, pnum)
            else:
                c_cols[idx].caption(label)

    # Subtle single-line meta footer
    meta_parts = [f"{payload.get('latency_ms', 0) / 1000.0:.1f}s"]
    lang_code = payload.get("answer_language")
    if lang_code:
        meta_parts.append(LANGUAGE_LABELS.get(lang_code, lang_code.capitalize()))
    if payload.get("cached"):
        meta_parts.append("Cached")
    st.markdown(f'<div class="ans-meta">{" · ".join(meta_parts)}</div>', unsafe_allow_html=True)

    # Quiet, collapsed helpers only when useful
    if has_math and not not_found:
        formulas = _extract_formulas(answer_text)
        if formulas:
            with st.expander("Copy LaTeX"):
                st.code("\n\n".join(formulas), language="latex")

    if sources:
        with st.expander(f"Sources ({len(sources)})"):
            for idx, src in enumerate(sources, start=1):
                scores = []
                if src.get("vector_score") is not None:
                    scores.append(f"vec {float(src['vector_score']):.2f}")
                if src.get("bm25_score") is not None:
                    scores.append(f"bm25 {float(src['bm25_score']):.1f}")
                safe_fname = html.escape(str(src.get("filename", "")))
                safe_text = html.escape(str(src.get("text", "")))
                page_num = int(src.get("page", 0))
                score_txt = " · ".join(scores)
                st.markdown(
                    f'<div class="src-card">'
                    f'<div class="src-head"><span>{safe_fname} · p.{page_num}</span>'
                    f'<span class="src-score">{score_txt}</span></div>'
                    f'<div class="src-body">{safe_text}</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )


def main() -> None:
    _init_state()

    health = _api_health()
    max_file_mb = health["max_file_size_mb"] if health else 50
    max_questions = health["max_questions_per_session"] if health else 50
    top_k = health["top_k"] if health else 5
    doc_state = _api_list_docs(st.session_state.session_id) if health else None
    docs = doc_state.get("documents", []) if doc_state else []
    q_used = doc_state.get("questions_used", 0) if doc_state else 0
    q_rem = doc_state.get("questions_remaining", max_questions) if doc_state else max_questions
    doc_id_by_name = {d["filename"]: d["doc_id"] for d in docs}

    # =========================================================================
    # Minimal Sidebar: Brand → Upload → Notes → Collapsed Settings
    # =========================================================================
    with st.sidebar:
        if health is None:
            status_html = '<span class="status-chip"><span class="dot dot-err"></span>Offline</span>'
        elif health.get("llm_configured"):
            status_html = '<span class="status-chip"><span class="dot dot-ok"></span>Ready</span>'
        else:
            status_html = '<span class="status-chip"><span class="dot dot-warn"></span>No key</span>'

        st.markdown(
            f'<div class="brand">'
            f'<div class="brand-left"><div class="brand-mark">🦅</div>'
            f'<div class="brand-title">GyanHawk</div></div>'
            f"{status_html}</div>",
            unsafe_allow_html=True,
        )

        # Upload PDF
        st.markdown('<div class="section-cap">Add notes</div>', unsafe_allow_html=True)
        uploaded_files = st.file_uploader(
            f"Upload PDF (max {max_file_mb} MB)",
            type=["pdf"],
            accept_multiple_files=True,
            disabled=(health is None),
            label_visibility="collapsed",
        )
        if uploaded_files and st.button("Add to notes", type="primary", use_container_width=True):
            for uf in uploaded_files:
                data = uf.getvalue()
                if len(data) > max_file_mb * 1024 * 1024:
                    st.error(f"{uf.name} exceeds {max_file_mb} MB.")
                    continue
                with st.spinner(f"Indexing {uf.name}..."):
                    ok, result = _api_upload(st.session_state.session_id, uf.name, data)
                if ok:
                    assert isinstance(result, dict)
                    for warn in result.get("quality", {}).get("warnings", []):
                        st.warning(warn)
                else:
                    st.error(str(result))
            st.rerun()

        # Notes library
        st.markdown(f'<div class="section-cap">Your notes ({len(docs)})</div>', unsafe_allow_html=True)
        if not docs:
            st.caption("No PDFs uploaded yet.")
        else:
            for doc in docs:
                c_name, c_del = st.columns([6, 1], vertical_alignment="center")
                warn_mark = " ⚠" if doc.get("warnings") else ""
                c_name.markdown(
                    f'<div class="doc-item">'
                    f'<div class="doc-item-name" title="{html.escape(doc["filename"])}">'
                    f'📄 {html.escape(doc["filename"])}{warn_mark}</div>'
                    f'<div class="doc-item-sub">{doc["page_count"]} pages</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
                if c_del.button("✕", key=f"del_{doc['doc_id']}", help="Delete"):
                    ok, msg = _api_delete(st.session_state.session_id, doc["doc_id"])
                    if ok:
                        st.rerun()
                    else:
                        st.error(msg)

        # Document filter (only shown when > 1 PDF exists)
        selected_doc_ids: list[str] | None = None
        if len(docs) > 1:
            st.markdown('<div class="section-cap">Filter</div>', unsafe_allow_html=True)
            chosen_names = st.multiselect(
                "Search scope",
                options=list(doc_id_by_name.keys()),
                default=[],
                placeholder="All uploaded notes",
                label_visibility="collapsed",
            )
            if chosen_names:
                selected_doc_ids = [doc_id_by_name[n] for n in chosen_names]

        # Quick actions
        st.markdown('<div class="section-cap">Session</div>', unsafe_allow_html=True)
        busy = bool(st.session_state.is_generating)
        a1, a2, a3 = st.columns(3)
        if a1.button(
            "Undo",
            use_container_width=True,
            disabled=(busy or not st.session_state.messages),
            help="Remove the last question and answer",
        ):
            _undo_last_turn()
            st.rerun()
        if a2.button("Clear", use_container_width=True, disabled=(busy or not st.session_state.messages)):
            st.session_state.messages = []
            st.rerun()
        if a3.button("New", use_container_width=True, disabled=busy):
            st.session_state.session_id = f"stu-{uuid.uuid4().hex[:10]}"
            st.session_state.messages = []
            st.session_state.active_question = None
            st.session_state.is_generating = False
            st.session_state.pop("last_summary", None)
            st.session_state.pop("last_study_pack", None)
            st.session_state.pop("quiz_checked", None)
            st.rerun()

        if st.session_state.messages:
            st.download_button(
                "Export chat (.md)",
                data=_export_chat_markdown(st.session_state.messages),
                file_name="teleng_study_notes.md",
                mime="text/markdown",
                use_container_width=True,
            )

        # Appearance (Theme + Eagle Watermark)
        st.markdown('<div class="section-cap">Appearance</div>', unsafe_allow_html=True)
        st.selectbox(
            "Theme",
            options=list(THEMES.keys()),
            format_func=lambda k: THEMES[k]["label"],
            label_visibility="collapsed",
            key="ui_theme",
        )
        st.toggle(
            "Eagle watermark",
            key="show_watermark",
        )

        # Advanced settings tucked away cleanly
        with st.expander("Settings"):
            st.session_state.retrieval_mode = st.radio(
                "Search mode",
                options=["hybrid", "vector"],
                index=0 if st.session_state.retrieval_mode == "hybrid" else 1,
                format_func=lambda m: "Hybrid (Vector + BM25)" if m == "hybrid" else "Vector-only",
            )
            st.caption(f"Usage: {q_used} / {max_questions} ({q_rem} left)")
            st.caption(f"Workspace ID: `{st.session_state.session_id}`")

        st.markdown(
            '<div class="sidebar-foot">Only matching excerpts are sent to the LLM API.</div>',
            unsafe_allow_html=True,
        )

    # Apply selected theme + eagle watermark after sidebar controls update state
    _inject_theme_and_watermark(st.session_state.ui_theme, st.session_state.show_watermark)

    # =========================================================================
    # Clean Main Workspace
    # =========================================================================
    head_l, head_r = st.columns([1.1, 1.4], vertical_alignment="center")
    with head_l:
        st.markdown(
            '<div class="top-header">'
            '<h1 class="top-title">Ask your notes</h1>'
            "</div>",
            unsafe_allow_html=True,
        )
    with head_r:
        selected_lang = st.segmented_control(
            "Reply language",
            options=list(LANGUAGE_OPTIONS.keys()),
            format_func=lambda k: LANGUAGE_OPTIONS[k],
            label_visibility="collapsed",
            key="answer_lang_selector",
        )
        if selected_lang:
            st.session_state.answer_language = selected_lang

    tab_chat, tab_summary, tab_quiz = st.tabs(["Chat", "Summary", "Quiz & Flashcards"])

    # -------------------------------------------------------------------------
    # Tab 1: Chat (one chat at a time + undo)
    # -------------------------------------------------------------------------
    with tab_chat:
        if not st.session_state.messages:
            st.markdown(
                '<div class="empty-state">'
                '<div class="empty-title">What are you studying today?</div>'
                '<div class="empty-sub">Upload a PDF in the sidebar and ask in English, తెలుగు, or Tenglish.</div>'
                "</div>",
                unsafe_allow_html=True,
            )

        # Message history
        for m_idx, msg in enumerate(st.session_state.messages):
            with st.chat_message(msg["role"]):
                if msg["role"] == "user":
                    st.markdown(msg["content"])
                elif "payload" in msg:
                    _render_assistant_payload(
                        msg["payload"],
                        msg_key=f"m{m_idx}",
                        doc_id_by_name=doc_id_by_name,
                    )
                else:
                    st.error(msg["content"])

        # Inline Undo button when idle with conversation history
        if st.session_state.messages and not st.session_state.is_generating:
            u_col, _ = st.columns([1.1, 4.9])
            if u_col.button("↩ Undo last", key="undo_inline", help="Remove the last question & answer"):
                _undo_last_turn()
                st.rerun()

        placeholders = {
            "auto": "Ask a question in English, తెలుగు, or Tenglish...",
            "english": "Ask anything — reply in English...",
            "telugu": "ప్రశ్న అడగండి — సమాధానం తెలుగులో వస్తుంది...",
            "tenglish": "Question adagandi — answer Tenglish lo vastundi...",
        }
        is_busy = bool(st.session_state.is_generating)
        chat_placeholder = (
            "Generating answer... please wait"
            if is_busy
            else placeholders[st.session_state.answer_language]
        )
        user_input = st.chat_input(
            chat_placeholder,
            disabled=(is_busy or health is None),
        )

        # Phase 1: Accept a single new question and lock input immediately
        if user_input and not is_busy:
            st.session_state.messages.append({"role": "user", "content": user_input})
            st.session_state.active_question = user_input
            st.session_state.is_generating = True
            st.rerun()

        # Phase 2: Generate answer for the locked active_question
        if is_busy and st.session_state.active_question:
            question = st.session_state.active_question
            # Exclude the current user message already appended in Phase 1
            prior_history = _build_chat_history_payload(st.session_state.messages[:-1])
            with st.chat_message("assistant"):
                if health is None:
                    err = "Backend is offline. Start FastAPI on port 8000."
                    st.error(err)
                    st.session_state.messages.append({"role": "assistant", "content": err})
                else:
                    placeholder = st.empty()
                    placeholder.markdown(
                        _render_thinking_skeleton("Thinking from your notes..."),
                        unsafe_allow_html=True,
                    )
                    try:
                        ok, result = _api_ask(
                            session_id=st.session_state.session_id,
                            question=question,
                            mode=st.session_state.retrieval_mode,
                            answer_language=st.session_state.answer_language,
                            top_k=top_k,
                            doc_ids=selected_doc_ids,
                            chat_history=prior_history,
                        )
                    finally:
                        placeholder.empty()

                    if ok:
                        assert isinstance(result, dict)
                        st.session_state.messages.append({"role": "assistant", "payload": result})
                    else:
                        st.session_state.messages.append({"role": "assistant", "content": str(result)})

            st.session_state.active_question = None
            st.session_state.is_generating = False
            st.rerun()

    # -------------------------------------------------------------------------
    # Tab 2: Summary & Formula Cheat Sheet
    # -------------------------------------------------------------------------
    with tab_summary:
        sc1, sc2 = st.columns([3.4, 1], vertical_alignment="center")
        sum_topic = sc1.text_input(
            "Topic",
            placeholder="Focus topic (optional — leave blank for all notes)",
            key="sum_topic",
            label_visibility="collapsed",
        )
        gen_sum = sc2.button(
            "Generate",
            type="primary",
            use_container_width=True,
            disabled=(not docs or health is None),
        )
        if gen_sum:
            slot = st.empty()
            slot.markdown(_render_thinking_skeleton("Creating summary..."), unsafe_allow_html=True)
            ok, res = _api_study(
                session_id=st.session_state.session_id,
                tool="summary",
                answer_language=st.session_state.answer_language,
                doc_ids=selected_doc_ids,
                topic=sum_topic,
            )
            slot.empty()
            if ok:
                st.session_state.last_summary = res
            else:
                st.error(str(res))

        if "last_summary" in st.session_state:
            sr = st.session_state.last_summary
            with st.container(border=True):
                st.markdown(sr.get("summary_markdown", ""))
            st.download_button(
                "Download (.md)",
                data=sr.get("summary_markdown", ""),
                file_name="teleng_summary.md",
                mime="text/markdown",
            )
        elif not docs:
            st.caption("Upload a PDF in the sidebar to create a summary.")

    # -------------------------------------------------------------------------
    # Tab 3: Quiz & Flashcards
    # -------------------------------------------------------------------------
    with tab_quiz:
        qc1, qc2, qc3, qc4 = st.columns([1.2, 2.2, 0.9, 1.0], vertical_alignment="center")
        study_kind = qc1.selectbox(
            "Type",
            options=["quiz", "flashcards"],
            format_func=lambda t: "Quiz" if t == "quiz" else "Flashcards",
            label_visibility="collapsed",
        )
        quiz_topic = qc2.text_input(
            "Topic",
            placeholder="Focus topic (optional)",
            key="quiz_topic",
            label_visibility="collapsed",
        )
        num_items = qc3.selectbox(
            "Count",
            options=[3, 5, 8, 10],
            index=1,
            label_visibility="collapsed",
        )
        gen_study = qc4.button(
            "Create",
            type="primary",
            use_container_width=True,
            disabled=(not docs or health is None),
        )
        if gen_study:
            slot = st.empty()
            slot.markdown(
                _render_thinking_skeleton(f"Preparing {num_items} {study_kind}..."),
                unsafe_allow_html=True,
            )
            ok, res = _api_study(
                session_id=st.session_state.session_id,
                tool=study_kind,
                answer_language=st.session_state.answer_language,
                doc_ids=selected_doc_ids,
                topic=quiz_topic,
                num_items=num_items,
            )
            slot.empty()
            if ok:
                st.session_state.last_study_pack = res
                st.session_state.quiz_checked = False
            else:
                st.error(str(res))

        if "last_study_pack" in st.session_state:
            pack = st.session_state.last_study_pack
            if pack.get("tool") == "quiz" and pack.get("quiz"):
                quiz_items = pack["quiz"]
                correct_total = 0
                for idx, q in enumerate(quiz_items):
                    with st.container(border=True):
                        st.markdown(f"**{idx + 1}. {q['question']}**")
                        picked = st.radio(
                            f"Q{idx + 1}",
                            options=list(range(len(q["options"]))),
                            format_func=lambda i, opts=q["options"]: opts[i],
                            key=f"mcq_{idx}_{len(quiz_items)}",
                            label_visibility="collapsed",
                        )
                        if st.session_state.get("quiz_checked"):
                            if picked == int(q["correct_index"]):
                                correct_total += 1
                                st.success(f"Correct — {q['explanation']}")
                            else:
                                ans_text = q["options"][int(q["correct_index"])]
                                st.error(f"Answer: **{ans_text}** — {q['explanation']}")
                if st.button("Check answers", type="primary"):
                    st.session_state.quiz_checked = True
                    st.rerun()
                if st.session_state.get("quiz_checked"):
                    st.caption(f"Score: **{correct_total} / {len(quiz_items)}**")

            elif pack.get("tool") == "flashcards" and pack.get("flashcards"):
                cards = pack["flashcards"]
                fc1, fc2 = st.columns(2)
                for idx, card in enumerate(cards):
                    with (fc1 if idx % 2 == 0 else fc2):
                        with st.container(border=True):
                            st.markdown(f"**{card['front']}**")
                            with st.expander("Show answer"):
                                st.markdown(card["back"])
                                if card.get("citation"):
                                    st.caption(card["citation"])
        elif not docs:
            st.caption("Upload a PDF in the sidebar to create a quiz or flashcards.")


if __name__ == "__main__":
    main()
