from pathlib import Path
import re
import shutil

app = Path("app.py")
backup = Path("app.py.working-backup.py")
source = app.read_text(encoding="utf-8")

if not backup.exists():
    raise SystemExit("Safety backup missing. No changes made.")

if "VAIDH_THEME_SELECTOR_V1" in source:
    raise SystemExit("Theme patch already exists. No changes made.")

# Theme palette definitions
theme_css = """
/* VAIDH_THEME_SELECTOR_V1 */
:root {
    --ink: #172638;
    --muted: #718096;
    --paper: #F6F5F1;
    --panel: #FFFFFF;
    --line: #E5E4DE;
    --accent: #9A7148;
    --accent-light: #F2EADF;
    --green: #39745D;
}
"""

# Add the theme selector before retrieval controls.
sidebar_anchor = 'st.sidebar.caption("LEGAL INTELLIGENCE WORKSPACE")'
if sidebar_anchor not in source:
    raise SystemExit("Sidebar anchor not found. No changes made.")

selector = '''
st.sidebar.caption("LEGAL INTELLIGENCE WORKSPACE")

theme_name = st.sidebar.selectbox(
    "APPEARANCE",
    ["Midnight Navy", "Forest & Cream", "Burgundy & Sand", "Slate & Sky"],
    key="vaidh_theme"
)

theme_palettes = {
    "Midnight Navy": {
        "ink": "#172638", "muted": "#718096", "paper": "#F6F5F1",
        "panel": "#FFFFFF", "line": "#E5E4DE", "accent": "#9A7148",
        "accent_light": "#F2EADF", "green": "#39745D",
        "sidebar": "#172638", "header": "rgba(246,245,241,0.92)"
    },
    "Forest & Cream": {
        "ink": "#203B32", "muted": "#718477", "paper": "#F4F3E9",
        "panel": "#FFFDF5", "line": "#DFE3D6", "accent": "#A17A45",
        "accent_light": "#F2E9D8", "green": "#47765A",
        "sidebar": "#203B32", "header": "rgba(244,243,233,0.92)"
    },
    "Burgundy & Sand": {
        "ink": "#452832", "muted": "#8A7378", "paper": "#F7F1EB",
        "panel": "#FFFCF8", "line": "#E8DCD5", "accent": "#A66B54",
        "accent_light": "#F3E5DE", "green": "#637A62",
        "sidebar": "#452832", "header": "rgba(247,241,235,0.92)"
    },
    "Slate & Sky": {
        "ink": "#263746", "muted": "#718596", "paper": "#F0F4F7",
        "panel": "#FFFFFF", "line": "#DCE5EC", "accent": "#477D9D",
        "accent_light": "#E3EFF5", "green": "#477B6A",
        "sidebar": "#263746", "header": "rgba(240,244,247,0.92)"
    }
}

palette = theme_palettes[theme_name]
st.markdown(
    "<style>:root {"
    + "".join(f"--{key.replace('_', '-')}: {value};"
              for key, value in palette.items()
              if key not in ("sidebar", "header"))
    + f"}} [data-testid='stSidebar'] {{background:{palette['sidebar']};}}"
    + f"[data-testid='stHeader'] {{background:{palette['header']};}}"
    + "</style>",
    unsafe_allow_html=True
)
'''

source = source.replace(sidebar_anchor, selector, 1)

# Preserve the existing CSS and replace only hard-coded sidebar/header colors.
source = source.replace(
    "background: #172638;",
    "background: var(--ink);",
    1
)

# Save only after all anchors are verified.
if "theme_name = st.sidebar.selectbox" not in source:
    raise SystemExit("Theme selector insertion failed. No changes made.")

app.write_text(source, encoding="utf-8")
print("Theme selector added.")
print("Existing app backup remains unchanged.")
