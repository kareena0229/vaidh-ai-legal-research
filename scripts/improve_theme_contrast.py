from pathlib import Path

path = Path("app.py")
source = path.read_text(encoding="utf-8")

old = '''    + f"[data-testid='stHeader'] {{background:{palette['header']};}}"
    + "</style>",
'''

new = '''    + f"[data-testid='stHeader'] {{background:{palette['header']};}}"
    + """
    .stTextArea textarea, .stTextInput input {
        color: var(--ink) !important;
        background: var(--panel) !important;
        border-color: var(--line) !important;
    }
    .stTextArea textarea::placeholder,
    .stTextInput input::placeholder {
        color: var(--muted) !important;
        opacity: 0.85 !important;
    }
    .stTabs [data-baseweb="tab"] {
        color: var(--muted) !important;
        opacity: 1 !important;
    }
    .stTabs [aria-selected="true"] {
        color: var(--accent) !important;
        font-weight: 700 !important;
    }
    [data-testid="stMetric"] {
        background: var(--panel) !important;
        border-color: var(--line) !important;
    }
    [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"] {
        color: var(--ink) !important;
    }
    """
    + "</style>",
'''

if old not in source:
    raise SystemExit("Expected theme CSS anchor not found. No changes made.")

Path("app.py").write_text(source.replace(old, new, 1), encoding="utf-8")
print("Readability CSS added.")
