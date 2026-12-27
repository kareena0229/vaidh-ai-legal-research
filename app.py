import sys
import re
import time
from pathlib import Path

import streamlit as st
import joblib

# =====================================================
# CONFIGURATION
# =====================================================

ROOT = Path(__file__).resolve().parent
RETRIEVAL_DIR = ROOT / "src" / "retrieval"
ARTIFACTS = ROOT / "artifacts"
DATA = ROOT / "Applied_AI_Student_Pack" / "data"

sys.path.insert(0, str(RETRIEVAL_DIR))

from bm25_search import BM25Search, load_chunks
from hybrid_search import HybridSearch

sys.path.insert(0, str(ROOT / "src"))
from matter_review import extract_payment_comparison, assess_claim, verify_evidence_in_source



st.set_page_config(
    page_title="Vaidh â€” Legal Intelligence",
    page_icon="V",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# DESIGN SYSTEM
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');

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

.stApp {
    background: var(--paper);
    color: var(--ink);
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stHeader"] {
    background: rgba(246,245,241,0.92);
}

[data-testid="stSidebar"] {
    background: var(--ink);
}

[data-testid="stSidebar"] * {
    color: #F4F1EA !important;
}

[data-testid="stSidebar"] input,
[data-testid="stSidebar"] textarea {
    color: #172638 !important;
    background: #FFFFFF !important;
}

.block-container {
    max-width: 1450px;
    padding-top: 2.1rem;
    padding-bottom: 4rem;
}

h1, h2, h3 {
    color: var(--ink);
    font-family: 'Playfair Display', Georgia, serif;
    letter-spacing: -0.3px;
}

p, label, li, span {
    font-family: 'DM Sans', sans-serif;
}

.brand {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 2.45rem;
    font-weight: 700;
    letter-spacing: -1.5px;
    color: var(--ink);
    line-height: 1.1;
}

.brand-mark {
    color: var(--accent);
}

.eyebrow {
    color: var(--accent);
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 0.65rem;
}

.lead {
    color: var(--muted);
    font-size: 0.98rem;
    line-height: 1.7;
}

.rule {
    border-top: 1px solid var(--line);
    margin: 1.4rem 0;
}

.panel {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 1.2rem 1.35rem;
    margin-bottom: 1rem;
}

.result-number {
    color: var(--accent);
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 1px;
}

.source-meta {
    color: var(--muted);
    font-size: 0.82rem;
}

.status-note {
    background: #EDF3EF;
    border-left: 3px solid var(--green);
    border-radius: 4px;
    padding: 0.8rem 1rem;
    color: #285641;
    font-size: 0.9rem;
}

div.stButton > button[kind="primary"] {
    background: var(--ink);
    color: white;
    border: 1px solid var(--ink);
    border-radius: 7px;
    min-height: 2.8rem;
    font-weight: 600;
}

div.stButton > button[kind="primary"]:hover {
    background: #29415B;
    border-color: #29415B;
}

div.stButton > button {
    border-radius: 7px;
}

.stTextArea textarea, .stTextInput input {
    border-radius: 7px;
    border-color: #D9D8D1;
    background: #FFFFFF;
}

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid var(--line);
    border-radius: 9px;
    padding: 0.8rem 1rem;
}

[data-testid="stMetricLabel"] {
    color: var(--muted);
}

[data-testid="stMetricValue"] {
    color: var(--ink);
}

.stTabs [data-baseweb="tab-list"] {
    gap: 1.4rem;
    border-bottom: 1px solid var(--line);
}

.stTabs [data-baseweb="tab"] {
    color: var(--muted);
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    color: var(--accent) !important;
}

footer {
    visibility: hidden;
}

#MainMenu {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# RETRIEVAL ENGINE
# =====================================================

@st.cache_resource(show_spinner="Preparing legal research index...")
def get_engines():
    chunks = load_chunks(ARTIFACTS / "corpus_chunks.jsonl")
    sparse = BM25Search(chunks)
    hybrid = HybridSearch(chunks)
    dense = hybrid.dense_engine
    return chunks, sparse, dense, hybrid


# =====================================================
# DOCUMENT EXTRACTION
# =====================================================

@st.cache_data(show_spinner=False)
def extract_pdf_text(pdf_path_string):
    import fitz

    path = Path(pdf_path_string)

    if not path.exists():
        return None, f"File not found: {path.name}"

    try:
        doc = fitz.open(path)
        pages = []

        for page_number, page in enumerate(doc, start=1):
            pages.append({
                "page": page_number,
                "text": page.get_text("text").strip()
            })

        doc.close()
        return pages, None

    except Exception as error:
        return None, str(error)


def extract_money(text):
    pattern = r"(?i)(?:INR|Rs\.?|â‚¹)\s*[\d,]+(?:\.\d{1,2})?"
    return list(dict.fromkeys(re.findall(pattern, text)))


def show_document(label, path):
    pages, error = extract_pdf_text(str(path))

    st.markdown(f"**{label}**")

    if error:
        st.warning(error)
        return

    full_text = "\n\n".join(
        f"Page {p['page']}\n{p['text']}"
        for p in pages
    )

    if not full_text.strip():
        st.warning(
            "No selectable text found. This PDF may require OCR."
        )
        return

    amounts = extract_money(full_text)

    st.caption(
        f"{len(pages)} page(s) Â· "
        f"{len(full_text.split())} extracted words"
    )

    if amounts:
        st.write("Amounts detected:", ", ".join(amounts))

    with st.expander("Read extracted source text"):
        for page in pages:
            st.caption(f"Source: {path.name} Â· Page {page['page']}")
            st.text(page["text"] or "No text on this page.")


# =====================================================
# HEADER
# =====================================================

left, right = st.columns([3, 1])

with left:
    st.markdown(
        '<div class="brand"><span class="brand-mark">V.</span> Vaidh</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="lead">Legal research, evidence discovery and matter intelligence.</div>',
        unsafe_allow_html=True
    )

with right:
    st.markdown(
        '<div style="text-align:right;padding-top:12px;color:#718096;'
        'font-size:0.78rem;letter-spacing:1px;">'
        'RESEARCH WORKSPACE<br><b style="color:#39745D;">LOCAL INSTANCE</b>'
        '</div>',
        unsafe_allow_html=True
    )

st.markdown('<div class="rule"></div>', unsafe_allow_html=True)


# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.markdown(
    '<div style="font-family:Georgia;font-size:1.8rem;'
    'font-weight:bold;">V. Vaidh</div>',
    unsafe_allow_html=True
)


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
    unsafe_allow_html=True
)

st.markdown("""
<style>
.stTabs [data-baseweb="tab"] {
    color: var(--ink) !important;
    opacity: 1 !important;
    font-weight: 650 !important;
    font-size: 0.95rem !important;
}

.stTabs [data-baseweb="tab"]:hover {
    color: var(--accent) !important;
}

.stTabs [data-baseweb="tab"][aria-selected="true"] {
    color: var(--accent) !important;
    font-weight: 750 !important;
    opacity: 1 !important;
}

.stTabs [data-baseweb="tab-highlight"] {
    background-color: var(--accent) !important;
}
</style>
""", unsafe_allow_html=True)
st.markdown("""
<style>
/* Force readable tab text in every theme */
.stTabs button[data-baseweb="tab"],
.stTabs button[data-baseweb="tab"] *,
.stTabs [role="tab"],
.stTabs [role="tab"] * {
    color: #263746 !important;
    opacity: 1 !important;
    font-weight: 700 !important;
}

/* Active tab */
.stTabs button[data-baseweb="tab"][aria-selected="true"],
.stTabs button[data-baseweb="tab"][aria-selected="true"] *,
.stTabs [role="tab"][aria-selected="true"],
.stTabs [role="tab"][aria-selected="true"] * {
    color: #9A7148 !important;
    opacity: 1 !important;
    font-weight: 800 !important;
}

/* Hover */
.stTabs button[data-baseweb="tab"]:hover,
.stTabs button[data-baseweb="tab"]:hover * {
    color: #39745D !important;
}
</style>
""", unsafe_allow_html=True)
st.sidebar.divider()

retrieval_method = st.sidebar.selectbox(
    "RETRIEVAL MODEL",
    ["Hybrid", "BM25 / Sparse", "Dense / Semantic"]
)

top_k = st.sidebar.slider(
    "PASSAGES TO RETRIEVE",
    3, 10, 5
)

st.markdown("""
<style>
.stTabs [data-baseweb="tab"] {
    color: var(--ink) !important;
    opacity: 1 !important;
    font-weight: 650 !important;
    font-size: 0.95rem !important;
}

.stTabs [data-baseweb="tab"]:hover {
    color: var(--accent) !important;
}

.stTabs [data-baseweb="tab"][aria-selected="true"] {
    color: var(--accent) !important;
    font-weight: 750 !important;
    opacity: 1 !important;
}

.stTabs [data-baseweb="tab-highlight"] {
    background-color: var(--accent) !important;
}
</style>
""", unsafe_allow_html=True)
st.markdown("""
<style>
/* Force readable tab text in every theme */
.stTabs button[data-baseweb="tab"],
.stTabs button[data-baseweb="tab"] *,
.stTabs [role="tab"],
.stTabs [role="tab"] * {
    color: #263746 !important;
    opacity: 1 !important;
    font-weight: 700 !important;
}

/* Active tab */
.stTabs button[data-baseweb="tab"][aria-selected="true"],
.stTabs button[data-baseweb="tab"][aria-selected="true"] *,
.stTabs [role="tab"][aria-selected="true"],
.stTabs [role="tab"][aria-selected="true"] * {
    color: #9A7148 !important;
    opacity: 1 !important;
    font-weight: 800 !important;
}

/* Hover */
.stTabs button[data-baseweb="tab"]:hover,
.stTabs button[data-baseweb="tab"]:hover * {
    color: #39745D !important;
}
</style>
""", unsafe_allow_html=True)
st.sidebar.divider()
st.sidebar.markdown("**SEARCH CONSTRAINTS**")

court_filter = st.sidebar.text_input(
    "Court",
    placeholder="Exact court name"
)

date_filter = st.sidebar.text_input(
    "Decision date up to",
    placeholder="YYYY-MM-DD"
)

document_filter = st.sidebar.selectbox(
    "Document category",
    ["All", "judgment", "statutory_extract"]
)

st.markdown("""
<style>
.stTabs [data-baseweb="tab"] {
    color: var(--ink) !important;
    opacity: 1 !important;
    font-weight: 650 !important;
    font-size: 0.95rem !important;
}

.stTabs [data-baseweb="tab"]:hover {
    color: var(--accent) !important;
}

.stTabs [data-baseweb="tab"][aria-selected="true"] {
    color: var(--accent) !important;
    font-weight: 750 !important;
    opacity: 1 !important;
}

.stTabs [data-baseweb="tab-highlight"] {
    background-color: var(--accent) !important;
}
</style>
""", unsafe_allow_html=True)
st.markdown("""
<style>
/* Force readable tab text in every theme */
.stTabs button[data-baseweb="tab"],
.stTabs button[data-baseweb="tab"] *,
.stTabs [role="tab"],
.stTabs [role="tab"] * {
    color: #263746 !important;
    opacity: 1 !important;
    font-weight: 700 !important;
}

/* Active tab */
.stTabs button[data-baseweb="tab"][aria-selected="true"],
.stTabs button[data-baseweb="tab"][aria-selected="true"] *,
.stTabs [role="tab"][aria-selected="true"],
.stTabs [role="tab"][aria-selected="true"] * {
    color: #9A7148 !important;
    opacity: 1 !important;
    font-weight: 800 !important;
}

/* Hover */
.stTabs button[data-baseweb="tab"]:hover,
.stTabs button[data-baseweb="tab"]:hover * {
    color: #39745D !important;
}
</style>
""", unsafe_allow_html=True)
st.sidebar.divider()
st.sidebar.caption(
    "Public legal corpus Â· 244 source documents"
)


# =====================================================
# LOAD INDEX
# =====================================================

try:
    chunks, sparse_engine, dense_engine, hybrid_engine = get_engines()
except Exception as error:
    st.error("The retrieval system could not be initialized.")
    st.exception(error)
    st.stop()


# =====================================================
# WORKSPACE TABS
# =====================================================

search_tab, matter_tab, meeting_tab, about_tab = st.tabs([
    "Legal Research",
    "Matter Review",
    "Meeting Intelligence",
    "About Vaidh"
])


# =====================================================
# TAB 1 â€” LEGAL RESEARCH
# =====================================================

with search_tab:

    st.markdown('<div class="eyebrow">01 / PUBLIC LAW LIBRARY</div>',
                unsafe_allow_html=True)

    st.header("Research a legal question")

    st.markdown(
        '<div class="lead">Search judgments and statutory extracts '
        'using sparse, semantic or hybrid retrieval. Every result '
        'retains its source identifiers.</div>',
        unsafe_allow_html=True
    )

    query = st.text_area(
        "Research question",
        placeholder=(
            "Can a supplier pursue an unpaid invoice claim or arbitration "
            "when it alleges that a no-dues certificate was required "
            "before payment and was not voluntarily signed?"
        ),
        height=105,
        label_visibility="collapsed",
        key="research_question"
    )

    search_col, hint_col = st.columns([1, 3])

    with search_col:
        search_clicked = st.button(
            "Search the library",
            type="primary",
            use_container_width=True
        )

    with hint_col:
        st.caption(
            "Search covers the indexed public corpus. "
            "Client matter files are handled separately."
        )

    filters = {}

    if court_filter.strip():
        filters["court"] = court_filter.strip()

    if date_filter.strip():
        try:
            from datetime import date
            filters["decision_date_to"] = date.fromisoformat(
                date_filter.strip()
            ).isoformat()
        except ValueError:
            st.error("Date must use YYYY-MM-DD.")
            st.stop()

    if document_filter != "All":
        filters["document_type"] = document_filter

    if search_clicked:

        if not query.strip():
            st.warning("Enter a research question first.")
        else:
            try:
                with st.spinner("Searching source passages..."):
                    start = time.perf_counter()

                    if retrieval_method == "Hybrid":
                        results = hybrid_engine.search(
                            query, top_k=top_k, filters=filters or None
                        )
                    elif retrieval_method == "BM25 / Sparse":
                        results = sparse_engine.search(
                            query, top_k=top_k, filters=filters or None
                        )
                    else:
                        results = dense_engine.search(
                            query, top_k=top_k, filters=filters or None
                        )

                    elapsed = time.perf_counter() - start

                st.session_state["vaidh_results"] = results
                st.session_state["vaidh_query"] = query
                st.session_state["vaidh_method"] = retrieval_method
                st.session_state["vaidh_elapsed"] = elapsed

            except Exception as error:
                st.error("Search could not be completed.")
                st.exception(error)

    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)

    st.markdown(
        f'<div class="source-meta">INDEX STATUS Â· '
        f'{len(chunks):,} CHUNKS AVAILABLE</div>',
        unsafe_allow_html=True
    )

    if "vaidh_results" in st.session_state:

        results = st.session_state["vaidh_results"]
        searched_query = st.session_state["vaidh_query"]

        m1, m2, m3 = st.columns(3)

        m1.metric("Passages retrieved", len(results))
        m2.metric(
            "Retrieval time",
            f"{st.session_state['vaidh_elapsed']:.2f}s"
        )
        m3.metric("Method", st.session_state["vaidh_method"])

        st.markdown('<div class="rule"></div>', unsafe_allow_html=True)

        st.markdown('<div class="eyebrow">RESEARCH QUESTION</div>',
                    unsafe_allow_html=True)
        st.markdown(f"**{searched_query}**")

        st.markdown("### Evidence overview")

        if not results:
            st.warning(
                "No passages matched the selected query and filters."
            )
        else:
            st.markdown(
                '<div class="status-note">The passages below are '
                'retrieved evidence, not a final legal opinion. '
                'Check the original source before relying on them.</div>',
                unsafe_allow_html=True
            )

            st.markdown("### Ranked source passages")

            for rank, result in enumerate(results, start=1):

                title = result.get("title") or "Untitled source"
                court = result.get("court") or "Court not recorded"
                decision_date = result.get("decision_date") or "Date not recorded"
                doc_id = result.get("document_id", "Unavailable")
                chunk_id = result.get("chunk_id", "Unavailable")
                score = result.get("rrf_score", result.get("score", 0))

                with st.container(border=True):

                    st.markdown(
                        f'<div class="result-number">RESULT {rank:02d}</div>',
                        unsafe_allow_html=True
                    )

                    st.subheader(title)

                    st.markdown(
                        f'<div class="source-meta">{court} Â· '
                        f'{decision_date}</div>',
                        unsafe_allow_html=True
                    )

                    st.write(result.get("text", "Text unavailable."))

                    with st.expander("Source and ranking details"):
                        st.write("Document ID:", doc_id)
                        st.write("Chunk ID:", chunk_id)
                        st.write("Retrieval score:", score)

                        if result.get("bm25_rank") is not None:
                            st.write("BM25 rank:", result["bm25_rank"])

                        if result.get("dense_rank") is not None:
                            st.write("Dense rank:", result["dense_rank"])

                        if result.get("source_text_sha256"):
                            st.code(
                                result["source_text_sha256"],
                                language="text"
                            )


# =====================================================
# TAB 2 â€” CLIENT A MATTER REVIEW
# =====================================================

with matter_tab:

    st.markdown('<div class="eyebrow">02 / PRIVATE MATTER WORKSPACE</div>',
                unsafe_allow_html=True)

    st.header("Matter review")

    st.markdown(
        '<div class="lead">Inspect the supplied Client A documents '
        'and compare the extracted source text. This workspace uses '
        'the provided synthetic case files.</div>',
        unsafe_allow_html=True
    )

    matter_a = DATA / "matters" / "matter-a"

    petition = matter_a / "petition.pdf"
    response_v1 = matter_a / "response_v1.pdf"
    response_v2 = matter_a / "response_v2.pdf"

    st.markdown(
        '<div class="status-note">Matter A Â· Document review. '
        'The original source files remain unchanged.</div>',
        unsafe_allow_html=True
    )

    doc1, doc2 = st.columns(2)

    with doc1:
        with st.container(border=True):
            show_document("Petition", petition)

    with doc2:
        with st.container(border=True):
            show_document("Response â€” Version 1", response_v1)

    st.markdown("### Version history")

    version1, version2 = st.columns(2)

    with version1:
        with st.container(border=True):
            st.markdown("**Response Â· v1**")
            st.caption("Earlier response")
            if response_v1.exists():
                st.success("Source file available")
            else:
                st.error("Source file missing")

    with version2:
        with st.container(border=True):
            st.markdown("**Response Â· v2**")
            st.caption("Corrected response")
            if response_v2.exists():
                st.success("Source file available")
            else:
                st.warning("Corrected source file not found")

    st.markdown("### Inspect corrected response")

    with st.container(border=True):
        show_document("Response â€” Version 2", response_v2)

    st.caption(
        "This view extracts PDF text and lists detected currency "
        "expressions. It does not yet determine which party's "
        "payment assertion is factually correct."
    )



    st.markdown("### Payment assertion comparison")
    st.caption(
        "Amounts and dates below are extracted from party submissions. "
        "They are not independent proof of payment or judicial findings."
    )

    try:
        payment_data = extract_payment_comparison(matter_a)

        comparison_columns = st.columns(3)
        for column, label in zip(
            comparison_columns,
            ["Petition", "Response v1", "Response v2"]
        ):
            details = payment_data[label]
            with column:
                with st.container(border=True):
                    st.markdown(f"**{label}**")
                    st.metric("Amount asserted", details["amount"])
                    st.write("**Position:**", details["status"])
                    st.write("**Payment date:**", details["date"])

                    evidence = details.get("evidence")
                    if evidence:
                        with st.expander("View source evidence"):
                            st.caption(f"Source page: {evidence['page']}")
                            st.write(evidence["text"])
                    else:
                        st.warning("No matching evidence passage was extracted.")

        st.warning(
            "Version discrepancy: Response v1 states 28 March 2026, "
            "while corrected Response v2 states 30 March 2026. "
            "The supplied documents do not independently verify either date."
        )

    except Exception as exc:
        st.error(f"Could not generate payment comparison: {exc}")


# =====================================================

    st.markdown("---")
    st.markdown("### Evidence-grounded claim check")
    st.caption(
        "Check whether a specific statement is supported by its cited "
        "passage. A supported party assertion is not independent proof."
    )

    claim_input = st.text_area(
        "Claim to verify",
        placeholder="Example: The reply says that INR 480,000 was paid on 30 March 2026.",
        height=90,
        key="claim_check_input"
    )

    evidence_input = st.text_area(
        "Cited evidence passage",
        placeholder="Paste the exact passage from the source document...",
        height=130,
        key="claim_evidence_input"
    )

    source_choice = st.selectbox(
        "Evidence source",
        [
            "matter-a/petition.pdf",
            "matter-a/response_v1.pdf",
            "matter-a/response_v2.pdf",
            "matter-b/private_note.pdf"
        ],
        key="claim_source_choice"
    )

    if st.button("Assess claim", type="primary", key="assess_claim_button"):
        if not claim_input.strip() or not evidence_input.strip():
            st.warning("Enter both a claim and its cited evidence.")
        else:
            try:
                if source_choice.replace("\\", "/").lower().startswith("matter-b/"):
                    decision, explanation = assess_claim(
                        claim_input.strip(),
                        evidence_input.strip(),
                        source_choice,
                        active_matter="matter-a"
                    )
                    st.error("Cross-matter evidence access blocked.")
                    st.write("**Reason:**", explanation)

                else:
                    pdf_path = DATA / "matters" / source_choice
                    verified, verification_message = verify_evidence_in_source(
                        pdf_path,
                        evidence_input.strip()
                    )

                    if not verified:
                        st.error("Source verification failed.")
                        st.warning(verification_message)
                    else:
                        st.success(verification_message)

                        decision, explanation = assess_claim(
                            claim_input.strip(),
                            evidence_input.strip(),
                            source_choice,
                            active_matter="matter-a"
                        )

                        if decision == "supported":
                            st.success("Claim supported by the cited passage.")
                        elif decision == "unsupported":
                            st.error("Claim not supported by the cited passage.")
                        else:
                            st.warning("Manual review required.")

                        st.write("**Reason:**", explanation)

                st.info(
                    "This is an evidence-screening aid. It does not "
                    "establish the truth of a party's assertion or replace "
                    "legal review."
                )
            except Exception as exc:
                st.error(f"Claim assessment failed: {exc}")



# =====================================================
# TAB 3 — MEETING INTELLIGENCE
# =====================================================

@st.cache_resource
def load_meeting_model():
    model_path = ARTIFACTS / "meeting_span_classifier.joblib"
    if not model_path.exists():
        raise FileNotFoundError("Meeting classifier model not found.")
    return joblib.load(model_path)


with meeting_tab:

    st.markdown(
        '<div class="eyebrow">03 / MEETING INTELLIGENCE</div>',
        unsafe_allow_html=True
    )

    st.header("Classify meeting statements")

    st.markdown(
        '<div class="lead">Identify actions, decisions, deadlines, '
        'legal references and other meaningful meeting statements.</div>',
        unsafe_allow_html=True
    )

    st.info(
        "Enter one statement per line. The classifier predicts one "
        "primary category for each non-empty line."
    )

    meeting_text = st.text_area(
        "Meeting statements",
        placeholder=(
            "I will submit the documents by 10 June 2026.\n"
            "The meeting is scheduled for 15 June 2026 at 2 PM.\n"
            "Which section of the Act applies here?"
        ),
        height=220,
        key="meeting_classifier_input"
    )

    if st.button(
        "Classify statements",
        type="primary",
        key="classify_meeting_button"
    ):
        statements = [
            line.strip()
            for line in meeting_text.splitlines()
            if line.strip()
        ]

        if not statements:
            st.warning("Enter at least one meeting statement.")
        else:
            try:
                model = load_meeting_model()
                predictions = model.predict(statements)

                st.markdown("### Classification results")
                st.caption(
                    f"{len(statements)} statement(s) classified."
                )

                for number, (statement, label) in enumerate(
                    zip(statements, predictions), start=1
                ):
                    with st.container(border=True):
                        st.markdown(f"**Statement {number}**")
                        st.write(statement)
                        st.success(f"Predicted category: {label}")

                st.warning(
                    "These are machine-generated predictions from a "
                    "TF-IDF and Logistic Regression baseline. Review "
                    "the original meeting context before relying on "
                    "any classification."
                )

            except Exception as exc:
                st.error(f"Meeting classification failed: {exc}")

# TAB 3 — ABOUT
# =====================================================

with about_tab:

    st.markdown('<div class="eyebrow">03 / SYSTEM OVERVIEW</div>',
                unsafe_allow_html=True)

    st.header("Built for evidence-led legal research")

    st.markdown(
        "Vaidh is a local legal research prototype designed to help "
        "legal professionals explore a large corpus, identify relevant "
        "passages and inspect matter documents."
    )

    st.markdown("### Retrieval architecture")

    architecture = [
        ("Sparse retrieval", "BM25 lexical matching"),
        ("Dense retrieval", "Sentence Transformer embeddings"),
        ("Hybrid retrieval", "Reciprocal Rank Fusion"),
        ("Evidence", "Document and chunk identifiers")
    ]

    for name, description in architecture:
        with st.container(border=True):
            st.markdown(f"**{name}**")
            st.caption(description)

    st.markdown("### Corpus")

    c1, c2, c3 = st.columns(3)
    c1.metric("Documents", "244")
    c2.metric("Words", "1 million")
    c3.metric("Indexed chunks", f"{len(chunks):,}")

    st.markdown("### Important limitation")

    st.warning(
        "Vaidh is a research prototype. Retrieval scores are not "
        "legal confidence scores. Extracted text and legal propositions "
        "must be checked against original documents and authoritative "
        "sources."
    )


# =====================================================
# FOOTER
# =====================================================

st.markdown('<div class="rule"></div>', unsafe_allow_html=True)

st.markdown(
    '<div class="source-meta" style="text-align:center;">'
    'VAIDH Â· LEGAL INTELLIGENCE WORKSPACE Â· LOCAL PROTOTYPE'
    '</div>',
    unsafe_allow_html=True
)











