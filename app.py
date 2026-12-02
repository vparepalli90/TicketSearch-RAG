"""
TicketSearch — Streamlit UI for the ticket assistant.

Run from the repo root:
    streamlit run app.py
"""

import html
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st

from assistant.engine import Answer, TicketAssistant
from shared.utils import CHAT_MODEL, EMBEDDING_MODEL, require_api_key

st.set_page_config(page_title="TicketSearch", page_icon="assets/favicon.svg", layout="centered")
st.markdown(f"<style>{(Path(__file__).parent / 'assets' / 'style.css').read_text()}</style>",
            unsafe_allow_html=True)

EXAMPLES = [
    "Users stuck in an SSO redirect loop",
    "Nightly ETL keeps timing out",
    "Intermittent 502 errors at peak",
    "Why did our BigQuery bill spike?",
    "SQL Server deadlocks, error 1205",
]

STATUS = {
    "generated": ("Generated", "s-generated"),
    "cache:exact": ("Cached · exact", "s-exact"),
    "cache:lexical": ("Cached · lexical", "s-lexical"),
    "cache:semantic": ("Cached · semantic", "s-semantic"),
    "refused": ("No match", "s-refused"),
}


# --------------------------------------------------------------------- setup
@st.cache_resource(show_spinner="Indexing tickets…")
def get_assistant() -> TicketAssistant:
    return TicketAssistant()


try:
    require_api_key()
except SystemExit:
    st.error("OPENAI_API_KEY is not set. Copy `.env.example` to `.env` in the repo root and add your key.")
    st.stop()

assistant = get_assistant()
st.session_state.setdefault("history", [])


# ------------------------------------------------------------------- helpers
def fmt_ms(seconds: float) -> str:
    return f"{seconds * 1000:,.0f} ms" if seconds < 1 else f"{seconds:,.1f} s"


def render_citations(text: str) -> str:
    return re.sub(r"\[(TICK-\d+)\]", r'<span class="cite">\1</span>', text)


GREEN, YELLOW = (0x3F, 0x7A, 0x3A), (0xB8, 0x90, 0x1A)   # most → least relevant


def relevance_color(rel: float, lo: float, hi: float) -> str:
    """Blend from green (highest relevance in this answer) to yellow (lowest)."""
    t = 0.0 if hi - lo < 1e-9 else (hi - rel) / (hi - lo)
    r, g, b = (round(a + (b_ - a) * t) for a, b_ in zip(GREEN, YELLOW))
    return f"#{r:02X}{g:02X}{b:02X}"


def ticket_card(src: dict, color: str) -> str:
    # Built as one unindented string: blank or indented lines would make
    # Markdown render part of the HTML as a code block.
    e = html.escape
    rel = max(0.0, min(1.0, float(src.get("relevance", 0))))
    prio = src["priority"].lower()
    kw = '<span class="tag">keyword match</span>' if src.get("keyword_match") else ""
    return "".join([
        '<div class="ticket"><div class="t-head">',
        '<div class="t-main">',
        f'<div class="row1"><span class="tid" style="color:{color}">{e(src["ticket_id"])}</span>',
        f'<span class="title">{e(src["title"])}</span></div>',
        f'<div class="tags"><span class="tag">{e(src["category"])}</span>{kw}</div>',
        '</div>',
        '<div class="t-side">',
        f'<div class="t-facts"><span class="tag p-{prio}">{e(src["priority"])}</span>',
        f'<span class="date">{e(src["created_date"])}</span></div>',
        f'<div class="rel">relevance {rel:.2f}<span class="bar">',
        f'<i style="width:{rel * 100:.0f}%;background:{color}"></i></span></div>',
        '</div></div>',
        '<details><summary>Problem and resolution</summary><dl>',
        f'<dt>Problem</dt><dd>{e(src["description"])}</dd>',
        f'<dt>Resolution</dt><dd>{e(src["resolution"])}</dd>',
        '</dl></details></div>',
    ])


def meta_line(ans: Answer) -> str:
    label, css = STATUS[ans.origin]
    parts = [f'<span class="status {css}">{label}</span>']
    if ans.cache_score is not None and ans.origin != "cache:exact":
        parts.append(f"<span>match {ans.cache_score:.2f}</span>")
    if ans.origin.startswith("cache"):
        parts.append(f"<span>{ans.chat_tokens + ans.embedding_tokens:,} tokens used</span>")
        parts.append(f"<span>{ans.tokens_saved:,} saved</span>")
    else:
        parts.append(f"<span>{ans.chat_tokens + ans.embedding_tokens:,} tokens</span>")
    parts.append(f"<span>{fmt_ms(ans.seconds)}</span>")
    return f'<div class="meta">{"".join(parts)}</div>'


def render_answer(ans: Answer, key: str) -> None:
    st.markdown(meta_line(ans), unsafe_allow_html=True)
    variant = {"cache:semantic": "semantic", "refused": "refused"}.get(
        ans.origin, "cached" if ans.origin.startswith("cache") else "generated")
    with st.container(border=True, key=f"{key}_{variant}"):
        st.markdown(render_citations(ans.text), unsafe_allow_html=True)
        if ans.matched_question and ans.origin != "cache:exact":
            st.markdown(f'<p class="matched">Reused the answer to “{html.escape(ans.matched_question)}”</p>',
                        unsafe_allow_html=True)
    if ans.sources:
        n = len(ans.sources)
        st.markdown(f'<div class="section-label">From {n} ticket{"s" if n != 1 else ""}</div>',
                    unsafe_allow_html=True)
        rels = [float(s.get("relevance", 0)) for s in ans.sources]
        lo, hi = min(rels), max(rels)
        st.markdown("".join(ticket_card(s, relevance_color(r, lo, hi)) for s, r in zip(ans.sources, rels)),
                    unsafe_allow_html=True)


# ------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown('<div class="side-h">Scope</div>', unsafe_allow_html=True)
    category = st.selectbox("Category", ["All categories"] + assistant.categories,
                            label_visibility="collapsed")
    category = None if category == "All categories" else category

    st.markdown('<div class="side-h">Answer cache</div>', unsafe_allow_html=True)
    use_cache = st.toggle("Reuse answers to similar questions", value=True)
    assistant.cache.lexical_threshold = st.slider(
        "Lexical match threshold", 0.70, 1.00, 0.85, 0.01,
        help="Same words, different order or phrasing. Costs no tokens.")
    assistant.cache.semantic_threshold = st.slider(
        "Semantic match threshold", 0.80, 1.00, 0.92, 0.01,
        help="Same meaning, different words. Costs one small embedding call. "
             "Lower values reuse more answers but risk wrong matches.")

    stats_slot = st.empty()       # filled in after the question is answered,
    recent_slot = st.empty()      # so the numbers include this run
    st.write("")
    if st.button("Clear cache", use_container_width=True):
        assistant.cache.clear()
        st.session_state.history = []
        st.rerun()

    st.markdown(f'<p class="footnote">{len(assistant.tickets)} tickets indexed<br>'
                f'{CHAT_MODEL} · {EMBEDDING_MODEL}<br>'
                'Cache resets when tickets or models change.</p>', unsafe_allow_html=True)


# ---------------------------------------------------------------------- main
st.markdown("""
<div class="masthead">
  <p class="kicker">Knowledge Base</p>
  <h1>Ticket History</h1>
  <p>Answers come only from resolved tickets,
     with the ticket IDs they're based on.</p>
</div>""", unsafe_allow_html=True)

with st.form("ask", clear_on_submit=False, border=False):
    col_q, col_b = st.columns([5, 1], vertical_alignment="bottom")
    question = col_q.text_input("Question", placeholder="e.g. Users get logged out after a password reset",
                                label_visibility="collapsed")
    submitted = col_b.form_submit_button("Search", type="primary", use_container_width=True)

st.markdown('<p class="try-label">Or try one of these</p>', unsafe_allow_html=True)
example = st.pills("Examples", EXAMPLES, label_visibility="collapsed", key="example")

query = question.strip() if submitted and question.strip() else None
if not query and example and st.session_state.get("_last_example") != example:
    query = example
st.session_state["_last_example"] = example

if query:
    with st.spinner("Searching tickets…"):
        try:
            ans = assistant.ask(query, category=category, use_cache=use_cache)
        except Exception as exc:  # surface API errors without a stack trace
            st.error(f"Something went wrong talking to OpenAI: {exc}")
            st.stop()
    st.session_state.history.insert(0, (query, ans))

if st.session_state.history:
    latest_q, latest = st.session_state.history[0]
    st.markdown(f'<div class="section-label">Question</div><p class="history-q">{html.escape(latest_q)}</p>',
                unsafe_allow_html=True)
    render_answer(latest, "answer")

    earlier = st.session_state.history[1:6]
    if earlier:
        st.markdown('<div class="section-label">Earlier this session</div>', unsafe_allow_html=True)
        for i, (q, a) in enumerate(earlier):
            label, _ = STATUS[a.origin]
            with st.expander(f"{q}  ·  {label.lower()}"):
                st.markdown(render_citations(a.text), unsafe_allow_html=True)
                if a.sources:
                    st.caption("Sources: " + ", ".join(s["ticket_id"] for s in a.sources))


# ----------------------------------------------------------- sidebar stats
s = assistant.cache.stats()
stats_slot.markdown(f"""
<table class="ledger">
  <tr><td>Stored answers</td><td class="v">{s.entries}</td></tr>
  <tr><td>Lookups</td><td class="v">{s.lookups}</td></tr>
  <tr><td>Tokens saved</td><td class="v">{s.tokens_saved:,}</td></tr>
</table>""", unsafe_allow_html=True)

recent = assistant.cache.recent(6)
if recent:
    items = "".join(f'<li>{html.escape(q)} <span class="n">×{h}</span></li>' for q, h in recent)
    recent_slot.markdown(f'<div class="side-h">Recently cached</div><ul class="recent">{items}</ul>',
                         unsafe_allow_html=True)
