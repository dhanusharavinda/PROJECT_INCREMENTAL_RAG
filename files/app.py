"""
Incremental RAG on Microsoft Fabric, showcase app.

Single-page Streamlit site: pitches the project, shows how data flows with a
worked example, and runs a LIVE hybrid-RAG Q&A over an exported Gold snapshot.

Run locally:
    pip install -r requirements.txt
    python -m streamlit run app.py
"""

import os
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Incremental RAG on Microsoft Fabric",
    page_icon="*",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ----------------------------------------------------------------------------
# Styling, warm cream palette with ink text and a clay accent
# ----------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:wght@400;500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');
:root {
    --bg: #F4F0E6;
    --panel: #FBF8F0;
    --panel-2: #EFE9DA;
    --ink: #232019;
    --muted: #7A7362;
    --accent: #B5502E;
    --accent-soft: #D98A5E;
    --line: #E0D8C6;
    --wire-line: #C7BCA1;
}
.stApp { background: var(--bg); }
.main .block-container { max-width: 1060px; padding-top: 2.5rem; padding-bottom: 4rem; }
html, body, [class*="css"] { font-family: 'Inter', sans-serif; color: var(--ink); }
h1, h2, h3, h4 { font-family: 'Fraunces', serif; color: var(--ink); letter-spacing: -0.01em; }

/* Safety net: never let native text render light on the cream background */
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li { color: var(--ink); }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * { color: var(--muted) !important; }

.eyebrow {
    font-family: 'JetBrains Mono', monospace; font-size: 0.76rem;
    letter-spacing: 0.16em; text-transform: uppercase; color: var(--accent);
    margin-bottom: 1.1rem;
}
.hero-title {
    font-family: 'Fraunces', serif; font-weight: 600; font-size: 3.3rem;
    line-height: 1.06; letter-spacing: -0.02em; margin: 0 0 1.1rem 0;
}
.hero-title .accent { color: var(--accent); font-style: italic; }
.hero-sub { font-size: 1.12rem; color: var(--muted); max-width: 640px; line-height: 1.6; }

.flow {
    display: flex; align-items: stretch; gap: 0; margin: 2.4rem 0 0.6rem 0;
    font-family: 'JetBrains Mono', monospace; font-size: 0.88rem;
    border: 1px solid var(--line); border-radius: 12px; overflow: hidden;
    background: var(--panel);
}
.flow .node { flex: 1; padding: 1.05rem 0.9rem; border-right: 1px solid var(--line); text-align: center; }
.flow .node:last-child { border-right: none; }
.flow .node .k { color: var(--accent); font-weight: 500; display: block; margin-bottom: 0.25rem; }
.flow .node .v { color: var(--muted); font-size: 0.76rem; }

.section-label {
    font-family: 'JetBrains Mono', monospace; font-size: 0.74rem;
    letter-spacing: 0.15em; text-transform: uppercase; color: var(--accent);
    margin: 3.2rem 0 0.4rem 0;
}
h2.section-title { font-size: 2rem; font-weight: 600; margin: 0 0 1.4rem 0; }

.step { background: var(--panel); border: 1px solid var(--line); border-radius: 12px; padding: 1.4rem 1.5rem; height: 100%; }
.step .num { font-family: 'JetBrains Mono', monospace; color: var(--accent); font-size: 0.82rem; margin-bottom: 0.6rem; }
.step h4 { font-size: 1.12rem; margin: 0 0 0.45rem 0; }
.step p { color: var(--muted); font-size: 0.92rem; line-height: 1.55; margin: 0; }

.stat { border-left: 2px solid var(--accent); padding-left: 1rem; }
.stat .big { font-family: 'Fraunces', serif; font-size: 2.1rem; font-weight: 700; color: var(--ink); }
.stat .lbl { color: var(--muted); font-size: 0.85rem; }

.trace { background: var(--panel); border: 1px solid var(--line); border-radius: 12px; padding: 0.4rem 0; margin-top: 0.6rem; }
.trace .row { display: flex; gap: 1rem; padding: 0.9rem 1.4rem; border-bottom: 1px solid var(--line); }
.trace .row:last-child { border-bottom: none; }
.trace .stage { font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; color: var(--accent); min-width: 82px; padding-top: 0.15rem; letter-spacing: 0.08em; }
.trace .body { color: var(--ink); font-size: 0.92rem; line-height: 1.5; }
.trace .body code { background: var(--panel-2); padding: 0.1rem 0.35rem; border-radius: 4px; font-family: 'JetBrains Mono', monospace; font-size: 0.82rem; }
.trace .body .m { color: var(--muted); }

.answer { background: var(--panel); color: var(--ink); border: 1px solid var(--line); border-left: 3px solid var(--accent); border-radius: 10px; padding: 1.3rem 1.5rem; margin-top: 1rem; line-height: 1.6; white-space: pre-wrap; }
.chip { display: inline-block; font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; color: var(--muted); background: var(--panel-2); border: 1px solid var(--line); border-radius: 6px; padding: 0.25rem 0.6rem; margin: 0.2rem 0.3rem 0.2rem 0; }

.ask-help { color: var(--muted); font-size: 0.95rem; max-width: 560px; margin: 0.1rem 0 1.4rem 0; line-height: 1.55; }
.stTextInput input {
    background: var(--panel) !important; color: var(--ink) !important;
    border: 1px solid var(--line) !important; border-radius: 12px !important;
    padding: 0.85rem 1.05rem !important; font-size: 1.02rem !important;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
}
.stTextInput input::placeholder { color: var(--muted) !important; opacity: 0.7; }
.stTextInput input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(181, 80, 46, 0.12) !important;
}
.stButton button { background: var(--accent) !important; color: #FBF8F0 !important; border: none !important; border-radius: 10px !important; font-weight: 600 !important; font-family: 'Inter', sans-serif !important; padding: 0.65rem 1.4rem !important; letter-spacing: 0.01em; }
.stButton button:hover { background: var(--accent-soft) !important; }
/* Example prompts -> quiet pill chips */
div[data-testid="column"] .stButton button {
    background: transparent !important; color: var(--muted) !important;
    border: 1px solid var(--line) !important; border-radius: 999px !important;
    font-weight: 500 !important; font-size: 0.82rem !important;
    padding: 0.38rem 0.9rem !important;
}
div[data-testid="column"] .stButton button:hover { border-color: var(--accent) !important; color: var(--accent) !important; background: rgba(255,255,255,0.5) !important; }

/* Glass "ask" bubble (the st.form) */
[data-testid="stForm"] {
    position: relative; overflow: hidden;
    border-radius: 24px !important;
    padding: 1.4rem 1.5rem !important;
    background: linear-gradient(135deg, rgba(255,255,255,0.72), rgba(251,248,240,0.40)) !important;
    -webkit-backdrop-filter: blur(16px) saturate(150%);
    backdrop-filter: blur(16px) saturate(150%);
    border: 1px solid rgba(255,255,255,0.7) !important;
    box-shadow: 0 14px 44px rgba(120,90,50,0.16), inset 0 1px 0 rgba(255,255,255,0.85) !important;
}
/* soft warm + cool glow so the frosted glass has something to blur over */
[data-testid="stForm"]::before {
    content: ""; position: absolute; z-index: 0; pointer-events: none;
    width: 360px; height: 360px; right: -70px; top: -150px;
    background: radial-gradient(circle, rgba(217,138,94,0.42), transparent 68%); filter: blur(16px);
}
[data-testid="stForm"]::after {
    content: ""; position: absolute; z-index: 0; pointer-events: none;
    width: 320px; height: 320px; left: -100px; bottom: -170px;
    background: radial-gradient(circle, rgba(61,90,152,0.22), transparent 68%); filter: blur(20px);
}
[data-testid="stForm"] > div { position: relative; z-index: 1; }
/* input inside the bubble reads as frosted glass */
[data-testid="stForm"] .stTextInput input {
    background: rgba(255,255,255,0.55) !important;
    border: 1px solid rgba(255,255,255,0.85) !important;
    box-shadow: inset 0 1px 2px rgba(120,90,50,0.06) !important;
}
[data-testid="stForm"] .stTextInput input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(181,80,46,0.14) !important;
}
/* submit button: soft raised accent, matches input height via bottom-aligned column */
[data-testid="stFormSubmitButton"] button {
    background: var(--accent) !important; color: #FBF8F0 !important; border: none !important;
    border-radius: 12px !important; font-weight: 600 !important; font-family: 'Inter', sans-serif !important;
    padding: 0.85rem 1.4rem !important; box-shadow: 0 6px 16px rgba(181,80,46,0.28) !important;
}
[data-testid="stFormSubmitButton"] button:hover { background: var(--accent-soft) !important; box-shadow: 0 8px 20px rgba(181,80,46,0.34) !important; }

/* each Altair chart sits on its own soft card */
[data-testid="stVegaLiteChart"] {
    background: var(--panel); border: 1px solid var(--line);
    border-radius: 14px; padding: 1.1rem 1.2rem 0.7rem;
}

/* Power BI screenshot: framed + rounded. Its size is constrained by the
   centred column it sits in (below), not by CSS, so it never upscales. */
div[class*="stImage"] img, [data-testid="stImage"] img {
    border: 1px solid var(--line); border-radius: 12px; height: auto;
}
.pbi-note {
    display: flex; align-items: baseline; gap: 0.55rem; flex-wrap: wrap;
    font-size: 0.82rem; color: var(--muted); line-height: 1.5;
    background: var(--panel-2); border: 1px solid var(--line);
    border-left: 3px solid var(--accent); border-radius: 8px;
    padding: 0.6rem 0.9rem; margin-bottom: 0.8rem;
}
.pbi-note b {
    font-family: 'JetBrains Mono', monospace; font-size: 0.7rem;
    letter-spacing: 0.1em; text-transform: uppercase; color: var(--accent); font-weight: 600;
}
.pbi-note code { background: var(--panel); padding: 0.05rem 0.35rem; border-radius: 4px; font-family: 'JetBrains Mono', monospace; font-size: 0.76rem; color: var(--ink); }

/* Wireframe: how the data flows */
.wire { display: flex; align-items: stretch; flex-wrap: wrap; gap: 0.45rem; margin: 1.7rem 0 0.5rem 0; }
.wire-stage { flex: 1 1 148px; min-width: 148px; display: flex; flex-direction: column; gap: 0.5rem; }
.wire-tag { font-family: 'JetBrains Mono', monospace; font-size: 0.68rem; letter-spacing: 0.14em; color: var(--accent); font-weight: 600; }
.wire-box {
    border: 1.4px dashed var(--wire-line); border-radius: 9px; background: var(--panel);
    padding: 0.7rem 0.75rem; flex: 1; min-height: 78px;
    font-family: 'JetBrains Mono', monospace; font-size: 0.7rem; color: var(--ink);
    display: flex; flex-direction: column; gap: 0.28rem;
}
.wire-box .wl { color: var(--muted); border-bottom: 1px dashed var(--wire-line); padding-bottom: 0.32rem; margin-bottom: 0.12rem; }
.wire-box .wc { color: var(--ink); line-height: 1.4; word-break: break-word; }
.wire-arrow { align-self: center; color: var(--accent); font-family: 'JetBrains Mono', monospace; font-size: 1.05rem; padding: 0 0.05rem; }
.wire-cap { font-size: 0.74rem; color: var(--muted); line-height: 1.42; font-family: 'Inter', sans-serif; }
.wire-cap code { background: var(--panel-2); padding: 0.05rem 0.32rem; border-radius: 4px; font-family: 'JetBrains Mono', monospace; font-size: 0.7rem; color: var(--accent); }
.wrow { display: flex; justify-content: space-between; gap: 0.5rem; padding: 0.12rem 0; }
.wrow.wnew { color: var(--accent); font-weight: 500; }
.wire-chunks { flex-direction: row; flex-wrap: wrap; gap: 0.32rem; align-content: flex-start; }
.chunkbox { border: 1px dashed var(--wire-line); border-radius: 5px; padding: 0.22rem 0.4rem; font-size: 0.66rem; color: var(--muted); }
.chunkbox.new { border-color: var(--accent); color: var(--accent); }
.wire-qa .qk, .wire-qa .ak { display: inline-block; width: 1.15rem; color: var(--accent); font-weight: 700; }
@media (max-width: 760px) {
    .wire { flex-direction: column; }
    .wire-arrow { transform: rotate(90deg); align-self: flex-start; margin: 0.1rem 0 0.1rem 0.6rem; }
    .wire-stage { min-width: 0; }
}

.divider { height: 1px; background: var(--line); margin: 2.8rem 0; border: none; }
#MainMenu, header, footer { visibility: hidden; }
.foot { color: var(--muted); font-size: 0.84rem; font-family: 'JetBrains Mono', monospace; }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Data + model (cached)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_model():
    from sentence_transformers import SentenceTransformer
    # Prefer the model cached locally in ../minilm-local (offline, faster, no
    # download). Fall back to the Hub name if that folder isn't shipped.
    local = os.path.join(os.path.dirname(__file__), "..", "minilm-local")
    if os.path.isdir(local):
        return SentenceTransformer(local)
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_data(show_spinner=False)
def load_data():
    base = os.path.join(os.path.dirname(__file__), "data")
    suppliers = pd.read_parquet(os.path.join(base, "gold_suppliers.parquet"))
    chunks = pd.read_parquet(os.path.join(base, "gold_chunks.parquet"))
    vectors = np.array(chunks["embedding"].tolist())
    return suppliers, chunks, vectors

def get_client():
    from openai import OpenAI
    key = st.secrets.get("OPENAI_API_KEY", os.environ.get("OPENAI_API_KEY"))
    return OpenAI(api_key=key) if key else None

# ----------------------------------------------------------------------------
# Charts, warm palette on transparent cream. The two-series colour pair
# (clay / indigo) is validated colour-blind safe; single-series charts use clay.
# ----------------------------------------------------------------------------
C_CLAY = "#B5502E"
C_INDIGO = "#3D5A98"
C_INK = "#232019"
C_MUTED = "#7A7362"
C_LINE = "#E0D8C6"
C_BG = "#F4F0E6"

def style_chart(chart, height=240):
    return (
        chart.properties(height=height, background="transparent")
        .configure_view(strokeWidth=0)
        .configure_axis(
            labelColor=C_MUTED, titleColor=C_MUTED,
            labelFont="Inter", titleFont="Inter",
            labelFontSize=11, titleFontSize=11, titlePadding=10,
            gridColor=C_LINE, gridOpacity=0.6, domainColor=C_LINE, tickColor=C_LINE,
        )
        .configure_legend(
            labelColor=C_INK, labelFont="Inter",
            symbolType="circle", labelFontSize=12, orient="top",
        )
        .configure_title(
            color=C_INK, font="Fraunces", fontSize=16, fontWeight=600, anchor="start",
            subtitleColor=C_MUTED, subtitleFont="Inter", subtitleFontSize=11.5, subtitlePadding=4,
        )
    )

def retrieve(question, model, chunks, vectors, top_k=3):
    q = model.encode([question])[0]
    sims = vectors @ q / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(q))
    idx = sims.argsort()[::-1][:top_k]
    return chunks.iloc[idx]

def answer_question(question, model, suppliers, chunks, vectors, client):
    retrieved = retrieve(question, model, chunks, vectors)
    parts = []
    for _, r in retrieved.iterrows():
        sup = suppliers[suppliers["supplier_id"] == r["supplier_id"]]
        if len(sup) == 0:
            continue
        sup = sup.iloc[0]
        parts.append(
            f"[{r['company_name']}]\n"
            f"Document: {r['chunk_text']}\n"
            f"On-time delivery: {sup['on_time_delivery_pct']}%\n"
            f"Quality acceptance: {sup['quality_acceptance_pct']}%\n"
            f"Certifications: {sup['certifications']}\n"
            f"Region: {sup['region']}"
        )
    context = "\n\n".join(parts)
    prompt = f"Answer using only the supplier information below.\n\n{context}\n\nQuestion: {question}"
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content, retrieved

# ----------------------------------------------------------------------------
# Session state, so the Q&A survives reruns (fixes "Ask does nothing")
# ----------------------------------------------------------------------------
if "question" not in st.session_state:
    st.session_state.question = ""

def set_question(q):
    st.session_state.question = q

# ----------------------------------------------------------------------------
# HERO
# ----------------------------------------------------------------------------
st.markdown('<div class="eyebrow">Microsoft Fabric // Delta Lake // Retrieval-Augmented Generation</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-title">Ask your supplier data<br>in <span class="accent">plain language.</span></div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="hero-sub">An incremental RAG pipeline on Microsoft Fabric that turns raw supplier '
    'records and documents into answers. It pairs semantic search over document text with exact '
    'structured metrics, and re-processes only what changed on every run.</div>',
    unsafe_allow_html=True,
)

st.markdown("""
<div class="flow">
  <div class="node"><span class="k">RAW</span><span class="v">JSON in OneLake</span></div>
  <div class="node"><span class="k">BRONZE</span><span class="v">Delta MERGE</span></div>
  <div class="node"><span class="k">SILVER</span><span class="v">clean, chunk</span></div>
  <div class="node"><span class="k">GOLD</span><span class="v">embed, vectors</span></div>
  <div class="node"><span class="k">RAG</span><span class="v">retrieve, answer</span></div>
</div>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# LIVE Q&A
# ----------------------------------------------------------------------------
st.markdown('<div class="section-label">Live demo</div>', unsafe_allow_html=True)
st.markdown('<h2 class="section-title">Ask the data</h2>', unsafe_allow_html=True)

# The glass "ask" bubble: one search field plus submit, grouped in a form so
# pressing Enter also asks.
with st.form("ask_form", border=True):
    q_col, btn_col = st.columns([6, 1.4], vertical_alignment="bottom")
    q_col.text_input(
        "Your question",
        key="question",
        placeholder="Which ISO-certified suppliers deliver on time above 90 percent?",
        label_visibility="collapsed",
    )
    submitted = btn_col.form_submit_button("Ask", type="primary", width="stretch")

# Quiet example prompts under the bubble; a click fills the field above.
examples = [
    ("Quality and delivery", "Which suppliers have strong quality certifications and their delivery rates?"),
    ("Reliable for packaging", "Find reliable suppliers for packaging."),
    ("Capable of big orders", "Which suppliers look capable for large orders?"),
]
ex_cols = st.columns([1.6, 1.6, 1.6, 3])  # trailing spacer keeps the pills compact
for c, (label, full) in zip(ex_cols, examples):
    c.button(label, width="stretch", on_click=set_question, args=(full,))

if submitted:
    q = st.session_state.question.strip()
    if not q:
        st.warning("Type a question or pick an example.")
    else:
        client = get_client()
        if client is None:
            st.error("No OpenAI key found. Add OPENAI_API_KEY to .streamlit/secrets.toml.")
        else:
            try:
                with st.spinner("Retrieving and reasoning"):
                    model = load_model()
                    suppliers, chunks, vectors = load_data()
                    ans, retrieved = answer_question(q, model, suppliers, chunks, vectors, client)
                st.markdown(f'<div class="answer">{ans}</div>', unsafe_allow_html=True)
                chips = "".join(
                    f'<span class="chip">{r.company_name} // {r.doc_type}</span>'
                    for r in retrieved.itertuples()
                )
                st.markdown(f'<div style="margin-top:0.8rem;">{chips}</div>', unsafe_allow_html=True)
                st.caption("Retrieved chunks used to ground the answer. Nothing comes from model memory.")

                # Back the answer with the retrieved suppliers' real metrics.
                rows, seen = [], set()
                for r in retrieved.itertuples():
                    if r.supplier_id in seen:
                        continue
                    sup = suppliers[suppliers["supplier_id"] == r.supplier_id]
                    if len(sup) == 0:
                        continue
                    seen.add(r.supplier_id)
                    s = sup.iloc[0]
                    rows.append({
                        "Supplier": r.company_name,
                        "On-time delivery": float(s["on_time_delivery_pct"]),
                        "Quality acceptance": float(s["quality_acceptance_pct"]),
                    })
                if rows:
                    long = pd.DataFrame(rows).melt("Supplier", var_name="Metric", value_name="Percent")
                    bar = (
                        alt.Chart(long)
                        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                        .encode(
                            x=alt.X("Supplier:N", title=None, axis=alt.Axis(labelAngle=0, labelLimit=150)),
                            xOffset="Metric:N",
                            y=alt.Y("Percent:Q", title="Percent", scale=alt.Scale(domain=[0, 100])),
                            color=alt.Color(
                                "Metric:N",
                                scale=alt.Scale(
                                    domain=["On-time delivery", "Quality acceptance"],
                                    range=[C_CLAY, C_INDIGO],
                                ),
                                legend=alt.Legend(title=None),
                            ),
                            tooltip=["Supplier", "Metric", alt.Tooltip("Percent:Q", format=".1f")],
                        )
                        .properties(title=alt.TitleParams(
                            "Retrieved suppliers, by the numbers",
                            subtitle="Structured metrics joined to the chunks above",
                        ))
                    )
                    st.altair_chart(style_chart(bar, 260), width="stretch")
            except FileNotFoundError:
                st.error("Data files not found. Put gold_suppliers.parquet and gold_chunks.parquet in the data/ folder.")
            except Exception as e:
                st.error(f"Something went wrong: {e}")

st.markdown('<hr class="divider">', unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# HOW THE DATA FLOWS, worked example with real data
# ----------------------------------------------------------------------------
st.markdown('<div class="section-label">How the data flows</div>', unsafe_allow_html=True)
st.markdown('<h2 class="section-title">One record, traced end to end</h2>', unsafe_allow_html=True)
st.markdown(
    '<p class="ask-help">A single supplier datasheet, sketched as it moves through each layer, '
    'from raw JSON to a grounded answer.</p>',
    unsafe_allow_html=True,
)

st.markdown("""
<div class="wire">

  <div class="wire-stage">
    <div class="wire-tag">RAW</div>
    <div class="wire-box">
      <div class="wl">apex_datasheet.json</div>
      <div class="wc">{ "company": "Apex&nbsp;Fabrication",</div>
      <div class="wc">&nbsp;&nbsp;"doc": "ISO&nbsp;9001, ISO&nbsp;45001&hellip;" }</div>
    </div>
    <div class="wire-cap">A supplier drops a datasheet. It lands as JSON in OneLake.</div>
  </div>

  <div class="wire-arrow">&rarr;</div>

  <div class="wire-stage">
    <div class="wire-tag">BRONZE</div>
    <div class="wire-box">
      <div class="wl">delta table</div>
      <div class="wrow wnew"><span>apex_01</span><span>upsert</span></div>
      <div class="wrow"><span>merid_04</span><span>skip</span></div>
    </div>
    <div class="wire-cap"><code>MERGE</code> on <code>document_id</code>: insert &middot; update &middot; skip.</div>
  </div>

  <div class="wire-arrow">&rarr;</div>

  <div class="wire-stage">
    <div class="wire-tag">SILVER</div>
    <div class="wire-box wire-chunks">
      <span class="chunkbox">chunk_0</span>
      <span class="chunkbox">chunk_1</span>
      <span class="chunkbox new">chunk_2</span>
    </div>
    <div class="wire-cap">Cleaned &amp; split into chunks with deterministic IDs.</div>
  </div>

  <div class="wire-arrow">&rarr;</div>

  <div class="wire-stage">
    <div class="wire-tag">GOLD</div>
    <div class="wire-box">
      <div class="wl">chunk_2 &middot; 384-d</div>
      <div class="wc">[ 0.12, &minus;0.04,</div>
      <div class="wc">&nbsp;&nbsp;0.88, 0.31, &hellip; ]</div>
    </div>
    <div class="wire-cap">Only <span style="color:var(--accent)">new</span> chunks get embedded.</div>
  </div>

  <div class="wire-arrow">&rarr;</div>

  <div class="wire-stage">
    <div class="wire-tag">RAG</div>
    <div class="wire-box wire-qa">
      <div class="wl">grounded answer</div>
      <div class="wc"><span class="qk">Q</span> best ISO supplier?</div>
      <div class="wc"><span class="ak">A</span> Apex &middot; 96% on-time</div>
    </div>
    <div class="wire-cap">Retrieve by cosine, join metrics, answer from both.</div>
  </div>

</div>
""", unsafe_allow_html=True)

st.markdown('<hr class="divider">', unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# WHY INCREMENTAL, three pillars
# ----------------------------------------------------------------------------
st.markdown('<div class="section-label">Why it is incremental</div>', unsafe_allow_html=True)
st.markdown('<h2 class="section-title">Only touch what changed</h2>', unsafe_allow_html=True)

steps = [
    ("01", "Incremental ingestion",
     "Supplier records are upserted with Delta Lake MERGE on business keys. Only new and changed rows are written, never a full reload."),
    ("02", "Incremental embedding",
     "Documents are chunked with deterministic IDs. Already-processed chunks are skipped, so embedding cost tracks change, not corpus size."),
    ("03", "Hybrid retrieval",
     "Semantic vector search over documents joins structured supplier metrics on supplier_id. Fuzzy meaning plus exact numbers in one answer."),
]
cols = st.columns(3)
for c, (n, h, p) in zip(cols, steps):
    c.markdown(f'<div class="step"><div class="num">{n}</div><h4>{h}</h4><p>{p}</p></div>', unsafe_allow_html=True)

st.markdown('<hr class="divider">', unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# STATS
# ----------------------------------------------------------------------------
st.markdown('<div class="section-label">At a glance</div>', unsafe_allow_html=True)
c1, c2, c3, c4 = st.columns(4)
c1.markdown('<div class="stat"><div class="big">3 layer</div><div class="lbl">Bronze, Silver, Gold medallion</div></div>', unsafe_allow_html=True)
c2.markdown('<div class="stat"><div class="big">384 d</div><div class="lbl">embedding vectors per chunk</div></div>', unsafe_allow_html=True)
c3.markdown('<div class="stat"><div class="big">MERGE</div><div class="lbl">upsert only, verified insert, update, skip</div></div>', unsafe_allow_html=True)
c4.markdown('<div class="stat"><div class="big">Hybrid</div><div class="lbl">semantic plus structured retrieval</div></div>', unsafe_allow_html=True)

st.markdown('<hr class="divider">', unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# EXPLORE, charts computed live from the Gold snapshot
# ----------------------------------------------------------------------------
st.markdown('<div class="section-label">Explore the data</div>', unsafe_allow_html=True)
st.markdown('<h2 class="section-title">Charts from the Gold snapshot</h2>', unsafe_allow_html=True)
st.markdown(
    '<p class="ask-help">Bar, histogram, and area views, computed from '
    'gold_suppliers.parquet on every load.</p>',
    unsafe_allow_html=True,
)

try:
    sup_df, _chunk_df, _vecs = load_data()

    # Histogram: how on-time delivery is distributed across the supplier base.
    hist = (
        alt.Chart(sup_df)
        .mark_bar(color=C_CLAY, stroke=C_BG, strokeWidth=1, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("on_time_delivery_pct:Q", bin=alt.Bin(maxbins=8), title="On-time delivery %"),
            y=alt.Y("count():Q", title="Suppliers"),
            tooltip=[
                alt.Tooltip("on_time_delivery_pct:Q", bin=alt.Bin(maxbins=8), title="Range"),
                alt.Tooltip("count():Q", title="Suppliers"),
            ],
        )
        .properties(title=alt.TitleParams(
            "On-time delivery, distribution", subtitle="Histogram across all suppliers",
        ))
    )

    # Bar: where the supplier base sits, by region.
    region = (
        alt.Chart(sup_df)
        .mark_bar(color=C_CLAY, cornerRadiusTopRight=3, cornerRadiusBottomRight=3)
        .encode(
            y=alt.Y("region:N", sort="-x", title=None),
            x=alt.X("count():Q", title="Suppliers"),
            tooltip=["region:N", alt.Tooltip("count():Q", title="Suppliers")],
        )
        .properties(title=alt.TitleParams(
            "Suppliers by region", subtitle="Where the base is concentrated",
        ))
    )

    ca, cb = st.columns(2)
    with ca:
        st.altair_chart(style_chart(hist, 250), width="stretch")
    with cb:
        st.altair_chart(style_chart(region, 250), width="stretch")

    # Area: suppliers accumulate batch over batch, the incremental story.
    by_batch = sup_df.groupby("batch_id").size().reset_index(name="Added").sort_values("batch_id")
    by_batch["Total"] = by_batch["Added"].cumsum()
    by_batch = by_batch.rename(columns={"batch_id": "Batch"})
    area = (
        alt.Chart(by_batch)
        .mark_area(
            line={"color": C_CLAY, "strokeWidth": 2.5},
            point={"color": C_CLAY, "size": 70, "filled": True},
            color=alt.Gradient(
                gradient="linear",
                stops=[alt.GradientStop(color=C_BG, offset=0), alt.GradientStop(color=C_CLAY, offset=1)],
                x1=1, x2=1, y1=1, y2=0,
            ),
            opacity=0.5,
        )
        .encode(
            x=alt.X("Batch:N", title="Ingestion batch"),
            y=alt.Y("Total:Q", title="Total suppliers"),
            tooltip=[
                "Batch:N",
                alt.Tooltip("Added:Q", title="Added this batch"),
                alt.Tooltip("Total:Q", title="Running total"),
            ],
        )
        .properties(title=alt.TitleParams(
            "Suppliers accumulate each batch", subtitle="Incremental ingestion, not full reloads",
        ))
    )
    st.altair_chart(style_chart(area, 260), width="stretch")
except FileNotFoundError:
    st.info("Add gold_suppliers.parquet to data/ to see the charts.")
except Exception as e:
    st.warning(f"Charts unavailable: {e}")

st.markdown('<hr class="divider">', unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# POWER BI (embed with screenshot fallback)
# ----------------------------------------------------------------------------
st.markdown('<div class="section-label">Dashboard</div>', unsafe_allow_html=True)
st.markdown('<h2 class="section-title">Standing KPIs in Power BI</h2>', unsafe_allow_html=True)

POWERBI_EMBED_URL = st.secrets.get("POWERBI_EMBED_URL", "")
if POWERBI_EMBED_URL:
    st.components.v1.iframe(POWERBI_EMBED_URL, height=600)
    st.caption("Live Power BI report, embedded via publish-to-web.")
else:
    shot = os.path.join(os.path.dirname(__file__), "assets", "powerbi_dashboard.png")
    if os.path.exists(shot):
        st.markdown(
            '<div class="pbi-note"><b>Screenshot preview</b>'
            'This is a still image of the report. Publish it to web and set '
            '<code>POWERBI_EMBED_URL</code> in secrets, and this same panel becomes '
            'the live, fully interactive Power BI report (slicers, tooltips, drill-down).</div>',
            unsafe_allow_html=True,
        )
        # A centred column caps the width (~half the page) so the screenshot
        # stays small and sharp instead of being upscaled to full width.
        _l, mid, _r = st.columns([1, 2, 1])
        mid.image(shot, width="stretch")
    else:
        st.info("Add a Power BI publish-to-web URL as POWERBI_EMBED_URL in secrets, or drop powerbi_dashboard.png in assets/.")

st.markdown('<hr class="divider">', unsafe_allow_html=True)
st.markdown(
    '<div class="foot">Built on Microsoft Fabric, pandas, deltalake, sentence-transformers, OpenAI. '
    'The pipeline runs in Fabric; this demo queries an exported Gold snapshot.</div>',
    unsafe_allow_html=True,
)