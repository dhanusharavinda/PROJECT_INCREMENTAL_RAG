# Incremental RAG on Microsoft Fabric — Showcase App

A single-page Streamlit site that pitches the project, explains how it works, and runs a
**live hybrid-RAG Q&A** over an exported snapshot of the Gold tables.

The pipeline itself (Bronze → Silver → Gold, incremental MERGE, incremental embedding)
runs in Microsoft Fabric. This app queries an **exported Gold snapshot** so it can be
deployed publicly without Fabric credentials.

## What you need before running

Two data files, exported from your Fabric notebook, placed in `data/`:

- `data/gold_suppliers.parquet`
- `data/gold_chunks.parquet`  (must include the `embedding` column — 384 floats per row)

Export them from the Fabric notebook with:

```python
gold_suppliers = DeltaTable("/lakehouse/default/Tables/gold_suppliers").to_pandas()
gold_chunks    = DeltaTable("/lakehouse/default/Tables/gold_chunks").to_pandas()
gold_suppliers.to_parquet("/lakehouse/default/Files/export/gold_suppliers.parquet")
gold_chunks.to_parquet("/lakehouse/default/Files/export/gold_chunks.parquet")
```

Then download both from the Lakehouse `Files/export/` folder into this app's `data/` folder.

## Run locally

```bash
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# edit secrets.toml, add your OPENAI_API_KEY
streamlit run app.py
```

## Deploy (Streamlit Community Cloud — free, public URL)

1. Push this repo to GitHub (public).
2. Go to share.streamlit.io, connect the repo, point it at `app.py`.
3. In the app's **Settings → Secrets**, paste:
   ```
   OPENAI_API_KEY = "sk-..."
   POWERBI_EMBED_URL = ""   # optional
   ```
4. Deploy. You get a public `*.streamlit.app` URL to share with recruiters.

The `data/*.parquet` snapshot is committed to the repo, so the deployed app is fully
self-contained — no Fabric connection needed at runtime.

## Power BI

The app ships with a screenshot of the report at `assets/powerbi_dashboard.png`, shown
with a note that it is a static preview. To make the panel live and interactive: in
Power BI, use **File → Embed report → Publish to web (public)**, copy the embed URL, and
set it as `POWERBI_EMBED_URL` in secrets. The app then swaps the screenshot for the live
embed automatically.

Note "Publish to web" makes the report **publicly viewable**, so only use it with the
synthetic data here, never real data.

## Security

- `secrets.toml` is gitignored — never commit your key.
- The exported snapshot is synthetic supplier data, safe to make public.
- No Fabric tokens or credentials are needed by or stored in this app.
