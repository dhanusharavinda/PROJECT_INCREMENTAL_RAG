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

## Deploy (Streamlit Community Cloud, free public URL)

This folder is self-contained, so deploy **this `files/` folder as the repository**.
`app.py`, `requirements.txt`, `.streamlit/config.toml`, and the `data/` and `assets/`
snapshots all sit at its root, which is exactly what Community Cloud expects.

1. Push this folder to a **public GitHub repo** (see "Push to GitHub" below).
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, and click **Create app**.
3. Point it at your repo, branch `main`, main file path `app.py`.
4. Under **Advanced settings**, set Python version to **3.11** or **3.12** (safest for the torch wheel).
5. Open **Advanced settings -> Secrets** and paste:
   ```toml
   OPENAI_API_KEY = "sk-..."
   POWERBI_EMBED_URL = ""   # optional
   ```
6. Click **Deploy**. You get a public `*.streamlit.app` URL to share.

Notes:
- `secrets.toml` is gitignored and never pushed. You set the key in the Secrets UI instead.
- The MiniLM embedding model is not committed. On first run the app downloads
  `all-MiniLM-L6-v2` from the Hugging Face Hub (a one-time ~90 MB download, then cached).
- The `data/*.parquet` snapshot is committed, so the app needs no Fabric connection at runtime.

### Push to GitHub

From inside this `files/` folder:

```bash
git init
git add .
git status                     # confirm .streamlit/secrets.toml is NOT listed
git commit -m "Incremental RAG showcase app"
git branch -M main
git remote add origin https://github.com/<you>/<repo>.git
git push -u origin main
```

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
