# LEANN Streamlit presentation demo

This is a temporary, single-instance presentation app. It uses LEANN's HNSW backend
and local sentence-transformer embeddings. It does not create user accounts or a
permanent database.

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), create an app from
   the repository and choose `apps/streamlit_demo/app.py` as the main file.
3. Choose Python 3.12 in the app's advanced settings.
4. Wait for dependencies to install and the app to start. The first index build
   downloads the embedding model and may take a few minutes.
5. For a presentation, build the **LEANN project sample** before sharing the URL.
   It indexes selected repository docs and source code. The upload option accepts
   up to five PDFs, text/Markdown files, or source/config files.

The free hosting instance and temporary index files may disappear or be reset.
Delete the app from Streamlit Community Cloud after the presentation. Use the
platform's app-access settings if the link should be restricted to invited viewers.

## Chat and data handling

Semantic search works without an LLM key. To generate synthesized answers, enter
an OpenAI API key in the sidebar; those answers use `gpt-4o-mini` and are billed by
OpenAI. Do not commit API keys to this repository.

Uploaded files and indexes are processed on the cloud host, not on the visitor's
computer. This demo uses temporary local storage and does not promise durable
storage, private multi-user isolation, or production availability. Do not upload
sensitive data. If using generated chat, retrieved passages are sent to OpenAI.

## Run locally

From the repository root, install the dependencies and launch the app:

```powershell
python -m pip install -r apps/streamlit_demo/requirements.txt
python -m streamlit run apps/streamlit_demo/app.py
```
