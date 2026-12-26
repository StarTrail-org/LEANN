# Web documents from Firecrawl

Use the opt-in reader to search the web and save source-attributed Markdown for
LEANN's document ingestion. [Firecrawl](https://firecrawl.dev) provides web
Search and Scrape through a single API: the reader searches, and with `--scrape`
it requests clean Markdown for each result page in the same call so LEANN
indexes whole pages instead of search snippets. For structured academic and
research sources alongside web pages, you can also explore research data
providers in [Firecrawl Alexandria](https://alexandria.firecrawl.dev/categories/research).

It needs an API key (create one at https://firecrawl.dev; see the
[API docs](https://docs.firecrawl.dev/api-reference/endpoint/search)).
This reader does not retry failed requests.

The search query is sent to Firecrawl. This is a remote data source, unlike
LEANN's local retrieval. Avoid including private data in your search. No
existing LEANN application or provider default changes.

## Install and export

From the repository root, create a separate environment for the reader (Python
3.10 or newer). It does not require the LEANN runtime or an LLM:

```bash
uv venv /tmp/leann-firecrawl
uv pip install --python /tmp/leann-firecrawl/bin/python -r apps/firecrawl_data/requirements.txt
export FIRECRAWL_API_KEY=...
/tmp/leann-firecrawl/bin/python -m apps.firecrawl_data \
  --search-query "LEANN low storage vector index" \
  --max-results 3 \
  --output-dir ./web-data
```

Add `--scrape` to request full-page Markdown via `scrapeOptions`
(`formats: ["markdown"]`, `onlyMainContent: true`) in the same
`https://api.firecrawl.dev/v2/search` request. Any page returned without a
Markdown body keeps its search snippet and logs a warning.
`--max-results` (1-20, default 5) sets how many results are requested and kept.
`--timeout` bounds the entire operation (90 seconds by default).

Each file is named after its URL (for example
`arxiv-org-abs-2506-08276-<hash>.md`) and contains its title, source URL, and
text. Repeating a search refreshes files for matching URLs; other files remain.
Use a fresh directory for a separate collection.

## Index and ask in one command

Inside your LEANN environment, install the reader requirements and run the RAG
app. It searches, chunks the text, builds a LEANN index, and answers with the
configured LLM (`--llm`, see the other `apps/*_rag.py` examples):

```bash
uv pip install -r apps/firecrawl_data/requirements.txt
python -m apps.firecrawl_rag \
  --search-query "LEANN low storage vector index" \
  --scrape --query "How does LEANN save storage?"
```

Each chunk keeps the page title and source URL so answers can cite them. The
index is reused on later runs; pass `--force-rebuild` after changing the search.

## Use the exported documents

In your existing [LEANN installation](../README.md#installation), ingest the
exported directory using the normal document workflow:

```bash
leann build web-notes --docs ./web-data
leann search web-notes "How does LEANN save storage?"
```

Embedding configuration follows your existing LEANN setup. The export command
only collects documents; it does not build an index or answer questions.

For Python callers, `FirecrawlReader.read_web_data()` returns dictionaries with
`text` and `metadata` fields, including `url`, `title`, and `source`. Pass
`api_key=` to the constructor instead of setting `FIRECRAWL_API_KEY`.

## Reader tests

```bash
uv pip install --python /tmp/leann-firecrawl/bin/python pytest
/tmp/leann-firecrawl/bin/python -m pytest -o addopts= tests/test_firecrawl_reader.py
```
