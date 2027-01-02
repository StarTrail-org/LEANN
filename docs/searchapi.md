# Web documents from SearchApi

Use the opt-in reader to search Google and save source-attributed Markdown for
LEANN's document ingestion. [SearchApi](https://www.searchapi.io/docs/google)
returns Google's result page as JSON; the reader keeps each result's title,
snippet, date and publisher as one document. SearchApi does not fetch result
pages, so LEANN indexes the result list, not whole pages. Create an API key at
https://www.searchapi.io. This reader does not retry failed requests.

The search query is sent to SearchApi. This is a remote data source, unlike
LEANN's local retrieval. Avoid including private data in your search. No
location or language is sent, so results use SearchApi's US/English default.
No existing LEANN application or provider default changes.

Requests carry a `User-Agent` naming this reader. It holds no user data.

## Install and export

From the repository root, create a separate environment for the reader (Python
3.10 or newer). It does not require the LEANN runtime or an LLM:

```bash
uv venv /tmp/leann-searchapi
uv pip install --python /tmp/leann-searchapi/bin/python -r apps/searchapi_data/requirements.txt
export SEARCHAPI_API_KEY=...
/tmp/leann-searchapi/bin/python -m apps.searchapi_data \
  --search-query "LEANN low storage vector index" \
  --max-results 3 \
  --output-dir ./web-data
```

This uses `GET https://www.searchapi.io/api/v1/search?engine=google`. Google
no longer takes a result count, so the page always holds up to 10 results and
`--max-results` (1-10, default 5) cuts the list here. `--time-period` narrows
the results to `last_hour`, `last_day`, `last_week`, `last_month` or
`last_year` as Google dates them. Queries are limited to 2000 characters.
`--timeout` bounds the entire operation (150 seconds by default). A search
that finds nothing exports nothing and exits with status 1; a rejected key,
a rate limit or any other failure is an error that names the reason, without
the key.

Google serves part of its results as opaque `https://www.google.com/goto?...`
links that often open a Google page rather than the publisher's. The reader
resolves them through SearchApi's Google Resolve API (`engine=google_resolve`)
in batches of up to 25, waiting the interval the API asks for and stopping
after 60 seconds, after two rounds that resolved nothing new, or when
`--timeout` is near. A link that is still unresolved keeps the Google link,
with `url_is_redirect: true` and the publisher's host in `domain`, so the
source is known even then. Pass `--no-resolve-redirects` to skip this step
and keep every Google link as returned.

Each file is named after its URL (for example
`arxiv-org-abs-2506-08276-<hash>.md`) and contains its title, source URL,
publisher and date, then the snippet. Repeating a search refreshes files for
matching URLs; other files remain. Use a fresh directory for a separate
collection.

## Search, index, and ask in one command

Inside your LEANN environment, install the reader requirements and run the RAG
app. It searches, chunks the text, builds a LEANN index, and answers with the
configured LLM (`--llm`, see the other `apps/*_rag.py` examples):

```bash
uv pip install -r apps/searchapi_data/requirements.txt
python -m apps.searchapi_rag \
  --search-query "LEANN low storage vector index" \
  --query "How does LEANN save storage?"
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

For Python callers, `SearchApiReader.read_web_data()` returns dictionaries with
`text` and `metadata` fields, including `url`, `title` and `source`, plus
`domain` and `date` when Google shows them and `url_is_redirect` when the link
is an unresolved Google redirect. Pass `api_key=` to the constructor instead of
setting `SEARCHAPI_API_KEY`. Only those fields are read from the API response;
the favicons and thumbnails SearchApi returns as inline base64 images are
never kept.

## Reader tests

```bash
uv pip install --python /tmp/leann-searchapi/bin/python pytest
/tmp/leann-searchapi/bin/python -m pytest -o addopts= tests/test_searchapi_reader.py
```
