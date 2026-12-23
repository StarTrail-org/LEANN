# Web documents from TinyFish

Use the opt-in reader to search the web and save source-attributed Markdown for
LEANN's document ingestion. [TinySearch](https://docs.tinyfish.ai/tinysearch)
is a web search API from TinyFish; with `--fetch`, the reader also reads
the result pages as Markdown with [TinyFetch](https://docs.tinyfish.ai/tinyfetch)
in a single request, so LEANN indexes whole pages instead of search snippets.
Both use the same TinyFish API key (create one at
https://agent.tinyfish.ai/api-keys). This reader does not retry failed requests.

The search query and selected URLs are sent to TinyFish. This is a remote data
source, unlike LEANN's local retrieval. Avoid including private data in your
search. No location or language is sent, so results use TinySearch's
US/English default. No existing LEANN application or provider default changes.

Requests carry a `User-Agent` naming this reader and a fixed
`X-TF-Client-Name: LEANN` header. Neither holds user data, and the API works
without the second one.

## Install and export

From the repository root, create a separate environment for the reader (Python
3.10 or newer). It does not require the LEANN runtime or an LLM:

```bash
uv venv /tmp/leann-tinyfish
uv pip install --python /tmp/leann-tinyfish/bin/python -r apps/tinyfish_data/requirements.txt
export TINYFISH_API_KEY=...
/tmp/leann-tinyfish/bin/python -m apps.tinyfish_data \
  --search-query "LEANN low storage vector index" \
  --max-results 3 \
  --output-dir ./web-data
```

Add `--fetch` to read the selected result pages as Markdown. This uses
`https://api.search.tinyfish.ai` and `https://api.fetch.tinyfish.ai`. All
selected URLs go in one fetch request, with a 45 second limit per page (less when
less of `--timeout` remains). A page
that fails or comes back empty keeps its search snippet, and the warning names
the reason. If the fetch request itself fails, or would run past the overall
timeout, every page keeps its snippet. Fetching is a separate request, rather
than TinySearch's own `fetch` option, so that only the kept results are read.
TinySearch has no count parameter, so `--max-results` (1-10, default 5) cuts
the returned list. Queries are limited to 2000 characters. `--timeout` bounds
the entire operation (150 seconds by default).

Each file is named after its URL (for example
`arxiv-org-abs-2506-08276-<hash>.md`) and contains its title, source URL and
text. Repeating a search refreshes files for matching URLs; other files remain.
Use a fresh directory for a separate collection.

## Search, index, and ask in one command

Inside your LEANN environment, install the reader requirements and run the RAG
app. It searches, chunks the text, builds a LEANN index, and answers with the
configured LLM (`--llm`, see the other `apps/*_rag.py` examples):

```bash
uv pip install -r apps/tinyfish_data/requirements.txt
python -m apps.tinyfish_rag \
  --search-query "LEANN low storage vector index" \
  --fetch --query "How does LEANN save storage?"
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

For Python callers, `TinyFishReader.read_web_data()` returns dictionaries with
`text` and `metadata` fields, including `url`, `title`, and `source`. Pass
`api_key=` to the constructor instead of setting `TINYFISH_API_KEY`.

## Reader tests

```bash
uv pip install --python /tmp/leann-tinyfish/bin/python pytest
/tmp/leann-tinyfish/bin/python -m pytest -o addopts= tests/test_tinyfish_reader.py
```
