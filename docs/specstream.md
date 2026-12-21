# Web documents from SpecStream

Use the opt-in reader to search the web and save source-attributed Markdown for
LEANN's document ingestion. [SpecStream](https://specstream.ai) is a search and
extract API: the reader searches, and with `--extract` it also fetches the
result pages as Markdown in a single request, so LEANN indexes whole pages
instead of search snippets. It needs an API key (create one at
https://specstream.ai in your workspace settings; see the
[API docs](https://specstream.ai/docs)). Fast searches cost $1 per 1,000 and
extracted pages $0.80 per 1,000. This reader does not retry failed requests.

The search query and selected URLs are sent to SpecStream. This is a remote data
source, unlike LEANN's local retrieval. Avoid including private data in your
search. No existing LEANN application or provider default changes.

## Install and export

From the repository root, create a separate environment for the reader (Python
3.10 or newer). It does not require the LEANN runtime or an LLM:

```bash
uv venv /tmp/leann-specstream
uv pip install --python /tmp/leann-specstream/bin/python -r apps/specstream_data/requirements.txt
export SPECSTREAM_API_KEY=...
/tmp/leann-specstream/bin/python -m apps.specstream_data \
  --search-query "LEANN low storage vector index" \
  --max-results 3 \
  --output-dir ./web-data
```

Add `--extract` to extract the selected result pages to Markdown. This uses
`https://api.specstream.ai/v1/web-search` and `https://api.specstream.ai/v1/extract`.
All selected URLs go in one extract request. A page that comes back blocked,
empty or failed keeps its search snippet, and the warning names the reason. If
the extract request itself fails, every page keeps its snippet.
`--max-results` (1-20, default 5) sets how many results are requested and kept.
`--speed` picks the search tier: `fast` (the default) or `default`.
`--timeout` bounds the entire operation (90 seconds by default).

Each file is named after its URL (for example
`arxiv-org-abs-2506-08276-<hash>.md`) and contains its title, source URL and
text. Repeating a search refreshes files for matching URLs; other files remain.
Use a fresh directory for a separate collection.

## Search, index, and ask in one command

Inside your LEANN environment, install the reader requirements and run the RAG
app. It searches, chunks the text, builds a LEANN index, and answers with the
configured LLM (`--llm`, see the other `apps/*_rag.py` examples):

```bash
uv pip install -r apps/specstream_data/requirements.txt
python -m apps.specstream_rag \
  --search-query "LEANN low storage vector index" \
  --extract --query "How does LEANN save storage?"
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

For Python callers, `SpecStreamReader.read_web_data()` returns dictionaries with
`text` and `metadata` fields, including `url`, `title`, and `source`. Pass
`api_key=` to the constructor instead of setting `SPECSTREAM_API_KEY`.

## Reader tests

```bash
uv pip install --python /tmp/leann-specstream/bin/python pytest
/tmp/leann-specstream/bin/python -m pytest -o addopts= tests/test_specstream_reader.py
```
