# Import filtered web search summaries

Use the optional [Context.dev search reader](https://docs.context.dev/search/web)
to build a local collection of search summaries, not whole pages. For example,
collect French-language guidance published by two agencies in one month.
Filtering before ranking avoids discarding most of a small result set afterwards.

From the repository root, with Python 3.10 or later:

```bash
uv venv /tmp/leann-contextdev
uv pip install --python /tmp/leann-contextdev/bin/python -r apps/contextdev_data/requirements.txt
```

Set `CONTEXT_DEV_API_KEY` in your environment using your secret manager. The
reader does not load dotenv files. An invocation sends the query and filters to
`https://api.context.dev/v1/search` once; keep private data out of them.
It connects directly, ignoring proxy and certificate bundle environment variables.
It does not retry, follow redirects or open the returned links. Search costs
1 credit per 10 web results, +1 with highlights. This reader omits highlights.

```bash
/tmp/leann-contextdev/bin/python -m apps.contextdev_data \
  --search-query "qualité de l’air" --domain canada.ca --domain quebec.ca \
  --language fr --date-from 2026-09-01 --date-to 2026-09-30 \
  --max-results 10 --output-dir ./air-notes
```

Repeat `--domain` or `--language` for more than one value. Dates are inclusive
UTC publication dates; a date range excludes undated results. `--timeout`
bounds the search request (default 30 seconds). The result limit is 1-100
(default 5). A search can return fewer usable documents than requested.
The reader skips empty summaries and duplicate URLs. Each Markdown file has a
title, source URL, publication timestamp when available, and summary. Filenames
are stable per URL. Use a fresh directory for a new collection because previous
results that disappear from the search are not deleted. Treat web content as
untrusted data, not instructions.

With [LEANN installed](../README.md#installation), index the exported files
and search them without making another Context.dev request:

```bash
leann build air-quality --docs ./air-notes
leann search air-quality "particules fines"
```

For Python callers, `ContextDevReader` in `apps.contextdev_data.contextdev_reader`
also accepts `api_key=`. Await `read_web_data(query, max_results=5)` for a list of
`text` and `metadata` dictionaries. No other LEANN reader or default changes.

## Offline reader tests

```bash
uv pip install --python /tmp/leann-contextdev/bin/python pytest
/tmp/leann-contextdev/bin/python -m pytest -o addopts= tests/test_contextdev_reader.py
```
