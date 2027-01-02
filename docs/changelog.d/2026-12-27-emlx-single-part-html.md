## 2026-12-27: Respect the HTML option for single-part Apple Mail messages

- The Apple Mail reader now skips HTML bodies by default even when a message has no multipart wrapper. A message with a subject remains searchable by its headers. Set `include_html=True` or pass `--include-html` to `apps.email_rag` to index the HTML body.
