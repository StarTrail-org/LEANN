## 2026-12-22: Fix iMessage timestamp shift and NULL-date index loss

- `apps/imessage_data/imessage_reader.py` (used by `leann index-imessage` and
  `python -m apps.imessage_rag`) converted Cocoa timestamps, which are nanoseconds
  since 2001-01-01 00:00:00 UTC, from a naive `datetime(2001, 1, 1)`. The naive
  epoch's `.timestamp()` baked in the local UTC offset in January, so converting
  back to local time shifted messages by the offset difference between January
  and the message date: in America/New_York a message sent at 20:00 on 1 July
  (EDT, UTC-4) was stored as 01:00 on 2 July. It also raised `TypeError` on a
  `NULL` message date, which aborted `_read_messages_from_db()` and returned no
  messages at all.
- The epoch is now timezone-aware UTC and a missing (`None`) or zero timestamp
  returns `"Unknown"`, matching the `leann.readers.IMessageReader` copy; other
  messages in the database are kept.
