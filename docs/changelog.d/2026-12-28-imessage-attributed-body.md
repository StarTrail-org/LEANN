## 2026-12-28: Index iMessage messages whose text is only in `attributedBody`

- macOS often leaves the `text` column of the Messages database (`chat.db`) NULL
  and stores the message only in the `attributedBody` column. Both iMessage
  readers skipped those rows, so the messages were missing from the index and
  could not be searched.
- The readers now decode `attributedBody` when `text` is empty. Rebuild an
  iMessage index to pick up the missing messages.
