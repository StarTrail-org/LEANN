## 2026-12-19: Preserve ReAct labels inside queries and answers

- `leann react` could skip retrieval when a query included `Action:` or `Final Answer:`.
  An answer quoting `Final Answer:` could also lose everything after that label.
- The agent now reads the first action or answer field and keeps the rest of its content,
  so it can look up and explain prompt templates without treating examples as instructions.
