## 2026-12-22: Warn when Ollama or Gemini truncates a reply

- `OllamaChat.ask()` ignored the `done_reason` field and `GeminiChat.ask()`
  ignored `finish_reason`, so a reply cut off at the token limit was returned
  as if it were complete.
- Both now print the same "The query is exceeding the maximum allowed number
  of tokens" warning as the other chat providers before returning the partial
  text.
