## 2026-12-09: No default token limit for OpenAI reasoning models

- `OpenAIChat` sends a limit of 1,000 tokens, meant for the answer, unless the caller sets one.
  For o-series and GPT-5 models it goes out as `max_completion_tokens`, which for reasoning
  models also counts the hidden reasoning tokens. A reply that spends the limit on reasoning
  ends with `finish_reason="length"` and no text, and `ask()` returns an empty answer, which
  `leann ask` and `leann react` show as the answer (#542). The CLI has no option to raise the
  limit.
- Reasoning models (the o-series, and GPT-5 except the `gpt-5*-chat` variants) now get
  `max_completion_tokens` only when the caller passes `max_tokens`, as when the API is called
  without it. Every other model, the `gpt-5*-chat` variants included, keeps the 1,000-token
  default.
