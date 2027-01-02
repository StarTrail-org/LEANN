## 2026-12-26: Reject incomplete responses from OpenAI-compatible embedding providers

- A short response could assign the next batch's vectors to the wrong passages without failing the build.
- Stop immediately when a batch has fewer vectors than inputs, before writing an incomplete index.
