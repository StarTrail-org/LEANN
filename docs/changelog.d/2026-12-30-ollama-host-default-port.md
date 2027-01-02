## 2026-12-30: Use Ollama's default port when OLLAMA_HOST has none

- `OLLAMA_HOST=0.0.0.0` or `OLLAMA_HOST=myhost` was read as `http://0.0.0.0` or `http://myhost`, which is port 80. Ollama itself reads both with port 11434, so LEANN reported that Ollama was not running.
- A host without a scheme or port now gets port 11434. `:8080` and bare IPv6 addresses such as `::1` are also read the way Ollama reads them, and `ollama.com` uses `https`. Values with a scheme are unchanged.
