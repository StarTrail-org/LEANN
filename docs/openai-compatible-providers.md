# OpenAI-Compatible Providers

LEANN works with any OpenAI-compatible endpoint without a dedicated provider class:

- Text generation: `--llm openai` with `--api-base`, `--api-key` and `--model`.
- Embeddings: `--embedding-mode openai` with `--embedding-api-base`, `--embedding-api-key` and `--embedding-model`.

The base URLs of common local engines and cloud providers are listed in the [README](../README.md). This page collects hosted providers that contributors have tested end to end with LEANN, each with a command you can copy. To add one, open a PR with a section in the same shape: what it serves, the base URL, a model id that worked, and the commands you ran.

## Hopscotch

[Hopscotch](https://hopscotchlabs.ai) is an OpenAI-compatible LLM router that serves chat and embedding models through one API key. Model ids use the `provider/model` form, and `GET https://api.hopscotchlabs.ai/v1/models` (with the key) lists them. Create a key at [platform.hopscotchlabs.ai/keys](https://platform.hopscotchlabs.ai/keys).

- Base URL: `https://api.hopscotchlabs.ai/v1`
- Chat model: `z-ai/glm-5.3`
- Embedding models: `cohere/embed-english-v3.0` or `deepinfra/bge-m3` (both 1024 dimensions)

```bash
export HOPSCOTCH_API_KEY=...

# Build an index with Hopscotch embeddings
leann build my-notes \
  --docs ./notes \
  --embedding-mode openai \
  --embedding-model cohere/embed-english-v3.0 \
  --embedding-api-base https://api.hopscotchlabs.ai/v1 \
  --embedding-api-key "$HOPSCOTCH_API_KEY"

# Ask with a Hopscotch chat model
leann ask my-notes \
  --llm openai \
  --model z-ai/glm-5.3 \
  --api-base https://api.hopscotchlabs.ai/v1 \
  --api-key "$HOPSCOTCH_API_KEY"
```

Either side can also point at a different provider, for example local embeddings with Hopscotch chat.

Both embedding models return 1024-dimensional vectors. Switching to or from a provider whose embeddings have a different dimension means rebuilding the index. Rebuild after switching between these two models as well: the dimension matches, but vectors from one model are not comparable with the other's.
