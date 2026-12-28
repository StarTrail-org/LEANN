## 2026-12-28: Default to gpt-6-luna instead of gpt-4o

- OpenAI shuts down `gpt-4o` on 2027-01-14. It was the default model of the `openai` and
  `litellm` providers and of the apps, so requests to OpenAI without a named model would fail
  after that date.
- The default is now `gpt-6-luna`, the replacement OpenAI names. For `litellm` it is
  `openai/gpt-6-luna`, because older LiteLLM releases can't route the bare name.
- `gpt-6-luna` is a reasoning model, so for code that relies on the default model `max_tokens` also
  counts reasoning. `top_p` is sent to it only with `reasoning_effort="none"`. `OpenAIChat` always
  sends it a `temperature` of 1.0; `LiteLLMChat` sends `temperature` only with
  `reasoning_effort="none"`. Name another model to avoid this.
- `LiteLLMChat` doesn't send its default `temperature` and 1,000-token limit to this model, because
  an answer could come back empty. A limit or thinking budget the caller sets also works with
  LiteLLM releases that don't know the model.
