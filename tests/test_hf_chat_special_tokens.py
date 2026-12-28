"""HFChat must not add special tokens that the chat template has already written."""

from unittest.mock import MagicMock

import pytest
from leann import chat

TEMPLATE = (
    "{{ bos_token }}{% for m in messages %} <user> {{ m['content'] }}{% endfor %}"
    "{% if add_generation_prompt %} <assistant>{% endif %}"
)


@pytest.mark.parametrize(
    "template, expected",
    [
        (TEMPLATE, ["<s>", "<user>", "question", "<assistant>"]),
        # Without a template the raw prompt is used, and only the tokenizer can add the BOS.
        (None, ["<s>", "question"]),
    ],
)
def test_prompt_starts_with_one_bos(template, expected):
    pytest.importorskip("torch")
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")

    words = ["[UNK]", "[PAD]", "<s>", "<user>", "<assistant>", "question"]
    backend = tokenizers.Tokenizer(
        tokenizers.models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    # Llama-style tokenizers add the BOS token in a post-processor.
    backend.post_processor = tokenizers.processors.TemplateProcessing(
        single="<s> $A", special_tokens=[("<s>", words.index("<s>"))]
    )
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]", bos_token="<s>"
    )
    tokenizer.chat_template = template

    # Skip __init__ so no model is downloaded.
    llm = chat.HFChat.__new__(chat.HFChat)
    llm.tokenizer = tokenizer
    llm.model = MagicMock()
    llm.model.config._name_or_path = "fake/model"
    llm.device = "cpu"

    llm.ask("question")

    input_ids = llm.model.generate.call_args.kwargs["input_ids"][0].tolist()
    assert tokenizer.convert_ids_to_tokens(input_ids) == expected
