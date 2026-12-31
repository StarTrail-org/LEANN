"""HFChat must keep the end of an over-long prompt: the question and the reply marker."""

from unittest.mock import MagicMock

import pytest
from leann import chat


def test_long_prompt_keeps_question_and_generation_marker():
    pytest.importorskip("torch")
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")

    words = ["[UNK]", "[PAD]", "<user>", "<assistant>", "context", "question"]
    backend = tokenizers.Tokenizer(
        tokenizers.models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]"
    )
    tokenizer.chat_template = (
        "{% for m in messages %}<user> {{ m['content'] }}{% endfor %}"
        "{% if add_generation_prompt %} <assistant>{% endif %}"
    )

    # Skip __init__ so no model is downloaded.
    llm = chat.HFChat.__new__(chat.HFChat)
    llm.tokenizer = tokenizer
    llm.model = MagicMock()
    llm.model.config._name_or_path = "fake/model"
    llm.device = "cpu"

    llm.ask("context " * 3000 + "question")

    input_ids = llm.model.generate.call_args.kwargs["input_ids"][0].tolist()
    assert input_ids[-2:] == tokenizer.convert_tokens_to_ids(["question", "<assistant>"])
