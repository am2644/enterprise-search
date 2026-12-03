from dataclasses import FrozenInstanceError

import pytest
import tiktoken

from core_ai.chunking import ChunkResult, chunk_text

ENC = tiktoken.get_encoding("cl100k_base")
SENTENCES = " ".join(
    f"Sentence number {i} contains several filler words for testing."
    for i in range(60)
)
APPLES = " ".join(["apple"] * 300)


def token_count(text):
    return len(ENC.encode(text))


def test_chunk_result_is_frozen():
    result = ChunkResult(chunk_index=0, content="hello", token_count=1)
    with pytest.raises(FrozenInstanceError):
        result.chunk_index = 1


def test_fixed_splits_into_token_windows_with_overlap():
    chunks = chunk_text(APPLES, strategy="fixed", chunk_size=50, chunk_overlap=10)

    assert len(chunks) > 1
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.token_count == token_count(chunk.content) for chunk in chunks)
    assert all(chunk.token_count <= 50 for chunk in chunks)

    words = [chunk.content.split() for chunk in chunks]
    assert words[0][-10:] == words[1][:10]
    assert words[1][-10:] == words[2][:10]


def test_fixed_without_overlap_covers_text_contiguously():
    chunks = chunk_text(APPLES, strategy="fixed", chunk_size=50, chunk_overlap=0)
    words = [chunk.content.split() for chunk in chunks]
    assert sum(words, []) == ["apple"] * 300


def test_fixed_short_text_is_a_single_chunk():
    chunks = chunk_text("hello world", strategy="fixed", chunk_size=500)
    assert len(chunks) == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].content == "hello world"
    assert chunks[0].token_count == token_count("hello world")


def test_recursive_respects_token_budget_and_counts():
    chunks = chunk_text(SENTENCES, strategy="recursive", chunk_size=60, chunk_overlap=10)

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.token_count == token_count(chunk.content)
        assert chunk.token_count <= 60


def test_recursive_overlap_shares_trailing_tokens():
    chunks = chunk_text(SENTENCES, strategy="recursive", chunk_size=60, chunk_overlap=10)

    for previous, current in zip(chunks, chunks[1:]):
        suffix = ENC.decode(ENC.encode(previous.content)[-10:])
        assert current.content.lstrip().startswith(suffix.lstrip())


def test_recursive_prefers_paragraph_boundaries():
    text = "First paragraph has a few words.\n\nSecond paragraph also has words.\n\nThird."
    chunks = chunk_text(text, strategy="recursive", chunk_size=10, chunk_overlap=0)

    assert len(chunks) > 1
    assert chunks[0].content == "First paragraph has a few words."


def test_recursive_hard_splits_text_without_separators():
    chunks = chunk_text("x" * 5000, strategy="recursive", chunk_size=100, chunk_overlap=0)

    assert len(chunks) > 1
    assert all(chunk.token_count <= 100 for chunk in chunks)


@pytest.mark.parametrize("strategy", ["fixed", "recursive"])
def test_context_prefix_is_prepended_within_token_budget(strategy):
    prefix = "[slack] Team Chat\n"
    chunks = chunk_text(
        SENTENCES,
        strategy=strategy,
        chunk_size=60,
        chunk_overlap=10,
        context_prefix=prefix,
    )

    assert chunks
    for chunk in chunks:
        assert chunk.content.startswith(prefix)
        assert chunk.token_count == token_count(chunk.content)
        assert chunk.token_count <= 60


@pytest.mark.parametrize("strategy", ["fixed", "recursive"])
@pytest.mark.parametrize("text", ["", "   \n\n\t  "])
def test_empty_or_whitespace_text_returns_no_chunks(strategy, text):
    assert chunk_text(text, strategy=strategy) == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"strategy": "bogus"},
        {"chunk_size": 0},
        {"chunk_size": -10},
        {"chunk_overlap": -1},
        {"chunk_size": 10, "chunk_overlap": 10},
        {"chunk_size": 10, "chunk_overlap": 20},
    ],
)
def test_invalid_parameters_raise_value_error(kwargs):
    with pytest.raises(ValueError):
        chunk_text("some text to chunk", **kwargs)


@pytest.mark.parametrize("strategy", ["fixed", "recursive"])
def test_special_token_literals_are_encoded_as_plain_text(strategy):
    text = "before <|endoftext|> after " + "word " * 100

    chunks = chunk_text(text, strategy=strategy, chunk_size=50, chunk_overlap=0)

    assert chunks
    assert "<|endoftext|>" in chunks[0].content
    for chunk in chunks:
        expected = len(ENC.encode(chunk.content, disallowed_special=()))
        assert chunk.token_count == expected


def test_prefix_larger_than_chunk_size_raises():
    with pytest.raises(ValueError):
        chunk_text(
            "hello",
            chunk_size=5,
            context_prefix="[slack] A title that is too long\n",
        )
