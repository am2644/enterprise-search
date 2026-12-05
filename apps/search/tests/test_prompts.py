from core_ai.prompts import (
    PromptContextChunk,
    build_rag_messages,
    extract_citation_indices,
)


def make_chunks():
    return [
        PromptContextChunk(
            index=1,
            source_type="slack",
            title="Payments runbook",
            content="Retry limit is 5.",
        ),
        PromptContextChunk(
            index=2,
            source_type="confluence",
            title="Stripe guide",
            content="Webhook retries use exponential backoff.",
        ),
    ]


def test_build_rag_messages_returns_system_and_user_messages():
    messages = build_rag_messages("How do I fix timeouts?", make_chunks())

    assert [message["role"] for message in messages] == ["system", "user"]


def test_system_prompt_demands_grounding_and_citations():
    system = build_rag_messages("q", make_chunks())[0]["content"].lower()

    assert "only" in system
    assert "cite" in system
    assert "outside knowledge" in system
    assert "not contain enough information" in system


def test_user_prompt_formats_each_chunk_and_appends_question():
    user = build_rag_messages("How do I fix timeouts?", make_chunks())[1][
        "content"
    ]

    assert "[1] (slack) Payments runbook\nRetry limit is 5." in user
    assert (
        "[2] (confluence) Stripe guide\n"
        "Webhook retries use exponential backoff."
    ) in user
    assert user.index("[1]") < user.index("[2]")
    assert "Question: How do I fix timeouts?" in user


def test_chunk_rendering_uses_the_provided_index():
    user = build_rag_messages(
        "q",
        [PromptContextChunk(index=7, source_type="jira", title="T", content="C")],
    )[1]["content"]

    assert "[7] (jira) T\nC" in user


def test_extracts_unique_indices_in_first_appearance_order():
    answer = "A [2]. B [1]. C [2]. D [1]."

    assert extract_citation_indices(answer, max_index=3) == [2, 1]


def test_drops_out_of_range_and_zero_indices():
    assert extract_citation_indices("[1] [9] [0] [3]", max_index=3) == [1, 3]


def test_ignores_non_numeric_bracket_text():
    answer = "[abc] [1a] [42x] [2]"

    assert extract_citation_indices(answer, max_index=5) == [2]


def test_returns_empty_when_no_citations():
    assert extract_citation_indices("No citations here.", max_index=5) == []


def test_returns_empty_when_max_index_is_zero():
    assert extract_citation_indices("[1] [2]", max_index=0) == []


def test_returns_empty_for_blank_answer():
    assert extract_citation_indices("", max_index=5) == []
