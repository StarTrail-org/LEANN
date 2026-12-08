"""Tests for quoted arguments in ReAct agent action parsing."""

from unittest.mock import MagicMock

from leann.react_agent import ReActAgent


def test_leann_search_with_apostrophe():
    """Preserve apostrophes inside double-quoted arguments."""
    agent = ReActAgent(searcher=MagicMock(), llm=MagicMock())
    response = 'Thought: Search.\nAction: leann_search("Alice\'s deployment notes")'

    assert agent._parse_llm_response(response) == (
        "Search.",
        "leann_search:Alice's deployment notes",
    )


def test_leann_search_with_double_quote():
    """Preserve double quotes inside single-quoted arguments."""
    agent = ReActAgent(searcher=MagicMock(), llm=MagicMock())
    response = "Thought: Search.\nAction: leann_search('the \"deployment\" notes')"

    assert agent._parse_llm_response(response) == ("Search.", 'leann_search:the "deployment" notes')


def test_fallback_search_with_apostrophe():
    """Parse apostrophes in fallback searches without an Action label."""
    agent = ReActAgent(searcher=MagicMock(), llm=MagicMock())
    response = 'search("what\'s new")'

    assert agent._parse_llm_response(response) == (response, "leann_search:what's new")


def test_leann_search_with_plain_query():
    """Keep ordinary search arguments working."""
    agent = ReActAgent(searcher=MagicMock(), llm=MagicMock())
    response = 'Thought: Search.\nAction: leann_search("deployment notes")'

    assert agent._parse_llm_response(response) == ("Search.", "leann_search:deployment notes")
