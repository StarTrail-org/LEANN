"""A tool call the ReAct parser cannot read must not end the run with the model's reasoning."""

from unittest.mock import MagicMock, patch

import pytest
from leann.api import SearchResult
from leann.react_agent import ReActAgent


def _agent(responses, max_iterations=5, env=None):
    searcher = MagicMock()
    searcher.search.return_value = [
        SearchResult(id="1", score=0.9, text="Deploys run on Fridays.", metadata={})
    ]
    llm = MagicMock()
    llm.ask.side_effect = responses
    with patch.dict("os.environ", env or {}, clear=True):
        return ReActAgent(searcher=searcher, llm=llm, max_iterations=max_iterations)


@pytest.mark.parametrize(
    "call",
    [
        "leann_search(deployment notes)",
        'leann_search(query="deployment notes")',
        'leann_search("deployment notes", top_k=5)',
        "leann_search[deployment notes]",
        'leann_search(deployment notes)\nObservation: Try leann_search("old notes")',
    ],
)
def test_unparsed_action_is_retried(call):
    agent = _agent(
        [
            f"Thought: I should look up the notes.\nAction: {call}",
            'Thought: Fix the format.\nAction: leann_search("deployment notes")',
            "Thought: Found it.\nAction: Final Answer: On Fridays.",
        ]
    )

    assert agent.run("When do we deploy?") == "On Fridays."

    agent.searcher.search.assert_called_once_with("deployment notes", top_k=5)
    retry_prompt = agent.llm.ask.call_args_list[1].args[0]
    assert "Your last action could not be read" in retry_prompt
    assert [entry["iteration"] for entry in agent.search_history] == [2]


def test_unparsed_actions_stop_at_max_iterations():
    bad = "Thought: I should look up the notes.\nAction: leann_search(deployment notes)"
    agent = _agent([bad, bad, "I could not find it."], max_iterations=2)

    assert agent.run("When do we deploy?") == "I could not find it."
    assert agent.llm.ask.call_count == 3


def test_retry_message_lists_web_tools_when_available():
    agent = _agent(
        [
            "Thought: Look online.\nAction: web_search(leann docs)",
            "Thought: Done.\nAction: Final Answer: Found.",
        ],
        env={"SERPER_API_KEY": "test"},
    )

    assert agent.run("Where are the docs?") == "Found."
    retry_prompt = agent.llm.ask.call_args_list[1].args[0]
    observation = retry_prompt.split("Observation 1:")[1]
    assert 'Action: web_search("your query")' in observation
    assert 'Action: visit_page("url")' in observation


def test_action_that_is_not_a_tool_call_still_ends_the_run():
    agent = _agent(["The deploy day is Friday.\n\nAction: None needed"])

    assert agent.run("When do we deploy?") == "The deploy day is Friday."
    assert agent.llm.ask.call_count == 1


def test_reply_without_labels_is_still_the_answer():
    agent = _agent(["On Fridays."])

    assert agent.run("When do we deploy?") == "On Fridays."


@pytest.mark.parametrize(
    "reply",
    [
        'An example is search("deployment notes").',
        'Use leann_search("deployment notes") to check.',
        'other_search("deployment notes")',
    ],
)
def test_embedded_search_is_not_a_bare_call(reply):
    agent = _agent([reply, f"Final Answer: {reply}"])

    assert agent.run("How do I search?") == reply
    agent.searcher.search.assert_not_called()
    assert agent.llm.ask.call_count == 1


@pytest.mark.parametrize("tool", ["search", "leann_search"])
def test_standalone_local_search_still_runs(tool):
    agent = _agent([f'  {tool}("deployment notes")', "Final Answer: On Fridays."])

    assert agent.run("When do we deploy?") == "On Fridays."
    agent.searcher.search.assert_called_once_with("deployment notes", top_k=5)
