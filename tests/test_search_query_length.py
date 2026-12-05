"""@search warns (but still searches) when the query is longer than 8 words."""
from tools import agent_tools as at


def test_short_query_no_note():
    assert at.search_query_length_note("PNG file format specification") == ""
    assert at.search_query_length_note("one two three four five six seven eight") == ""


def test_long_query_note():
    q = "SWF PlaceObject2 record header CharacterIDFlag MoveContents ClipEventsFlag Depth CharacterId bit order spec"
    note = at.search_query_length_note(q)
    assert "12 words" in note and "shorter query" in note


def test_dispatch_prepends_note_and_still_searches(monkeypatch):
    calls = []
    monkeypatch.setattr(at, "run_web_search", lambda q, max_results=8: (calls.append(q), (True, "RESULTS"))[1])
    action = at.AgentAction("search", "a b c d e f g h i j", "search")
    ok, out = at.run_agent_action(action, policy_check=False)
    assert ok and calls == ["a b c d e f g h i j"]
    assert out.startswith("Note: your query has 10 words") and out.endswith("RESULTS")
