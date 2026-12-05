"""@search warns (but still searches) on queries that tend to miss: >8 words, quotes, OR, site:."""
from tools import agent_tools as at


def test_plain_query_no_note():
    assert at.search_query_length_note("PNG file format specification") == ""
    assert at.search_query_length_note("one two three four five six seven eight") == ""


def test_long_query_note():
    q = "SWF PlaceObject2 record header CharacterIDFlag MoveContents ClipEventsFlag Depth CharacterId bit order spec"
    note = at.search_query_length_note(q)
    assert "12 words" in note and "by name" in note


def test_quotes_or_site_note():
    for q in ('"tag 69" OR "tag code 69" metadata', 'png chunk site:w3.org', 'zip OR gzip header'):
        assert "quotes/OR/site:" in at.search_query_length_note(q), q
    assert "or" not in at.search_query_length_note("color or colour")   # lowercase 'or' is a word, fine


def test_dispatch_prepends_note_and_still_searches(monkeypatch):
    calls = []
    monkeypatch.setattr(at, "run_web_search", lambda q, max_results=8: (calls.append(q), (True, "RESULTS"))[1])
    action = at.AgentAction("search", "a b c d e f g h i j", "search")
    ok, out = at.run_agent_action(action, policy_check=False)
    assert ok and calls == ["a b c d e f g h i j"]
    assert out.startswith("Note: your query has 10 words") and out.endswith("RESULTS")


def test_no_results_message_says_search_works(monkeypatch):
    monkeypatch.setattr(at, "_check_gateway", lambda: False)
    monkeypatch.setattr(at, "_search_ddg_lite", lambda q, n: None)
    monkeypatch.setattr(at, "_ddgs_search_with_retry", lambda q, n: None, raising=False)
    ok, out = at.run_web_search("q")
    assert "DuckDuckGo" not in out and "Search is working" in out
