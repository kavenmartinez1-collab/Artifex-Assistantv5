"""exp/search-rewrite: the search tool rewrites queries itself (like Qwen's hosted search),
and tells the model nothing beyond which queries it ran."""
from tools import agent_tools as at


def test_plain_query_goes_as_is():
    assert at.search_query_variants("PNG file format specification") == ["PNG file format specification"]
    assert at.search_query_variants("one two three four five six seven eight") == [
        "one two three four five six seven eight"]


def test_long_query_gets_short_and_cleaned_variants():
    q = "SWF PlaceObject2 record header CharacterIDFlag MoveContents ClipEventsFlag Depth CharacterId bit order spec"
    v = at.search_query_variants(q)
    assert v[0] == "SWF PlaceObject2 record header" and len(v) == 2 and len(v[1].split()) <= 12


def test_operators_quotes_and_numbers_removed():
    v = at.search_query_variants('"tag 69" OR "tag code 69" metadata')
    assert v[0] == "tag code metadata"
    assert all('"' not in x and " OR " not in f" {x} " for x in v)
    assert "site:" not in " ".join(at.search_query_variants("png chunk site:w3.org"))


def test_no_steering_note_on_results(monkeypatch):
    monkeypatch.setattr(at, "run_web_search", lambda q, max_results=8: (True, "RESULTS"))
    action = at.AgentAction("search", "a b c d e f g h i j", "search")
    assert at.run_agent_action(action, policy_check=False) == (True, "RESULTS")


def test_merged_results_interleave_and_dedupe(monkeypatch):
    def fake_post(endpoint, payload):
        q = payload["query"]
        urls = {"short": ["https://a.org/1", "https://b.org/2"], "long": ["https://b.org/2", "https://c.org/3", "http:///go/x"]}[q]
        return True, {"results": [{"url": u, "title": u} for u in urls]}
    monkeypatch.setattr(at, "_gateway_post", fake_post)
    got = [r["url"] for r in at._gateway_search_merged(["short", "long"], 8)]
    assert got == ["https://a.org/1", "https://b.org/2", "https://c.org/3"]   # hostless dropped, dupes once


def test_searched_line_and_no_results_text(monkeypatch):
    monkeypatch.setattr(at, "_check_gateway", lambda: True)
    monkeypatch.setattr(at, "_gateway_search_merged", lambda v, n: [{"url": "https://a.org", "title": "A"}])
    ok, out = at.run_web_search('"x y" OR z')
    assert out.startswith('Searched: "x y z"') or out.startswith("Searched: ")
    monkeypatch.setattr(at, "_gateway_search_merged", lambda v, n: [])
    monkeypatch.setattr(at, "_search_ddg_lite", lambda q, n: None)
    monkeypatch.setattr(at, "_ddgs_search_with_retry", lambda q, n: None, raising=False)
    assert at.run_web_search("q")[1] == "No results found."
