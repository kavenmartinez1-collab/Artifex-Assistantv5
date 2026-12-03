"""Search results with no host (SearXNG Brave "http:///go/v1/..." stubs) are dropped.

2026-12-03 bench v20: the model picked such a result for the SWF tag table and got
"URL blocked: No hostname in URL", losing ~50 rounds before it found the page again.
"""

from tools import agent_tools as at


def _fake_gateway(results):
    def post(endpoint, payload):
        assert endpoint == "/search"
        return True, {"results": results}
    return post


def test_hostless_results_dropped(monkeypatch):
    monkeypatch.setattr(at, "_check_gateway", lambda: True)
    monkeypatch.setattr(at, "_gateway_post", _fake_gateway([
        {"title": "Brave stub", "url": "http:///go/v1/AbC", "snippet": "x"},
        {"title": "Tag list", "url": "https://open-flash.github.io/documentation/swf/tags/", "snippet": "y"},
    ]))
    ok, out = at.run_web_search("swf tags", max_results=5)
    assert ok
    assert "go/v1" not in out
    assert "open-flash.github.io" in out


def test_trimmed_to_max_results(monkeypatch):
    monkeypatch.setattr(at, "_check_gateway", lambda: True)
    monkeypatch.setattr(at, "_gateway_post", _fake_gateway([
        {"title": f"r{i}", "url": f"https://example.com/{i}", "snippet": ""} for i in range(10)
    ]))
    ok, out = at.run_web_search("q", max_results=3)
    assert out.count("https://example.com/") == 3


def test_all_hostless_falls_through(monkeypatch):
    monkeypatch.setattr(at, "_check_gateway", lambda: True)
    monkeypatch.setattr(at, "_gateway_post", _fake_gateway([
        {"title": "stub", "url": "http:///go/v1/x", "snippet": ""},
    ]))
    monkeypatch.setattr(at, "_ddgs_search_with_retry", lambda q, n: None)
    monkeypatch.setattr(at, "_search_ddg_lite", lambda q, n=8: None)
    ok, out = at.run_web_search("q", max_results=3)
    assert "go/v1" not in out
