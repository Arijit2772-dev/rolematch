import json
import httpx, numpy as np, pytest
from fastapi.testclient import TestClient
from rolematch import ingest
from rolematch.api import app
from rolematch.evaluate import QUERIES, metrics, paired_bootstrap
from rolematch.explain import explain, fallback, grounded
from rolematch.search import BM25, Index, passages, rrf, tokens

JOBS = [
    dict(id="a:1", company="A", title="Frontend Engineer", location="Bengaluru, India", url="u1", text="You will build React screens.\nWe value clear writing and care."),
    dict(id="a:2", company="A", title="Tax Manager", location="London", url="u2", text="File returns with governments.\nTravel is required each month."),
    dict(id="b:3", company="B", title="Backend Engineer", location="Pune, India", url="u3", text="Design APIs and PostgreSQL schemas.\nJoin the on-call rota each week."),
]

class FakeEmbedder:
    """Bag of words over a fixed vocabulary, so tests need no model download."""
    vocab = "react screens tax governments apis postgresql engineer build".split()
    def passages(self, texts): return np.array([[t.lower().count(w) + 1e-3 for w in self.vocab] for t in texts], dtype=np.float32)
    def query(self, text): return self.passages([text])[0]

@pytest.fixture
def index(): return Index(JOBS, FakeEmbedder())

def replies(*answers):
    calls = []
    def llm(messages):
        calls.append(list(messages)); return answers[len(calls) - 1]
    llm.calls = calls
    return llm

def test_tokens_keep_tech_names():
    assert tokens("I want C++, C# and Node.js.") == ["c++", "c#", "node.js"]

def test_clean_unescapes_and_keeps_lines():
    assert ingest.clean("&lt;p&gt;Build &amp;amp; ship&lt;/p&gt;&lt;ul&gt;&lt;li&gt;Go&lt;/li&gt;&lt;/ul&gt;") == "Build & ship\nGo"

def test_dedupe_merges_cities_only_for_identical_posts():
    same = dict(JOBS[0], id="a:9", location="Pune, India")
    out = ingest.dedupe([JOBS[0], same, JOBS[1]])
    assert [j["location"] for j in out] == ["Bengaluru, India; Pune, India", "London"]
    assert JOBS[0]["location"] == "Bengaluru, India"

def test_passages_cover_all_text_with_title():
    text = "\n".join(f"line {i} " + "word " * 30 for i in range(6))
    ps = passages(dict(title="T", text=text))
    assert len(ps) > 1 and all(p.startswith("T. ") for p in ps)
    assert all(any(f"line {i} " in p for p in ps) for i in range(6))

def test_bm25_rare_word_beats_common_word():
    s = BM25([["common", "rare"], ["common", "x"], ["common", "y"]]).scores(["common", "rare"])
    assert s.argmax() == 0 and s[1] == s[2] > 0

def test_bm25_unknown_word_and_empty_index():
    assert BM25([["a"]]).scores(["zzz"]).sum() == 0
    assert len(BM25([]).scores(["a"])) == 0

def test_rrf_rewards_agreement():
    assert rrf([[1, 2, 3], [2, 4, 1]])[0][0] == 2

@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_each_mode_finds_the_right_job(index, mode):
    assert index.rank("build react screens", mode)[0] == 0

def test_location_and_avoid_are_hard_limits(index):
    ok = index.allowed("india", ("on-call",))
    assert ok.tolist() == [True, False, False]
    assert index.rank("postgresql apis engineer", ok=ok) == [0]

def test_avoid_matches_whole_words(index):
    assert index.allowed(avoid=("car",)).all()       # must not match "care"
    assert index.allowed(avoid=("", "  ")).all()

def test_nothing_allowed_gives_nothing(index):
    assert index.rank("react", ok=index.allowed("mars")) == []

def test_vectors_are_cached(tmp_path):
    a = Index(JOBS, FakeEmbedder(), tmp_path)
    class Boom:
        def passages(self, t): raise AssertionError("should use the cache")
    assert np.array_equal(Index(JOBS, Boom(), tmp_path).vec, a.vec)

def test_grounded_ignores_case_and_spacing_only():
    assert grounded("build  REACT screens", JOBS[0]) and not grounded("build Vue screens", JOBS[0])

def test_explain_accepts_true_quote():
    e = explain("ui", JOBS[0], replies(json.dumps(dict(reason="You would build screens.", quote="build React screens"))))
    assert (e.source, e.attempts) == ("llm", 1)

def test_explain_retries_invented_quote_with_the_error():
    llm = replies(json.dumps(dict(reason="Great pay here.", quote="we pay a million")), json.dumps(dict(reason="You build screens.", quote="build React screens")))
    e = explain("ui", JOBS[0], llm)
    assert (e.source, e.attempts) == ("llm", 2)
    assert "not in the posting" in llm.calls[1][-1]["content"]

@pytest.mark.parametrize("bad", ["not json", "{}", json.dumps(dict(reason="Great pay here.", quote="we pay a million"))])
def test_explain_never_shows_ungrounded_reason(bad):
    e = explain("react screens", JOBS[0], replies(bad, bad))
    assert e.source == "extract" and grounded(e.quote, JOBS[0])

def test_explain_survives_llm_outage():
    def down(messages): raise httpx.ConnectError("down")
    assert explain("react", JOBS[0], down).source == "extract"

def test_fallback_handles_empty_posting():
    assert fallback("x", dict(JOBS[0], text="")).quote == "Frontend Engineer"

def test_metrics():
    m = metrics([5, 1, 9], {1})
    assert m["mrr"] == 0.5 and m["precision"] == 0.1 and 0 < m["ndcg"] < 1
    assert metrics([1, 2], {1, 2})["ndcg"] == pytest.approx(1)

def test_bootstrap_interval_contains_constant_gap():
    assert paired_bootstrap([.5] * 9, [.2] * 9) == pytest.approx((.3, .3))

def test_queries_are_well_formed():
    assert len(QUERIES) == 40 and len({q["want"] for q in QUERIES}) == 40

def test_api_match_and_validation(index):
    app.state.index, app.state.llm = index, None
    with TestClient(app) as c:
        r = c.post("/match", json=dict(want="react screens", location="India", avoid=["on-call"]))
        assert r.status_code == 200 and [m["title"] for m in r.json()] == ["Frontend Engineer"]
        assert c.post("/match", json=dict(want="")).status_code == 422
        assert c.get("/health").json() == {"jobs": 3, "llm": False}
        assert "RoleMatch" in c.get("/").text


def test_fallback_never_gives_a_vague_word_as_the_reason():
    from rolematch.explain import fallback
    job = {"title": "Growth", "text": "Own the queue that comes out of it and explain why now\nExplaining churn numbers to the product team weekly"}
    e = fallback("finding out why customers leave and explaining it with numbers", job)
    assert e.reason == "Mentions explaining, numbers" and e.quote.startswith("Explaining churn")
