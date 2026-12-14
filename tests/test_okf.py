import os

from okflab import compile as okc
from okflab import okf
from okflab.metrics import em, f1


def test_resolve_both_forms():
    assert okf.resolve("/person/a.md", "/film/b.md") == "/film/b.md"
    assert okf.resolve("/person/a.md", "../film/b.md") == "/film/b.md"
    assert okf.resolve("/person/a.md", "./c.md#x") == "/person/c.md"
    assert okf.resolve("/person/a.md", "https://x.org/a.md") is None
    assert okf.resolve("/a.md", "../../etc/passwd") is None
    assert okf.resolve("/a.md", "/my%20page.md") == "/my page.md"


def test_parse_rules():
    fm, body = okf.parse("---\ntype: x\n---\nhello")
    assert fm == {"type": "x"} and body == "hello"
    assert okf.parse("no frontmatter")[0] is None


def test_plain_bundle(tmp_path):
    corpus = {"Ed Wood": "Ed Wood was an American filmmaker. He made Plan 9.",
              "Plan 9": "Plan 9 is a film by Ed Wood.",
              "Index": "A page whose title is a reserved-looking word."}
    out = str(tmp_path / "b")
    stats, path = okc.build(corpus, out, mode="plain")
    assert okf.check(out) == []
    b = okf.Bundle(out)
    assert len(b.concepts) == 3 and b.warnings == []
    assert b.concepts[path["Ed Wood"]]["links"] == [path["Plan 9"]]
    assert b.concepts[path["Plan 9"]]["links"] == [path["Ed Wood"]]
    assert os.path.exists(os.path.join(out, "index.md")) and os.path.exists(os.path.join(out, "article", "index.md"))
    root, _ = okf.parse(open(os.path.join(out, "index.md")).read())
    assert root["okf_version"] == "0.3"


def test_metrics():
    assert em("The Beatles", "beatles") == 1.0
    assert f1("yes", "no") == 0.0
    assert abs(f1("new york city", "new york") - 0.8) < 1e-9
