"""Worked examples for the clustering engine — `extract_by_keywords`
(emodels.extract.cluster), i.e. the `item` and `tiles` extract modes.

Self-contained and runnable; the asserts are the real outputs of the current
algorithm. Run with the emodels venv, e.g.:

    PIPENV_IGNORE_VIRTUALENVS=1 PIPENV_PIPFILE=<emodels>/Pipfile \
        pipenv run python skills/extraction-spider/examples/clustering_item_tiles.py

The data is generic (example.com / "Acme") — it teaches the *pattern*, not any
real site. Each function shows: a tiny HTML body -> the markdown the engine sees
-> keywords/tuning -> the extracted record(s).
"""
from emodels.scrapyutils.response import ExtractTextResponse
from emodels.extract.cluster import extract_by_keywords
from emodels.extract.utils import Keyword, Text


def resp(body: str, url: str = "https://example.com/x") -> ExtractTextResponse:
    return ExtractTextResponse(url=url, status=200, body=body.encode("utf-8"))


def item_basic():
    """item mode: one record per page, fields found by their label in the markdown.
    The `^#` keyword matches a markdown H1 and lands under the `title` field; `url`
    is added automatically."""
    html = """
    <h1>Acme Industries PLC</h1>
    <p>ISIN: GB00ACME0001</p>
    <p>Sector: Technology</p>
    <p>Symbol: ACME</p>
    """
    result = extract_by_keywords(
        resp(html),
        keywords=(Keyword("^#"), Keyword("isin"), Keyword("sector"), Keyword("symbol")),
    )
    assert result[0] == {
        "title": "Acme Industries PLC",
        "isin": "GB00ACME0001",
        "sector": "Technology",
        "symbol": "ACME",
        "url": "https://example.com/x",
    }


def value_presets():
    """value_presets: inject a field the page doesn't expose (e.g. a code known from
    the listing/URL). If present and matching, it also boosts the group score."""
    html = "<h1>Acme Industries PLC</h1>"
    result = extract_by_keywords(
        resp(html),
        keywords=(Keyword("^#"),),
        value_presets={Keyword("symbol"): Text("ACME")},
    )
    assert result[0] == {"title": "Acme Industries PLC", "symbol": "ACME", "url": "https://example.com/x"}


def value_filters():
    """value_filters: down-score/discard candidate values matching noise patterns,
    so junk lines near a label don't win the field."""
    html = "<h1>Key Data</h1><p>Name: Acme Industries</p><p>Symbol: ACME</p>"
    result = extract_by_keywords(
        resp(html),
        keywords=(Keyword("name"), Keyword("symbol")),
        value_filters={Keyword("name"): (Text("Key Data"),)},
    )
    assert result[0] == {"name": "Acme Industries", "symbol": "ACME", "url": "https://example.com/x"}


def additional_regexes_regex():
    """additional_regexes (regex form): a precise per-field markdown regex when the
    plain label search is unreliable. Here ISIN is only present bolded in markdown
    (`**...**`)."""
    html = "<h2>Acme SE</h2><p>ISIN: **GB00ACME0001**</p><p>WKN: A1B2C3</p>"
    result = extract_by_keywords(
        resp(html),
        keywords=(Keyword("^##"), Keyword("wkn")),
        additional_regexes={Keyword("isin"): (r"isin: \*\*(.+?)\*\*",)},
    )
    assert result[0] == {
        "title": "Acme SE",
        "isin": "GB00ACME0001",
        "wkn": "A1B2C3",
        "url": "https://example.com/x",
    }


def additional_regexes_tid():
    """additional_regexes (tid form): restrict extraction to a markdown region tagged
    by css class/id/itemprop. `(None, ".company-title")` = default regex, only inside
    the `.company-title` element."""
    html = '<div class="company-title">ACME INDUSTRIES LIMITED</div><p>Symbol: ACME</p><p>Sector: Tech</p>'
    result = extract_by_keywords(
        resp(html),
        keywords=(Keyword("symbol"), Keyword("sector")),
        additional_regexes={Keyword("name"): ((None, ".company-title"),)},
    )
    assert result[0] == {
        "name": "ACME INDUSTRIES LIMITED",
        "symbol": "ACME",
        "sector": "Tech",
        "url": "https://example.com/x",
    }


def multiline_fields():
    """multiline_fields: by default a field takes only the text on the keyword's line.
    Allow N lines for fields whose value wraps (e.g. an address)."""
    html = "<h1>Acme</h1><p>Address: Level 8<br>210 George Street<br>Sydney NSW 2000</p><p>Symbol: ACME</p>"
    result = extract_by_keywords(
        resp(html),
        keywords=(Keyword("^#"), Keyword("address"), Keyword("symbol")),
        multiline_fields={Keyword("address"): 3},
    )
    r = result[0]
    assert r["title"] == "Acme" and r["symbol"] == "ACME"
    assert r["address"].count("\n") == 2          # spans 3 lines
    assert "210 George Street" in r["address"] and "Sydney NSW 2000" in r["address"]


def tiles_mode():
    """tiles mode: many repeated item blocks on one page -> one record per block.
    Returns ALL matching tiles (no single best record). No `url` is added per tile."""
    rows = [
        ("ACME", "GB00ACME0001", "2001"), ("BETA", "GB00BETA0002", "2009"),
        ("GMMA", "GB00GMMA0003", "2017"), ("DLTA", "GB00DLTA0004", "1990"),
        ("EPSI", "GB00EPSI0005", "2007"), ("ZETA", "GB00ZETA0006", "1973"),
    ]
    html = "".join(
        f"<div><p>Ticker: {tk}</p><p>ISIN: {isin}</p><p>Founded: {f}</p></div>" for tk, isin, f in rows
    )
    result = extract_by_keywords(
        resp(html),
        keywords=(Keyword("ticker"), Keyword("isin"), Keyword("founded")),
        tiles_mode=True,
    )
    assert len(result) == 6
    assert result[0] == {"ticker": "ACME", "isin": "GB00ACME0001", "founded": "2001"}
    assert {r["ticker"] for r in result} == {tk for tk, _, _ in rows}


# fill_fields (advanced, rare): a field with NO explicit label in the markdown but
# inferable from the text *between* two labelled fields. It must also appear in
# `keywords` to fix ordering. See references/markdown-extraction.md for when to use it.


if __name__ == "__main__":
    for fn in (
        item_basic, value_presets, value_filters, additional_regexes_regex,
        additional_regexes_tid, multiline_fields, tiles_mode,
    ):
        fn()
        print(f"OK  {fn.__name__}")
    print("all clustering examples passed")
