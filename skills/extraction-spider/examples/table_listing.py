"""Worked examples for the table engine — `parse_tables_from_response`
(emodels.extract.table), i.e. the `listing` extract mode.

Self-contained and runnable; asserts are real outputs of the current algorithm:

    PIPENV_IGNORE_VIRTUALENVS=1 PIPENV_PIPFILE=<emodels>/Pipfile \
        pipenv run python skills/extraction-spider/examples/table_listing.py

Unlike the clustering engine, this one operates on real HTML `<table>` elements
(via xpath): it scores candidate tables by how well their header row matches your
`columns`, then parses each row. Generic data ("Acme") — teaches the pattern.
"""
import re
from typing import Tuple

from emodels.scrapyutils.response import ExtractTextResponse
from emodels.extract.table import parse_tables_from_response
from emodels.extract.utils import Keyword, Constraints, Result


def resp(body: str, url: str = "https://example.com/list") -> ExtractTextResponse:
    return ExtractTextResponse(url=url, status=200, body=body.encode("utf-8"))


def table_basic():
    """Header row is matched to `columns`; every row becomes a record. A link in a
    cell yields an absolute `url` field automatically. The result includes whatever
    columns the table actually has (not only the requested ones)."""
    html = """<table>
      <tr><th>Symbol</th><th>ISIN</th><th>Name</th></tr>
      <tr><td>ACME</td><td>GB00ACME0001</td><td><a href="/c/acme">Acme Industries</a></td></tr>
      <tr><td>BETA</td><td>GB00BETA0002</td><td><a href="/c/beta">Beta Corp</a></td></tr>
    </table>"""
    results = parse_tables_from_response(
        resp(html), columns=(Keyword("symbol"), Keyword("isin"), Keyword("name"))
    )
    assert results == [
        {"symbol": "ACME", "isin": "GB00ACME0001", "name": "Acme Industries",
         "url": "https://example.com/c/acme"},
        {"symbol": "BETA", "isin": "GB00BETA0002", "name": "Beta Corp",
         "url": "https://example.com/c/beta"},
    ]


def with_validate_result():
    """validate_result(result, columns) -> bool rejects a candidate row. The engine
    fills every column on each row (empty string if absent), so test *truthy* values,
    not key presence, to drop blank rows."""
    def validate_result(result: Result, cols: Tuple[Keyword, ...]) -> bool:
        return sum(1 for c in cols if result.get(c)) >= 2   # >= 2 non-empty target fields

    html = """<table>
      <tr><th>Symbol</th><th>Name</th></tr>
      <tr><td>ACME</td><td>Acme Industries</td></tr>
      <tr><td></td><td></td></tr>
    </table>"""
    results = parse_tables_from_response(
        resp(html), columns=(Keyword("symbol"), Keyword("name")), validate_result=validate_result
    )
    assert results == [{"symbol": "ACME", "name": "Acme Industries"}]


def with_constraints_and_required_fields():
    """constraints drop a field whose value fails its pattern (regex, or the special
    keywords `date_type` / `url_type`); required_fields then drop rows missing any of
    them. Here the bad row's ISIN fails the regex, so the row is dropped."""
    html = """<table>
      <tr><th>Company name</th><th>ISIN code</th><th>Sector</th></tr>
      <tr><td>Acme Industries</td><td>GB00ACME0001</td><td>Tech</td></tr>
      <tr><td>Bad Row</td><td>N/A</td><td>Misc</td></tr>
    </table>"""
    results = parse_tables_from_response(
        resp(html),
        columns=(Keyword("company name"), Keyword("isin code"), Keyword("sector")),
        constraints=Constraints({Keyword("isin code"): re.compile(r"^[a-z0-9]{12}$", re.I)}),
        required_fields=(Keyword("company name"), Keyword("isin code")),
    )
    assert results == [{"company name": "Acme Industries", "isin code": "GB00ACME0001", "sector": "Tech"}]


def max_tables_multiple():
    """When one logical dataset is split across several tables with *different*
    headers, raise max_tables. Each matched table yields its own (partial) record;
    listing mode does NOT merge them — use `combined` mode for that (see combined.py)."""
    html = """
      <table><tr><th>Code</th><th>ISIN</th></tr>
             <tr><td>ACME</td><td>GB00ACME0001</td></tr></table>
      <table><tr><th>Industry</th><th>Sector</th></tr>
             <tr><td>Tech</td><td>Software</td></tr></table>
    """
    results = parse_tables_from_response(
        resp(html),
        columns=(Keyword("code"), Keyword("isin"), Keyword("industry"), Keyword("sector")),
        max_tables=2,
    )
    assert {tuple(sorted(r)) for r in results} == {("code", "isin"), ("industry", "sector")}


# dedupe_keywords=(...) : rows whose values in those fields repeat are treated as
# duplicates and dropped. Pass the subset of `columns` that identifies a record
# (e.g. isin / code / symbol).


if __name__ == "__main__":
    for fn in (table_basic, with_validate_result, with_constraints_and_required_fields, max_tables_multiple):
        fn()
        print(f"OK  {fn.__name__}")
    print("all table examples passed")
