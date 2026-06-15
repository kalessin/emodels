"""Worked example for the combined engine — `parse_combined_from_response`
(emodels.extract.combined), i.e. the `combined` extract mode.

Self-contained and runnable; the assert is the real output:

    PIPENV_IGNORE_VIRTUALENVS=1 PIPENV_PIPFILE=<emodels>/Pipfile \
        pipenv run python skills/extraction-spider/examples/combined.py

`combined` runs BOTH the table engine and the clustering engine on the SAME page
and merges them into ONE record. Use it when part of the data is in an HTML
`<table>` and the rest is in labelled text around it. It forces max_tables >= 2.
Returns a single `Result` (dict), not a list.
"""
import re

from emodels.scrapyutils.response import ExtractTextResponse
from emodels.extract.combined import parse_combined_from_response
from emodels.extract.utils import Keyword, Constraints


def resp(body: str, url: str = "https://example.com/acme") -> ExtractTextResponse:
    return ExtractTextResponse(url=url, status=200, body=body.encode("utf-8"))


def combined_table_plus_text():
    # `code`, `isin`, `listing date` live in a small table; `title` (^###), `industry`
    # and `address` live in the surrounding text. One merged record comes back.
    html = """
      <h3>Acme Industries PLC</h3>
      <p>Industry: Technology</p>
      <p>Address: 1 Market St</p>
      <table>
        <tr><th>Code</th><th>ISIN</th><th>Listing date</th></tr>
        <tr><td>ACME</td><td>GB00ACME0001</td><td>1/11/2000</td></tr>
      </table>
    """
    result = parse_combined_from_response(
        resp(html),
        columns=(
            Keyword("^###"), Keyword("industry"), Keyword("address"),
            Keyword("code"), Keyword("isin"), Keyword("listing date"),
        ),
        constraints=Constraints({Keyword("isin"): re.compile(r"^[a-z0-9]{12}$", re.I)}),
        max_tables=2,
    )
    assert result == {
        "title": "Acme Industries PLC",
        "industry": "Technology",
        "address": "1 Market St",
        "code": "ACME",
        "isin": "GB00ACME0001",
        "listing date": "1/11/2000",
        "url": "https://example.com/acme",
    }


if __name__ == "__main__":
    combined_table_plus_text()
    print("OK  combined_table_plus_text")
    print("all combined examples passed")
