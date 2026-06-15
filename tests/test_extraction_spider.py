"""Spider-level tests for ``emodels.extract.spider.ExtractionSpider``.

Unlike the other test modules (which exercise the lower-level extraction functions directly),
these drive a concrete ``ExtractionSpider`` subclass end to end, covering behaviour that lives
on the spider rather than in the extraction functions (e.g. ``drop_items`` post-processing).
"""
from typing import List, Tuple
from unittest import TestCase

from scrapy import Request
from scrapy.http import TextResponse

from emodels.extract.spider import ExtractionSpider
from emodels.extract.utils import Keyword, Result


# A tiny listing page: a real <table> with a "Type" column mixing shares and debt rows.
LISTING_HTML = """<html><body>
<table>
  <tr><th>Symbol</th><th>Name</th><th>Type</th></tr>
  <tr><td>ACME</td><td>Acme Industries</td><td>Common Shares</td></tr>
  <tr><td>GB2030</td><td>Gov Bond 2030</td><td>Debt</td></tr>
  <tr><td>BETA</td><td>Beta Corp</td><td>Preference Shares</td></tr>
  <tr><td>HB2031</td><td>Housing Bond 2031</td><td>Debt</td></tr>
</table>
</body></html>"""


class _ListingSpider(ExtractionSpider):
    name = "test_listing_spider"
    extract_mode = "listing"
    fields = (Keyword("symbol"), Keyword("name"), Keyword("type"))

    def validate_result(self, result: Result, columns: Tuple[Keyword, ...]) -> bool:
        return sum(c in result for c in columns) >= 2

    def adapt_result(self, result: Result, response: TextResponse) -> None:
        pass


class _ListingSpiderDropDebt(_ListingSpider):
    name = "test_listing_spider_drop_debt"
    # drop any row whose "type" is exactly "Debt" (keep the shares)
    drop_items = {Keyword("type"): ("^Debt$",)}


def _response(html: str) -> TextResponse:
    return TextResponse(url="https://example.com/all-listings", status=200, body=html.encode("utf-8"))


class DropItemsListingTests(TestCase):
    """Regression: ``drop_items`` must apply to the table/listing path, not only clustering."""

    def _extract_types(self, spider: ExtractionSpider) -> List[str]:
        results = spider.extract_items_from_page(_response(LISTING_HTML))
        # listing mode yields Result (dict) rows, never Request
        return [str(r[Keyword("type")]) for r in results if not isinstance(r, Request)]

    def test_listing_without_drop_items_keeps_all_rows(self):
        # control: no drop_items configured -> every row is returned, debt included
        types = self._extract_types(_ListingSpider())
        self.assertEqual(len(types), 4)
        self.assertEqual(types.count("Debt"), 2)

    def test_listing_drop_items_filters_matching_rows(self):
        # the fix: in listing mode, drop_items removes the matching (Debt) rows
        types = self._extract_types(_ListingSpiderDropDebt())
        self.assertEqual(len(types), 2)
        self.assertNotIn("Debt", types)
        self.assertEqual(sorted(types), ["Common Shares", "Preference Shares"])
