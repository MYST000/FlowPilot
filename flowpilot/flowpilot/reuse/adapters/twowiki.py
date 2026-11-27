"""Result validation for the 2Wiki search-and-fetch tool contract."""

from typing import Any

from .benchmark import BenchmarkRetrievalAdapter


class TwoWikiSearchFetchAdapter(BenchmarkRetrievalAdapter):
    def __init__(self) -> None:
        super().__init__("search")
        self.adapter_id = "twowiki_search_fetch_v1"

    def _valid_hit(self, hit: Any) -> bool:
        if not super()._valid_hit(hit):
            return False
        if (
            hit.get("fetch_ok") is not True
            or "fetch_error" in hit
            or hit.get("result_contract") != "twowiki-search-fetch-v1"
            or type(hit.get("page_revision_id")) is not int
            or hit["page_revision_id"] <= 0
            or type(hit.get("truncated")) is not bool
            or "next_sentence" not in hit
        ):
            return False
        sentences = hit.get("sentences")
        if not isinstance(sentences, list) or not all(
            isinstance(row, list)
            and len(row) == 2
            and type(row[0]) is int
            and row[0] == index
            and isinstance(row[1], str)
            and bool(row[1].strip())
            for index, row in enumerate(sentences)
        ):
            return False
        if hit["truncated"]:
            return type(hit["next_sentence"]) is int and hit["next_sentence"] == len(
                sentences
            )
        return hit["next_sentence"] is None


TWOWIKI_SEARCH_FETCH_ADAPTER = TwoWikiSearchFetchAdapter()
