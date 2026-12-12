"""Search sound libraries without acquiring or placing audio."""

from typing import Protocol


class SFXProvider(Protocol):
    """Return one page of candidates and whether another page is available."""

    def search(self, query: str, page: int, limit: int) -> tuple[list[dict], bool]:
        ...


def search_sfx(provider: SFXProvider, query: str, page: int, limit: int) -> dict:
    """Search a single selected provider with one-based pages."""
    if page < 1 or not 1 <= limit <= 10:
        raise ValueError("Use page >= 1 and limit between 1 and 10")
    results, more = provider.search(query.strip(), page, limit)
    return {"results": results, "next_page": page + 1 if more else None}
