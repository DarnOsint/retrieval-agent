"""
retrieval_agent.fetcher
~~~~~~~~~~~~~~~~~~~~~~~
ContentFetcher — download URLs, strip boilerplate HTML, and return clean
text together with page metadata.
"""

from __future__ import annotations

import re
import time
from urllib.parse import urljoin, urlparse

import httpx
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


class PageMetadata(BaseModel):
    """Metadata extracted from an HTML page."""

    title: str = ""
    description: str = ""
    og_title: str = ""
    og_description: str = ""
    og_image: str = ""
    canonical_url: str = ""
    author: str = ""
    published_date: str = ""
    language: str = ""


class FetchedDocument(BaseModel):
    """The result of fetching and parsing a single URL."""

    url: str
    final_url: str  # after redirects
    status_code: int
    content_type: str
    raw_html: str
    plain_text: str
    main_content: str
    metadata: PageMetadata
    fetch_time: float = Field(default_factory=time.time)
    elapsed_seconds: float = 0.0
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.status_code == 200 and not self.error

    @property
    def word_count(self) -> int:
        return len(self.main_content.split())


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------


class ContentFetcher:
    """
    Download web pages and extract their textual content.

    Parameters
    ----------
    timeout:
        HTTP request timeout in seconds (default 15).
    max_content_length:
        Maximum number of characters to retain from the page text.
        Longer pages are truncated (default 50 000).
    user_agent:
        User-Agent header sent with every request.
    """

    def __init__(
        self,
        timeout: float = 15.0,
        max_content_length: int = 50_000,
        user_agent: str = "retrieval-agent/1.0 (educational/research)",
    ) -> None:
        self._timeout = timeout
        self._max_content_length = max_content_length
        self._user_agent = user_agent
        self._client: httpx.Client | None = None

    # ------------------------------------------------------------------
    # HTTP helpers
    # ------------------------------------------------------------------

    def _get_client(self) -> httpx.Client:
        if self._client is None or self._client.is_closed:
            self._client = httpx.Client(
                timeout=self._timeout,
                headers={
                    "User-Agent": self._user_agent,
                    "Accept": "text/html,application/xhtml+xml,*/*;q=0.8",
                    "Accept-Language": "en-US,en;q=0.9",
                },
                follow_redirects=True,
            )
        return self._client

    def close(self) -> None:
        """Close the underlying HTTP client."""
        if self._client and not self._client.is_closed:
            self._client.close()

    # ------------------------------------------------------------------
    # Text extraction
    # ------------------------------------------------------------------

    def extract_text(self, html: str) -> str:
        """
        Strip all HTML tags and return plain text.

        This is a lightweight, regex-based approach suitable for most pages.
        Script, style, and comment blocks are removed first so their content
        does not bleed into the output.

        Parameters
        ----------
        html:
            Raw HTML string.

        Returns
        -------
        str
            Plain text with collapsed whitespace.
        """
        # Remove <script> and <style> blocks
        text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", html, flags=re.DOTALL | re.IGNORECASE)
        # Remove HTML comments
        text = re.sub(r"<!--.*?-->", " ", text, flags=re.DOTALL)
        # Remove all remaining tags
        text = re.sub(r"<[^>]+>", " ", text)
        # Decode common HTML entities
        entities = {
            "&amp;": "&", "&lt;": "<", "&gt;": ">", "&quot;": '"',
            "&#39;": "'", "&nbsp;": " ", "&mdash;": "—", "&ndash;": "–",
            "&lsquo;": "'", "&rsquo;": "'", "&ldquo;": '"', "&rdquo;": '"',
            "&hellip;": "…", "&copy;": "©", "&reg;": "®", "&trade;": "™",
        }
        for entity, char in entities.items():
            text = text.replace(entity, char)
        # Also handle numeric entities
        text = re.sub(r"&#(\d+);", lambda m: chr(int(m.group(1))), text)
        text = re.sub(r"&#x([0-9a-fA-F]+);", lambda m: chr(int(m.group(1), 16)), text)
        # Collapse whitespace
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def extract_main_content(self, html: str) -> str:
        """
        Heuristically extract the main article body from HTML.

        Strategy
        --------
        1. Try common semantic containers in priority order:
           ``<article>``, ``<main>``, ``[role=main]``, ``#content``,
           ``.content``, ``.post``, ``.article``, ``.entry``.
        2. Fall back to the ``<body>`` element.
        3. Apply ``extract_text`` to whatever block was selected.
        4. Truncate to ``max_content_length`` characters.

        Parameters
        ----------
        html:
            Raw HTML string.

        Returns
        -------
        str
            Clean main-body text, truncated to the configured limit.
        """
        # Priority list of patterns to try
        patterns = [
            r"<article[^>]*>(.*?)</article>",
            r"<main[^>]*>(.*?)</main>",
            r'role=["\']main["\'][^>]*>(.*?)</',
            r'id=["\'](?:main|content|article|post|entry)["\'][^>]*>(.*?)</\w+>',
            r'class=["\'][^"\']*(?:main|content|article|post|entry|body-text)[^"\']*["\'][^>]*>(.*?)</\w+>',
            r"<body[^>]*>(.*?)</body>",
        ]

        selected = ""
        for pattern in patterns:
            match = re.search(pattern, html, re.DOTALL | re.IGNORECASE)
            if match:
                selected = match.group(1)
                # Require at least 200 characters of actual text
                candidate = self.extract_text(selected)
                if len(candidate) >= 200:
                    return candidate[: self._max_content_length]

        # Absolute fallback: strip everything
        return self.extract_text(html)[: self._max_content_length]

    def get_metadata(self, html: str) -> PageMetadata:
        """
        Extract title, description, Open Graph tags, and other metadata
        from an HTML page.

        Parameters
        ----------
        html:
            Raw HTML string.

        Returns
        -------
        PageMetadata
        """

        def _meta(name_or_prop: str, attr: str = "name") -> str:
            pattern = (
                rf'<meta[^>]+{attr}=["\'](?:[^"\']*:)?{re.escape(name_or_prop)}["\'][^>]+'
                r'content=["\']([^"\']*)["\']'
            )
            m = re.search(pattern, html, re.IGNORECASE)
            if m:
                return m.group(1).strip()
            # Try reversed attribute order
            pattern2 = (
                r'<meta[^>]+content=["\']([^"\']*)["\'][^>]+'
                rf'{attr}=["\'](?:[^"\']*:)?{re.escape(name_or_prop)}["\']'
            )
            m2 = re.search(pattern2, html, re.IGNORECASE)
            return m2.group(1).strip() if m2 else ""

        # Title
        title_m = re.search(r"<title[^>]*>(.*?)</title>", html, re.IGNORECASE | re.DOTALL)
        title = re.sub(r"<[^>]+>", "", title_m.group(1)).strip() if title_m else ""

        # Canonical
        canon_m = re.search(
            r'<link[^>]+rel=["\']canonical["\'][^>]+href=["\']([^"\']+)["\']',
            html, re.IGNORECASE,
        )
        canonical = canon_m.group(1).strip() if canon_m else ""

        # Language
        lang_m = re.search(r'<html[^>]+lang=["\']([^"\']+)["\']', html, re.IGNORECASE)
        language = lang_m.group(1).strip() if lang_m else ""

        return PageMetadata(
            title=title,
            description=_meta("description"),
            og_title=_meta("og:title", attr="property"),
            og_description=_meta("og:description", attr="property"),
            og_image=_meta("og:image", attr="property"),
            canonical_url=canonical,
            author=_meta("author"),
            published_date=_meta("article:published_time", attr="property")
                           or _meta("datePublished", attr="itemprop"),
            language=language,
        )

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def fetch(self, url: str) -> FetchedDocument:
        """
        Download *url* and return a ``FetchedDocument`` with extracted text
        and metadata.

        On any HTTP or network error the document is returned with an
        ``error`` field set and ``status_code`` 0; the caller should check
        ``doc.ok`` before using the content.

        Parameters
        ----------
        url:
            The URL to fetch.

        Returns
        -------
        FetchedDocument
        """
        start = time.monotonic()
        try:
            client = self._get_client()
            resp = client.get(url)
            elapsed = time.monotonic() - start

            content_type = resp.headers.get("content-type", "")
            raw_html = resp.text

            # Only parse HTML-like content
            if "html" in content_type.lower() or not content_type:
                plain_text = self.extract_text(raw_html)
                main_content = self.extract_main_content(raw_html)
                metadata = self.get_metadata(raw_html)
            else:
                plain_text = raw_html[: self._max_content_length]
                main_content = plain_text
                metadata = PageMetadata()

            return FetchedDocument(
                url=url,
                final_url=str(resp.url),
                status_code=resp.status_code,
                content_type=content_type,
                raw_html=raw_html[: self._max_content_length * 2],
                plain_text=plain_text[: self._max_content_length],
                main_content=main_content,
                metadata=metadata,
                elapsed_seconds=elapsed,
            )

        except httpx.TimeoutException as exc:
            return FetchedDocument(
                url=url,
                final_url=url,
                status_code=0,
                content_type="",
                raw_html="",
                plain_text="",
                main_content="",
                metadata=PageMetadata(),
                elapsed_seconds=time.monotonic() - start,
                error=f"Timeout: {exc}",
            )
        except httpx.HTTPError as exc:
            return FetchedDocument(
                url=url,
                final_url=url,
                status_code=0,
                content_type="",
                raw_html="",
                plain_text="",
                main_content="",
                metadata=PageMetadata(),
                elapsed_seconds=time.monotonic() - start,
                error=f"HTTP error: {exc}",
            )
        except Exception as exc:  # noqa: BLE001
            return FetchedDocument(
                url=url,
                final_url=url,
                status_code=0,
                content_type="",
                raw_html="",
                plain_text="",
                main_content="",
                metadata=PageMetadata(),
                elapsed_seconds=time.monotonic() - start,
                error=f"Unexpected error: {exc}",
            )

    def fetch_many(self, urls: list[str]) -> list[FetchedDocument]:
        """
        Fetch multiple URLs sequentially and return results in the same order.

        Parameters
        ----------
        urls:
            List of URLs to fetch.

        Returns
        -------
        list[FetchedDocument]
        """
        return [self.fetch(url) for url in urls]

    def __enter__(self) -> "ContentFetcher":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
