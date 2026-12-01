"""Load a Threads post in headless Chromium and return a parsed ThreadPost.

Threads renders posts client-side, so a plain HTTP request gets an empty shell.
A real (logged-out) browser receives the post data as JSON embedded in the page.
"""

from __future__ import annotations

import httpx
from playwright.async_api import Browser, Playwright, async_playwright
from playwright.async_api import TimeoutError as PlaywrightTimeout

from .parser import (
    InvalidThreadsUrl,
    PostNotFound,
    ThreadPost,
    parse_post_html,
    parse_threads_url,
    pk_to_shortcode,
    post_url,
    share_url,
)


def _is_post_url(url: str) -> bool:
    try:
        parse_threads_url(url)
        return True
    except InvalidThreadsUrl:
        return False


async def resolve_share_url(url: str, max_hops: int = 5, transport: httpx.AsyncBaseTransport | None = None) -> str:
    """Follow a /share/ link's HTTP redirects until it lands on a /@user/post/CODE (or /t/CODE) URL.

    Uses httpx's default User-Agent on purpose: Threads answers plain HTTP clients with a 302 to the
    post, but answers browser User-Agents with a JS app shell that redirects client-side.
    """
    current = share_url(url) or url
    async with httpx.AsyncClient(follow_redirects=False, timeout=20, transport=transport) as client:
        for _ in range(max_hops):
            resp = await client.get(current)
            location = resp.headers.get("location")
            if not resp.is_redirect or not location:
                break
            current = str(resp.url.join(location))
            if _is_post_url(current):
                return current
    raise InvalidThreadsUrl(f"Share link did not lead to a Threads post (expired or invalid?): {url}")


_WAIT_FOR_POST_JS = """code => [...document.querySelectorAll('script[type="application/json"]')]
    .some(s => s.textContent.includes('"code":"' + code + '"'))"""


class ThreadsFetcher:
    """Holds one browser open so repeated extractions are fast. Use as an async context manager."""

    def __init__(self, timeout_ms: int = 30_000, max_ancestors: int = 50):
        self.timeout_ms = timeout_ms
        self.max_ancestors = max_ancestors
        self._pw: Playwright | None = None
        self._browser: Browser | None = None

    async def __aenter__(self) -> "ThreadsFetcher":
        await self.start()
        return self

    async def __aexit__(self, *exc) -> None:
        await self.close()

    async def start(self) -> None:
        self._pw = await async_playwright().start()
        self._browser = await self._pw.chromium.launch()

    async def close(self) -> None:
        if self._browser:
            await self._browser.close()
        if self._pw:
            await self._pw.stop()
        self._browser = self._pw = None

    async def _resolve_share_in_browser(self, url: str) -> str:
        """Fallback: let the browser run Threads' client-side redirect and report where it lands."""
        assert self._browser, "call start() first"
        context = await self._browser.new_context(locale="en-US")
        try:
            page = await context.new_page()
            await page.goto(share_url(url) or url, wait_until="domcontentloaded", timeout=self.timeout_ms)
            try:
                await page.wait_for_url(_is_post_url, timeout=self.timeout_ms)
            except PlaywrightTimeout:
                raise InvalidThreadsUrl(f"Share link did not lead to a Threads post (expired or invalid?): {url}") from None
            return page.url
        finally:
            await context.close()

    async def resolve(self, url: str) -> str:
        """Turn any supported link (post, /t/, or /share/) into a post URL."""
        if not share_url(url):
            return url
        try:
            return await resolve_share_url(url)
        except (InvalidThreadsUrl, httpx.HTTPError):
            return await self._resolve_share_in_browser(url)

    async def _load(self, canonical: str, code: str) -> str:
        assert self._browser, "call start() first"
        context = await self._browser.new_context(locale="en-US")
        try:
            page = await context.new_page()
            await page.goto(canonical, wait_until="domcontentloaded", timeout=self.timeout_ms)
            try:
                await page.wait_for_function(_WAIT_FOR_POST_JS, arg=code, timeout=self.timeout_ms)
            except PlaywrightTimeout:
                raise PostNotFound(f"Timed out waiting for post {code} to load") from None
            return await page.content()
        finally:
            await context.close()

    async def fetch(self, url: str, with_ancestors: bool = True) -> ThreadPost:
        """Fetch the post at `url`. For a reply, also fill `post.ancestors` (root first) with every post
        above it in the thread."""
        url = await self.resolve(url)
        canonical, code = parse_threads_url(url)
        post = parse_post_html(await self._load(canonical, code), canonical, with_ancestors)
        if with_ancestors:
            await self._complete_ancestors(post)
        return post

    async def _complete_ancestors(self, post: ThreadPost) -> None:
        """A reply's page embeds its ancestors, but deep threads may not include all of them. Load the
        page of the highest post we have's parent (each page brings that post's own ancestors) until we
        reach the root, an unavailable post, or the max_ancestors limit."""
        seen = {p.pk for p in [post, *post.ancestors]}
        while len(post.ancestors) < self.max_ancestors:
            top = post.ancestors[0] if post.ancestors else post
            if not top.reply_to_pk or top.reply_to_pk in seen:
                return
            parent_url = post_url(pk_to_shortcode(top.reply_to_pk), top.reply_to_author)
            canonical, code = parse_threads_url(parent_url)
            try:
                parent = parse_post_html(await self._load(canonical, code), canonical, with_replies=False)
            except PostNotFound:
                return  # deleted or private: leave top.reply_to_pk set so callers can see the gap
            new = [p for p in [*parent.ancestors, parent] if p.pk not in seen]
            if not new:
                return
            seen.update(p.pk for p in new)
            parent.ancestors = []
            post.ancestors = new + post.ancestors
        post.ancestors = post.ancestors[-self.max_ancestors:]


async def fetch_post(url: str, with_ancestors: bool = True) -> ThreadPost:
    async with ThreadsFetcher() as f:
        return await f.fetch(url, with_ancestors)
