import json

import pytest

from threads_extract.fetcher import ThreadsFetcher
from threads_extract.parser import index_posts, parse_post_html, pk_to_shortcode, post_url
from threads_extract.saver import thread_text


def _post(pk: int, user: str, text: str, parent: int | None = None, parent_user: str | None = None, **extra) -> dict:
    return {
        "pk": str(pk),
        "code": pk_to_shortcode(pk),
        "user": {"username": user},
        "caption": {"text": text},
        "text_post_app_info": {
            "is_reply": parent is not None,
            "reply_to_post_id": str(parent) if parent else None,
            "reply_to_author": {"username": parent_user} if parent_user else None,
        },
        **extra,
    }


def _reply_page(target: dict, ancestors: list[dict], others: list[dict] = ()) -> str:
    """Mimic Threads: the target post in one blob, its ancestors under containing_thread in another, and
    replies/suggested posts elsewhere."""
    blobs = [
        {"require": [{"__bbox": {"result": {"data": {"media": target}}}}]},
        {"require": [{"__bbox": {"result": {"data": {"media": {
            "pk": target["pk"],
            "text_post_app_info": {"containing_thread": {"posts": {"edges": [{"node": a} for a in ancestors]}}},
        }}}}}]},
        {"require": [{"__bbox": {"result": {"data": {"media": o}}}} for o in others]},
    ]
    scripts = "".join(f'<script type="application/json" data-sjs>{json.dumps(b)}</script>' for b in blobs)
    return f"<html>{scripts}</html>"


ROOT = _post(4042196197461688295, "abc2_111", "root post")
MID = _post(4042220118096423983, "nguyenngoc1470", "first reply", parent=4042196197461688295, parent_user="abc2_111")
TARGET = _post(4042221043302240268, "abc2_111", "second reply", parent=4042220118096423983, parent_user="nguyenngoc1470")
CHILD = _post(4042222553141604475, "nguyenngoc1470", "reply to target", parent=4042221043302240268, parent_user="abc2_111")
UNRELATED = _post(4019410594146892104, "someone", "suggested post")


def _url(p: dict) -> str:
    return post_url(p["code"], p["user"]["username"])


@pytest.mark.parametrize("pk, code", [
    ("4042221043302240268", "DgY2p9No5AM"),
    ("4042196197461688295", "DgYxAZuI3_n"),
    (4042220118096423983, "DgY2cfjEywv"),
])
def test_pk_to_shortcode(pk, code):
    assert pk_to_shortcode(pk) == code


def test_reply_page_yields_ancestors_root_first():
    html = _reply_page(TARGET, [ROOT, MID], others=[CHILD, UNRELATED])
    p = parse_post_html(html, _url(TARGET))
    assert p.text == "second reply"
    assert p.reply_to_pk == MID["pk"] and p.reply_to_author == "nguyenngoc1470"
    assert [(a.author, a.text) for a in p.ancestors] == [("abc2_111", "root post"), ("nguyenngoc1470", "first reply")]
    assert p.ancestors[0].url == "https://www.threads.com/@abc2_111/post/DgYxAZuI3_n"
    assert p.ancestors_complete
    assert len(index_posts(html)) == 5


def test_top_level_post_has_no_ancestors():
    p = parse_post_html(_reply_page(ROOT, []), _url(ROOT))
    assert p.ancestors == [] and p.reply_to_pk is None and p.ancestors_complete


def test_missing_parent_leaves_gap():
    p = parse_post_html(_reply_page(TARGET, [MID]), _url(TARGET))
    assert [a.text for a in p.ancestors] == ["first reply"]
    assert not p.ancestors_complete
    assert p.to_dict()["ancestors_complete"] is False


def test_without_ancestors():
    p = parse_post_html(_reply_page(TARGET, [ROOT, MID]), _url(TARGET), with_ancestors=False)
    assert p.ancestors == [] and p.reply_to_pk == MID["pk"]


class _FakeFetcher(ThreadsFetcher):
    """Serves canned pages instead of launching a browser."""

    def __init__(self, pages: dict[str, str], **kw):
        super().__init__(**kw)
        self.pages = pages
        self.loaded: list[str] = []

    async def _load(self, canonical: str, code: str) -> str:
        from threads_extract.parser import PostNotFound

        self.loaded.append(code)
        if code not in self.pages:
            raise PostNotFound(code)
        return self.pages[code]


@pytest.mark.asyncio
async def test_fetch_loads_parent_pages_when_ancestors_not_embedded():
    # CHILD's page only embeds its immediate parent (TARGET), so the fetcher loads MID's page, which
    # brings ROOT along with it.
    pages = {CHILD["code"]: _reply_page(CHILD, [TARGET]), MID["code"]: _reply_page(MID, [ROOT])}
    f = _FakeFetcher(pages)
    p = await f.fetch(_url(CHILD))
    assert [a.text for a in p.ancestors] == ["root post", "first reply", "second reply"]
    assert p.ancestors_complete
    assert f.loaded == [CHILD["code"], MID["code"]]
    assert all(a.ancestors == [] for a in p.ancestors)


@pytest.mark.asyncio
async def test_fetch_uses_embedded_ancestors_without_extra_loads():
    f = _FakeFetcher({TARGET["code"]: _reply_page(TARGET, [ROOT, MID])})
    p = await f.fetch(_url(TARGET))
    assert [a.text for a in p.ancestors] == ["root post", "first reply"]
    assert f.loaded == [TARGET["code"]]


@pytest.mark.asyncio
async def test_fetch_stops_at_unavailable_parent():
    f = _FakeFetcher({TARGET["code"]: _reply_page(TARGET, [MID])})  # ROOT can't be loaded
    p = await f.fetch(_url(TARGET))
    assert [a.text for a in p.ancestors] == ["first reply"]
    assert not p.ancestors_complete


@pytest.mark.asyncio
async def test_fetch_respects_max_ancestors():
    f = _FakeFetcher({TARGET["code"]: _reply_page(TARGET, [MID]), MID["code"]: _reply_page(MID, [ROOT])}, max_ancestors=1)
    p = await f.fetch(_url(TARGET))
    assert [a.text for a in p.ancestors] == ["first reply"]
    assert not p.ancestors_complete


def test_thread_text():
    p = parse_post_html(_reply_page(TARGET, [ROOT, MID]), _url(TARGET))
    out = thread_text(p)
    assert out.index("root post") < out.index("first reply") < out.index(">>> [2] @abc2_111")
