"""Hits threads.com for real. Run with: uv run pytest -m live"""

import pytest

from threads_extract import fetch_post

pytestmark = [pytest.mark.live, pytest.mark.asyncio]


async def test_image_post():
    p = await fetch_post("https://www.threads.net/@zuck/post/C27tpcvx77t")
    assert p.author == "zuck"
    assert "how it started" in p.text.lower()
    assert p.images and p.images[0].url.startswith("https://")


async def test_share_link():
    p = await fetch_post("https://www.threads.com/share/E-IIp3yII")
    assert p.shortcode == "DgXa13JlDKL"
    assert p.author == "ginnoji_07"
    assert p.url == "https://www.threads.com/@ginnoji_07/post/DgXa13JlDKL"


async def test_text_post():
    p = await fetch_post("https://www.threads.com/@zuck/post/DR0F9gkEj1q")
    assert "dear algo" in p.text
    assert p.media == []


async def test_nested_reply_share_link_includes_ancestors():
    p = await fetch_post("https://www.threads.com/share/GBN8qYwZP")
    assert p.shortcode == "DgY2p9No5AM"
    assert [a.shortcode for a in p.ancestors] == ["DgYxAZuI3_n", "DgY2cfjEywv"]
    assert p.ancestors_complete
    assert p.ancestors[-1].pk == p.reply_to_pk
