import json

import pytest

from threads_extract.parser import (
    InvalidThreadsUrl,
    PostNotFound,
    parse_post_html,
    parse_threads_url,
)


@pytest.mark.parametrize(
    "url, canonical, code",
    [
        ("https://www.threads.com/@zuck/post/C27tpcvx77t", "https://www.threads.com/@zuck/post/C27tpcvx77t", "C27tpcvx77t"),
        ("https://www.threads.net/@zuck/post/C27tpcvx77t?xmt=abc", "https://www.threads.com/@zuck/post/C27tpcvx77t", "C27tpcvx77t"),
        ("threads.net/@some.user_1/post/Ab-_9/media", "https://www.threads.com/@some.user_1/post/Ab-_9", "Ab-_9"),
        ("  https://threads.net/t/CuVjWxcJ22Z/  ", "https://www.threads.com/t/CuVjWxcJ22Z", "CuVjWxcJ22Z"),
    ],
)
def test_parse_threads_url(url, canonical, code):
    assert parse_threads_url(url) == (canonical, code)


@pytest.mark.parametrize("url", ["https://www.instagram.com/p/abc/", "https://www.threads.com/@zuck", "hello"])
def test_parse_threads_url_rejects(url):
    with pytest.raises(InvalidThreadsUrl):
        parse_threads_url(url)


def _page(*posts):
    blob = {"require": [[{"__bbox": {"result": {"data": {"media": p}}}} for p in posts]]}
    return f'<html><script type="application/json" data-sjs>{json.dumps(blob)}</script></html>'


def _cands(*sizes):
    return {"candidates": [{"url": f"https://cdn/{w}x{h}.jpg?x=1", "width": w, "height": h} for w, h in sizes]}


USER = {"username": "zuck", "full_name": "Mark Zuckerberg"}


def test_single_image_picks_largest_candidate():
    post = {"code": "AAA", "user": USER, "caption": {"text": "hi 👋 xin chào"}, "media_type": 1,
            "image_versions2": _cands((320, 320), (1080, 1350), (640, 800)), "accessibility_caption": "a photo"}
    p = parse_post_html(_page(post), "https://www.threads.com/@zuck/post/AAA")
    assert p.text == "hi 👋 xin chào"
    assert p.author == "zuck"
    assert [(m.type, m.width, m.url) for m in p.media] == [("image", 1080, "https://cdn/1080x1350.jpg?x=1")]
    assert p.media[0].alt_text == "a photo"


def test_carousel_with_video():
    post = {"code": "BBB", "user": USER, "caption": {"text": "many"}, "media_type": 8,
            "image_versions2": {"candidates": []},
            "carousel_media": [
                {"media_type": 1, "image_versions2": _cands((1080, 1080))},
                {"media_type": 2, "image_versions2": _cands((720, 1280)), "video_versions": [{"url": "https://cdn/v.mp4"}],
                 "original_width": 720, "original_height": 1280},
            ]}
    p = parse_post_html(_page(post), "https://www.threads.com/@zuck/post/BBB")
    assert [m.type for m in p.media] == ["image", "video"]
    assert p.media[1].thumbnail_url == "https://cdn/720x1280.jpg?x=1"
    assert len(p.images) == 1


def test_text_only_falls_back_to_fragments_and_ignores_other_posts():
    other = {"code": "ZZZ", "user": {"username": "x"}, "caption": {"text": "related"}}
    post = {"code": "CCC", "user": USER, "caption": None, "media_type": 19,
            "text_post_app_info": {"text_fragments": {"fragments": [{"plaintext": "hello "}, {"plaintext": "@meta"}]}}}
    p = parse_post_html(_page(other, post), "https://www.threads.com/@zuck/post/CCC")
    assert p.text == "hello @meta"
    assert p.media == []


def test_missing_post():
    with pytest.raises(PostNotFound):
        parse_post_html(_page(), "https://www.threads.com/@zuck/post/DDD")
