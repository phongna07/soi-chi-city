import httpx
import pytest

from threads_extract.fetcher import resolve_share_url
from threads_extract.parser import InvalidThreadsUrl, parse_threads_url, share_url

POST = "https://www.threads.com/@ginnoji_07/post/DgXa13JlDKL?xmt=AQG0fW"


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://www.threads.com/share/E-IIp3yII", "https://www.threads.com/share/E-IIp3yII"),
        ("threads.net/share/E-IIp3yII?x=1", "https://www.threads.com/share/E-IIp3yII"),
        ("https://www.threads.com/@zuck/post/C27tpcvx77t", None),
    ],
)
def test_share_url(url, expected):
    assert share_url(url) == expected


def _transport(routes: dict[str, httpx.Response]):
    return httpx.MockTransport(lambda req: routes.get(str(req.url), httpx.Response(404)))


@pytest.mark.asyncio
async def test_resolve_share_follows_redirect_to_post():
    t = _transport({"https://www.threads.com/share/E-IIp3yII": httpx.Response(302, headers={"location": POST})})
    resolved = await resolve_share_url("https://www.threads.com/share/E-IIp3yII", transport=t)
    assert parse_threads_url(resolved) == ("https://www.threads.com/@ginnoji_07/post/DgXa13JlDKL", "DgXa13JlDKL")


@pytest.mark.asyncio
async def test_resolve_share_follows_relative_multi_hop():
    t = _transport({
        "https://www.threads.com/share/abc": httpx.Response(302, headers={"location": "/share/def"}),
        "https://www.threads.com/share/def": httpx.Response(301, headers={"location": "/@u/post/XYZ"}),
    })
    assert await resolve_share_url("https://www.threads.com/share/abc", transport=t) == "https://www.threads.com/@u/post/XYZ"


@pytest.mark.asyncio
async def test_resolve_share_dead_link():
    t = _transport({"https://www.threads.com/share/dead": httpx.Response(302, headers={"location": "https://www.threads.com/login"})})
    with pytest.raises(InvalidThreadsUrl):
        await resolve_share_url("https://www.threads.com/share/dead", transport=t)
