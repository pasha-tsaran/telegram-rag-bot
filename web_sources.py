"""Public HTML pages and the bot's open API tool."""
import ipaddress
import re
import socket
import time
from dataclasses import dataclass
from urllib.parse import urldefrag, urljoin, urlsplit

import certifi
import requests
import urllib3
from bs4 import BeautifulSoup
from requests.utils import requote_uri

MAX_BYTES = 2 * 1024 * 1024
CHUNK_SIZE = 1200
OVERLAP = 160
FACT_URL = "https://catfact.ninja/fact"


class SourceError(ValueError):
    """A message suitable for someone adding a source."""


@dataclass
class Page:
    url: str
    title: str
    chunks: list[str]


def split_text(text: str) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + CHUNK_SIZE // 2, end)
            if boundary > start:
                end = boundary
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = end - OVERLAP
        next_word = text.find(" ", start, end)
        if next_word >= 0:
            start = next_word + 1
    return chunks


def parse_page(url: str, data: bytes, charset: str | None = None) -> Page:
    soup = BeautifulSoup(data, "html.parser", from_encoding=charset)
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    for item in soup.select("script, style, nav, header, footer, aside, form, noscript, template, [hidden]"):
        item.decompose()
    article = soup.select_one("article") or soup.select_one("main") or soup.body or soup
    text = " ".join(article.stripped_strings)
    text = " ".join(text.split())
    if not text:
        raise SourceError("На странице нет доступного текста. Нужна HTML-страница со статьёй.")
    return Page(url, title[:180] or urlsplit(url).hostname or url, split_text(text))


def public_target(url: str):
    if len(url) > 2048 or any(ord(char) < 33 for char in url) or "\\" in url:
        raise SourceError("Проверьте адрес страницы.")
    try:
        parts = urlsplit(url)
        port = parts.port
        host = (parts.hostname or "").encode("idna").decode("ascii")
    except (ValueError, UnicodeError) as exc:
        raise SourceError("Не удалось разобрать адрес страницы.") from exc
    if (parts.scheme not in {"https", "http"} or not host or parts.username is not None
            or parts.password is not None or port not in {None, 80, 443} or "%" in host):
        raise SourceError("Укажите общедоступный HTTP(S)-адрес без логина и пароля.")
    port = port or (443 if parts.scheme == "https" else 80)
    try:
        addresses = [ipaddress.ip_address(info[4][0]) for info in
                     socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)]
    except OSError as exc:
        raise SourceError("Не удалось найти сайт по этому адресу.") from exc
    if not addresses or any(not ip.is_global or ip.is_multicast or
                            (ip.version == 6 and (ip.ipv4_mapped or ip.sixtofour or ip.teredo
                             or ip in ipaddress.ip_network("64:ff9b::/96"))) for ip in addresses):
        raise SourceError("Можно добавлять только страницы из открытого интернета.")
    return parts, host, port, str(addresses[0])


def read_page(url: str) -> Page:
    url = urldefrag(url.strip()).url
    deadline = time.monotonic() + 30
    for _ in range(5):
        parts, host, port, address = public_target(url)
        # Pin the TCP connection to the validated IP. TLS and Host use the original name.
        if parts.scheme == "https":
            pool = urllib3.HTTPSConnectionPool(address, port, server_hostname=host,
                                              assert_hostname=host, ca_certs=certifi.where())
        else:
            pool = urllib3.HTTPConnectionPool(address, port)
        authority = f"[{host}]" if ":" in host else host
        path = requote_uri((parts.path or "/") + ("?" + parts.query if parts.query else ""))
        try:
            with pool, pool.urlopen(
                "GET", path, redirect=False, retries=False, preload_content=False,
                timeout=urllib3.Timeout(connect=5, read=8),
                headers={"Host": f"{authority}:{port}", "Accept": "text/html",
                         "Accept-Encoding": "identity", "User-Agent": "TelegramRagReader/1.0"},
            ) as response:
                if response.status in {301, 302, 303, 307, 308}:
                    target = response.headers.get("Location")
                    if not target:
                        raise SourceError("Сайт прислал перенаправление без адреса.")
                    url = urldefrag(urljoin(url, target)).url
                    continue
                if response.status != 200:
                    raise SourceError(f"Страница недоступна (HTTP {response.status}).")
                mime = response.headers.get("Content-Type", "")
                if mime.partition(";")[0].strip().lower() not in {"text/html", "application/xhtml+xml"}:
                    raise SourceError("По ссылке нужен HTML-документ.")
                if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                    raise SourceError("Сайт не предоставил запрошенную несжатую HTML-страницу.")
                data = bytearray()
                while block := response.read1(65536, decode_content=False):
                    data.extend(block)
                    if len(data) > MAX_BYTES or time.monotonic() > deadline:
                        raise SourceError("Страница слишком велика или слишком долго загружается.")
                encoding = re.search(r"""charset\s*=\s*["']?([\w.-]+)""", mime, re.I)
                return parse_page(url, bytes(data), encoding.group(1) if encoding else None)
        except (urllib3.exceptions.HTTPError, OSError) as exc:
            raise SourceError("Сайт не ответил или не удалось проверить соединение.") from exc
    raise SourceError("У страницы слишком много перенаправлений.")


def cat_fact() -> str:
    try:
        response = requests.get(FACT_URL, params={"max_length": 300}, timeout=(4, 8))
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise SourceError("Сервис фактов сейчас недоступен. Попробуйте позже.") from exc
    fact = data.get("fact") if isinstance(data, dict) else None
    if not isinstance(fact, str) or not fact.strip():
        raise SourceError("Сервис вернул ответ без текста факта.")
    return fact.strip()
