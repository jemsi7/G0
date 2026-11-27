"""Public search and text extraction. The agent can open an indexed search result."""
from dataclasses import dataclass
from html import unescape
from html.parser import HTMLParser
from ipaddress import ip_address
import json
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tempfile
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit
import xml.etree.ElementTree as ET

LIMIT = 1024 * 1024
UA = "G0LocalAssistant/1.0 (personal assistant; read-only search)"


class WebError(ValueError):
    pass


def plain(text):
    return " ".join(unescape(re.sub(r"<[^>]{1,500}>", " ", str(text or ""))).split())


def query_url(base, **params):
    return base + "?" + urlencode(params)


def query_text(value):
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= 320:
        raise WebError("검색어는 1~320자로 입력해 주세요.")
    return value.strip()


@dataclass
class Response:
    status: int
    mime: str
    redirect: str
    body: bytes


def get(url, resolve=None):
    curl = "/usr/bin/curl" if Path("/usr/bin/curl").is_file() else shutil.which("curl")
    if not curl:
        raise WebError("웹 도구를 실행하려면 curl이 필요합니다.")
    with tempfile.TemporaryDirectory() as tmp:
        body = Path(tmp)/"response"
        args = [curl, "--disable", "--silent", "--show-error", "--globoff", "--proto", "=https",
                "--connect-timeout", "4", "--max-time", "12", "--max-filesize", str(LIMIT),
                "--user-agent", UA, "--header", "Accept-Encoding: identity", "--output", str(body),
                "--write-out", "%{http_code}\n%{content_type}\n%{redirect_url}"]
        if resolve:
            args.extend(["--noproxy", "*", "--resolve", resolve])
        try:
            proc = subprocess.run([*args,"--url",url],capture_output=True,timeout=15)
        except subprocess.TimeoutExpired as exc:
            raise WebError("웹 서버 응답 시간이 초과되었습니다.") from exc
        if proc.returncode:
            raise WebError(f"웹 연결을 마치지 못했습니다 (curl {proc.returncode}).")
        if not body.exists() or body.stat().st_size > LIMIT:
            raise WebError("웹 응답 크기가 허용 범위를 넘었습니다.")
        meta = proc.stdout.decode("utf-8","replace").split("\n",2)
        if len(meta) != 3 or not meta[0].isdigit():
            raise WebError("웹 응답 상태를 읽을 수 없습니다.")
        return Response(int(meta[0]),meta[1].split(";")[0].lower(),meta[2],body.read_bytes())


def content(url):
    response = get(url)
    if response.status != 200:
        raise WebError(f"검색 공급자가 HTTP {response.status} 상태를 반환했습니다.")
    return response.body


def result(title, url, snippet, provider):
    return dict(title=plain(title)[:250], url=url, snippet=plain(snippet)[:550], provider=provider)


class SearchHTML(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows = []
        self.field = None
        self.href = ""
        self.parts = []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        classes = (values.get("class") or "").split()
        if tag == "a" and "result-link" in classes:
            self.field, self.href, self.parts = "title", values.get("href",""), []
        elif tag == "td" and "result-snippet" in classes and self.rows:
            self.field, self.parts = "snippet", []

    def handle_data(self, data):
        if self.field:
            self.parts.append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self.field == "title":
            url = urljoin("https://duckduckgo.com", self.href)
            if urlsplit(url).hostname in {"duckduckgo.com", "www.duckduckgo.com"}:
                url = parse_qs(urlsplit(url).query).get("uddg",[""])[0]
            if urlsplit(url).scheme in ("https","http") and urlsplit(url).hostname:
                self.rows.append(result("".join(self.parts),url,"","DuckDuckGo"))
            self.field = None
        elif tag == "td" and self.field == "snippet":
            self.rows[-1]["snippet"] = plain("".join(self.parts))[:550]
            self.field = None


def wiki(query):
    query = query_text(query)
    lang = "ko" if re.search("[가-힣]",query) else "en"
    origin = f"https://{lang}.wikipedia.org"
    raw = content(query_url(origin+"/w/api.php",action="query",list="search",srsearch=query,srlimit=5,format="json"))
    rows = json.loads(raw)["query"]["search"]
    return [result(i["title"],origin+"/?curid="+str(i["pageid"]),i["snippet"],"Wikipedia") for i in rows]


def papers(query):
    url = query_url("https://api.crossref.org/works",**{"query.bibliographic":query_text(query),"rows":5,
                                                      "select":"title,URL,DOI,published,container-title"})
    rows = json.loads(content(url))["message"]["items"]
    results = []
    for item in rows:
        title = next(iter(item.get("title") or []),"")
        if not title or not item.get("URL"):
            continue
        year = item.get("published",{}).get("date-parts",[[]])[0]
        journal = next(iter(item.get("container-title") or []),"")
        results.append(result(title,item["URL"]," · ".join(str(x) for x in [year[0] if year else "", journal,item.get("DOI","")] if x),"Crossref"))
    return results


def news(query):
    query = query_text(query)
    ko = bool(re.search("[가-힣]",query))
    url = query_url("https://news.google.com/rss/search",q=query,hl="ko" if ko else "en-US",
                    gl="KR" if ko else "US",ceid="KR:ko" if ko else "US:en")
    items = ET.fromstring(content(url)).findall("./channel/item")
    return [result(i.findtext("title"),i.findtext("link")," · ".join(filter(None,[i.findtext("source"),i.findtext("pubDate")])),"Google News")
            for i in items[:5] if i.findtext("link")]


def web_search(query):
    query = query_text(query)
    errors = []
    try:
        parser = SearchHTML()
        parser.feed(content(query_url("https://lite.duckduckgo.com/lite/",q=query)).decode("utf-8","replace"))
        if parser.rows:
            return {"provider":"DuckDuckGo","results":parser.rows[:5]}
        errors.append("DuckDuckGo에서 결과를 받지 못했습니다.")
    except (WebError, ValueError) as exc:
        errors.append(str(exc))
    for label, search in (("Wikipedia",wiki),("Google News",news)):
        try:
            rows = search(query)
            if rows:
                return {"provider":label,"notice":"일반 웹 검색 대신 "+label+" 검색 결과를 표시합니다.","results":rows}
        except (WebError, ValueError, KeyError, ET.ParseError) as exc:
            errors.append(str(exc))
    raise WebError("검색 결과를 가져오지 못했습니다. "+" ".join(errors))


def pin_url(url):
    info = urlsplit(url)
    try:
        host = (info.hostname or "").encode("idna").decode("ascii")
        valid = info.scheme=="https" and info.port in (None,443) and info.username is None and info.password is None
    except (ValueError, UnicodeError) as exc:
        raise WebError("열 수 없는 결과 주소입니다.") from exc
    if not valid or not host or not re.fullmatch(r"[A-Za-z0-9.-]+",host) or len(host)>253:
        raise WebError("검색 결과의 일반 공개 HTTPS 주소만 열 수 있습니다.")
    try:
        addresses = {ip_address(row[4][0]) for row in socket.getaddrinfo(host,443,type=socket.SOCK_STREAM)}
    except (ValueError, socket.gaierror) as exc:
        raise WebError("검색 결과 호스트를 확인하지 못했습니다.") from exc
    if not addresses or any(not a.is_global or a.is_multicast or a.is_reserved or
                            getattr(a,"ipv4_mapped",None) is not None for a in addresses):
        raise WebError("공개 웹 주소만 열 수 있습니다.")
    address = min(addresses, key=lambda a:(a.version,int(a)))
    return f"{host}:443:{address if address.version==4 else '['+str(address)+']'}"


class PageHTML(HTMLParser):
    skip = {"script","style","svg","nav","footer","noscript","template","head","form","iframe"}
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.hidden = []
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in self.skip:
            self.hidden.append(tag)

    def handle_endtag(self, tag):
        if tag in self.hidden:
            self.hidden = self.hidden[:self.hidden.index(tag)]

    def handle_data(self, data):
        if not self.hidden and data.strip():
            self.parts.append(data.strip())


def open_result(row):
    url = row["url"]
    for _ in range(4):
        res = get(url, resolve=pin_url(url))
        if 300 <= res.status < 400 and res.redirect:
            url = urljoin(url,res.redirect)
            continue
        if res.status != 200:
            raise WebError(f"결과 페이지가 HTTP {res.status} 상태를 반환했습니다.")
        if res.mime not in ("text/html","application/xhtml+xml","text/plain"):
            raise WebError("이 결과는 읽을 수 있는 HTML 또는 텍스트 문서가 아닙니다.")
        text = res.body.decode("utf-8","replace")
        if res.mime != "text/plain":
            parser=PageHTML()
            parser.feed(text)
            text=" ".join(parser.parts)
        text=" ".join(text.split())
        if not text:
            raise WebError("결과 페이지에 읽을 본문이 없습니다.")
        return {"title":row["title"],"url":url,"text":text[:3600],"truncated":len(text)>3600}
    raise WebError("결과 페이지의 주소 이동이 너무 많습니다.")

