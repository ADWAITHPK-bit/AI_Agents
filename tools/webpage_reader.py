import re
import socket
import ssl
from email.message import Message
from ipaddress import ip_address
from urllib.parse import unquote, urljoin, urlsplit

import pymupdf

from bs4 import BeautifulSoup
from tools.pdf_reader import render_pdf
from utils.source_urls import public_source
from langchain_core.tools import tool
from requests.certs import where as requests_ca_bundle
from urllib3 import HTTPConnectionPool, HTTPSConnectionPool, Timeout
from urllib3.util import parse_url


MAX_REDIRECTS = 5
MAX_PAGE_BYTES = 2 * 1024 * 1024
REDIRECT_STATUSES = {301, 302, 303, 307, 308}


class PageReadError(ValueError):
    pass


def _read_public_page(url: str):
    for _ in range(MAX_REDIRECTS + 1):
        target = parse_url(url)
        if target.scheme not in {"http", "https"} or not target.host or target.auth is not None:
            raise PageReadError("Provide a public HTTP or HTTPS URL without credentials.")

        hostname = target.host.strip("[]")
        port = target.port
        if port is None:
            if target.scheme == "https":
                port = 443
            else:
                port = 80
        if port == 0:
            raise PageReadError("Provide a valid HTTP or HTTPS port.")

        addresses = [
            ip_address(result[4][0])
            for result in socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
        ]
        for address in addresses:
            public_address = getattr(address, "ipv4_mapped", None) or address
            if (
                not public_address.is_global
                or public_address.is_multicast
                or public_address.is_reserved
                or getattr(public_address, "is_site_local", False)
            ):
                raise PageReadError("Webpage destinations must resolve to public addresses.")
        if not addresses:
            raise PageReadError("The webpage hostname did not resolve.")

        # Connect to a checked IP and keep the original host for HTTP and TLS.
        address = str(min(addresses, key=lambda item: item.version))
        timeout = Timeout(connect=5, read=15)
        if target.scheme == "https":
            tls_context = ssl.create_default_context()
            tls_context.load_verify_locations(cafile=requests_ca_bundle())
            pool = HTTPSConnectionPool(
                address,
                port=port,
                timeout=timeout,
                ssl_context=tls_context,
                server_hostname=hostname,
                assert_hostname=hostname,
            )
        else:
            pool = HTTPConnectionPool(address, port=port, timeout=timeout)

        host_header = target.host
        if target.port is not None:
            host_header = f"{target.host}:{port}"
        with pool:
            response = pool.urlopen(
                "GET",
                target.request_uri,
                headers={"Host": host_header, "User-Agent": "GAIA-Agent/1.0"},
                redirect=False,
                retries=False,
                preload_content=False,
            )
            try:
                if response.status in REDIRECT_STATUSES:
                    location = response.headers.get("Location")
                    if not location:
                        raise PageReadError("The webpage redirected without a destination.")
                    url = urljoin(url, location)
                    continue
                if not 200 <= response.status < 300:
                    raise PageReadError(f"HTTP status {response.status}.")
                content = response.read(MAX_PAGE_BYTES + 1, decode_content=True)
                if len(content) > MAX_PAGE_BYTES:
                    raise PageReadError("The webpage exceeds the 2 MiB download limit.")
                content_type = Message()
                if response.headers.get("Content-Type"):
                    content_type["Content-Type"] = response.headers["Content-Type"]
                mime = ""
                if content_type["Content-Type"]:
                    mime = content_type.get_content_type()
                return content, mime, content_type.get_content_charset(), url
            finally:
                response.close()

    raise PageReadError("The webpage exceeded the redirect limit.")


def extract_html(markup, *, focus="", encoding=None, base_url=None):
    options = {}
    if encoding:
        options["from_encoding"] = encoding
    soup = BeautifulSoup(markup, "html.parser", **options)
    for element in soup(["script", "style", "nav", "footer", "header", "noscript", "aside", "form"]):
        element.decompose()
    root = soup.find("main") or soup.find("article") or soup
    headings = ("h1", "h2", "h3", "h4", "h5", "h6")
    section = None
    if base_url:
        fragment = unquote(urlsplit(base_url).fragment)
        if fragment:
            anchor = root.find(id=fragment)
            if anchor is not None:
                if anchor.name in headings:
                    section = anchor
                else:
                    section = anchor.find_parent(headings)
    in_section = section is None
    blocks = []
    for element in root.find_all([*headings, "p", "li", "tr", "dt", "dd"]):
        if element is section:
            in_section = True
        elif not in_section:
            continue
        elif section is not None and element.name in headings and element.name <= section.name:
            break
        if element.find_parent(["tr", "li", "dt", "dd"]) is not None:
            continue
        if element.name == "tr":
            line = " | ".join(cell.get_text(" ", strip=True) for cell in element.find_all(["th", "td"]))
        else:
            line = element.get_text(" ", strip=True)
        if line:
            blocks.append(line)
    if not blocks:
        blocks = list(root.stripped_strings)
    terms = set(re.findall(r"\w{3,}", focus.casefold()))
    if terms:
        nearby_indexes = set()
        for index, line in enumerate(blocks):
            line_terms = re.findall(r"\w{3,}", line.casefold())
            if terms.intersection(line_terms):
                nearby_indexes.update((index - 1, index, index + 1))
        if nearby_indexes:
            focused_blocks = []
            for index, line in enumerate(blocks):
                if index in nearby_indexes:
                    focused_blocks.append(line)
            blocks = focused_blocks
    links = []
    if base_url:
        for anchor in root.find_all("a", href=True):
            target = public_source(urljoin(base_url, anchor["href"]))
            if target and urlsplit(target).path.lower().endswith(".pdf") and target not in links:
                links.append(target)
                if len(links) == 5:
                    break
    document = "\n".join(blocks)
    if len(document) > 6500:
        document = document[:6500] + "\n[Page excerpt clipped. Supply a specific focus.]"
    if links:
        document += "\nPDF links:\n" + "\n".join(links)[:1000]
    return document


@tool
def webpage_reader(url: str, focus: str = "", start_page: int = 1) -> str:
    """Read public HTML, plain text, or a small linked PDF. Give a focus phrase for long pages."""
    try:
        content, mime, charset, final_url = _read_public_page(url)
        if mime == "application/pdf" or (mime in {"", "application/octet-stream"} and content.startswith(b"%PDF-")):
            if not content.startswith(b"%PDF-"):
                raise PageReadError("Remote PDF has an invalid signature.")
            with pymupdf.open(stream=content, filetype="pdf") as document:
                return render_pdf(document, start_page)
        if mime == "text/plain":
            return content.decode(charset or "utf-8", errors="replace")[:6500] or "Webpage reading failed: Empty document."
        if mime not in {"", "text/html", "application/xhtml+xml"}:
            raise PageReadError("Unsupported content type.")
        return extract_html(content, focus=focus, encoding=charset, base_url=final_url) or "Webpage reading failed: Empty document."
    except PageReadError as error:
        return f"Webpage reading failed: {error}"
    except Exception as error:
        return f"Webpage reading failed: {type(error).__name__}"
