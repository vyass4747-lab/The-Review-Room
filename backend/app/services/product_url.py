import ipaddress
import json
import socket
import re
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

import requests
from bs4 import BeautifulSoup


TRACKING_PARAMETERS = {
    "fbclid",
    "gclid",
    "mc_cid",
    "mc_eid",
    "utm_campaign",
    "utm_content",
    "utm_medium",
    "utm_source",
    "utm_term",
}

SUPPORTED_MARKETPLACE_DOMAINS = {
    "amazon.in",
    "flipkart.com",
    "myntra.com",
    "nykaa.com",
    "purplle.com",
}


def extract_platform_product_id(product_url):
    parsed = urlparse(normalize_product_url(product_url))
    host = (parsed.hostname or "").lower()
    path = parsed.path
    query = dict(parse_qsl(parsed.query))

    if host == "amazon.in" or host.endswith(".amazon.in"):
        match = re.search(r"/(?:dp|gp/product|product-reviews)/([A-Z0-9]{10})", path, re.I)
        return ("amazon", match.group(1).upper()) if match else (None, None)

    if host == "flipkart.com" or host.endswith(".flipkart.com"):
        pid = query.get("pid")
        if not pid:
            match = re.search(r"[?&]pid=([A-Z0-9]{16})", parsed.query, re.I)
            pid = match.group(1) if match else None
        return ("flipkart", pid) if pid else (None, None)

    if host == "nykaa.com" or host.endswith(".nykaa.com"):
        match = re.search(r"/p/(\d+)", path)
        return ("nykaa", match.group(1)) if match else (None, None)

    if host == "myntra.com" or host.endswith(".myntra.com"):
        match = re.search(r"/(\d+)(?:/buy)?/?$", path)
        return ("myntra", match.group(1)) if match else (None, None)

    if host == "purplle.com" or host.endswith(".purplle.com"):
        match = re.search(r"/product/(?:[^/]+/)*(\d+)", path)
        return ("purplle", match.group(1)) if match else (None, None)

    return (None, None)


def normalize_product_url(value):
    raw = str(value or "").strip()
    parsed = urlparse(raw)

    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Product URL must use http or https.")

    host = (parsed.hostname or "").lower()

    if not host:
        raise ValueError("Product URL must include a valid hostname.")

    if parsed.username or parsed.password:
        raise ValueError("Credentials are not allowed in product URLs.")

    query = [
        (key, item)
        for key, item in parse_qsl(parsed.query, keep_blank_values=True)
        if key.lower() not in TRACKING_PARAMETERS
    ]

    return urlunparse(
        (
            parsed.scheme.lower(),
            parsed.netloc.lower(),
            parsed.path.rstrip("/") or "/",
            "",
            urlencode(query),
            "",
        )
    )


def _validate_public_host(host):
    try:
        addresses = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise ValueError("Product URL hostname could not be resolved.") from exc

    for address in addresses:
        ip = ipaddress.ip_address(address[4][0])

        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
            or ip.is_unspecified
        ):
            raise ValueError("Private or local product URLs are not allowed.")


def validate_product_url(value):
    normalized = normalize_product_url(value)
    parsed = urlparse(normalized)
    _validate_public_host(parsed.hostname)
    return normalized


def expand_product_url(product_url, timeout=10):
    """Follow redirects safely on short links (e.g., amzn.in, fkrt.it) returning final URL."""
    normalized = normalize_product_url(product_url)
    current = normalized
    headers = {"User-Agent": "Mozilla/5.0 (compatible; ReviewRoomBot/1.0)"}
    for _ in range(5):
        try:
            _validate_public_host(urlparse(current).hostname)
            resp = requests.head(current, headers=headers, timeout=timeout, allow_redirects=False)
            if resp.status_code in (405, 403):
                resp = requests.get(current, headers=headers, timeout=timeout, allow_redirects=False, stream=True)
            if resp.is_redirect or resp.is_permanent_redirect:
                loc = resp.headers.get("location")
                if not loc:
                    break
                next_url = normalize_product_url(urljoin(current, loc))
                _validate_public_host(urlparse(next_url).hostname)
                current = next_url
                continue
            break
        except Exception:
            break
    return current


def extract_identity_from_url(product_url):
    """Derive a clean best-effort (brand, product_name) from any product URL slug."""
    normalized = normalize_product_url(product_url)
    parsed = urlparse(normalized)
    host = (parsed.hostname or "").lower().removeprefix("www.")
    marketplace_hosts = {"amazon", "flipkart", "nykaa", "myntra", "purplle", "amzn", "fkrt"}

    ignore_segments = {"buy", "p", "dp", "gp", "product", "products", "product-reviews", "item", "pd", "reviews", "in", "en"}
    parts = [
        p for p in parsed.path.split("/")
        if p and p.lower() not in ignore_segments and not p.isdigit() and not re.fullmatch(r"itm[a-z0-9]+", p, re.I)
    ]

    slug = max(parts, key=len) if parts else ""
    words = [w for w in re.split(r"[-_]+", slug) if w and not re.fullmatch(r"b0[a-z0-9]{8}", w, re.I)]
    cleaned_name = " ".join(words).strip()

    host_label = host.split(".")[0].replace("-", " ").strip()
    is_marketplace = host_label.lower() in marketplace_hosts or any(
        host == d or host.endswith("." + d) for d in SUPPORTED_MARKETPLACE_DOMAINS
    )

    if is_marketplace and words:
        # Marketplace slugs almost always begin with the brand name
        # e.g. /minimalist-10-vitamin-c-serum/p/itm... -> brand="Minimalist", product_name="10 vitamin c serum"
        brand = words[0].title()
        product_name = " ".join(words[1:]).strip() or cleaned_name
    else:
        brand = host_label.title() if host_label else "Product"
        product_name = cleaned_name or f"Product {host_label}".strip()

    return {
        "brand": brand,
        "product_name": product_name,
        "normalized_url": normalized,
        "source_domain": host,
    }


def _extract_json_ld(soup):
    for script in soup.select('script[type="application/ld+json"]'):
        raw = script.string or script.get_text()

        if not raw:
            continue

        try:
            data = json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            continue

        pending = [data]

        while pending:
            item = pending.pop()

            if isinstance(item, list):
                pending.extend(item)
                continue

            if not isinstance(item, dict):
                continue

            item_type = str(item.get("@type") or "").casefold()

            if item_type in {"product", "individualproduct"}:
                yield item

            pending.extend(item.values())


def resolve_product_from_url(product_url):
    normalized = validate_product_url(product_url)

    response = requests.get(
        normalized,
        headers={"User-Agent": "Mozilla/5.0 (compatible; ReviewRoomBot/1.0)"},
        timeout=15,
        allow_redirects=False,
    )

    for _ in range(5):
        if response.is_redirect or response.is_permanent_redirect:
            location = response.headers.get("location")

            if not location:
                break

            normalized = validate_product_url(urljoin(normalized, location))
            response = requests.get(
                normalized,
                headers={
                    "User-Agent": "Mozilla/5.0 (compatible; ReviewRoomBot/1.0)"
                },
                timeout=15,
                allow_redirects=False,
            )
            continue

        break

    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")

    product_name = ""
    brand = ""

    for metadata in _extract_json_ld(soup):
        product_name = str(metadata.get("name") or "").strip() or product_name
        brand_value = metadata.get("brand")

        if isinstance(brand_value, dict):
            brand = str(brand_value.get("name") or "").strip() or brand
        elif brand_value:
            brand = str(brand_value).strip() or brand

    if not product_name:
        product_name = (
            soup.select_one('meta[property="og:title"]')
            or soup.select_one('meta[name="twitter:title"]')
        )

        if product_name:
            product_name = str(product_name.get("content") or "").strip()

    if not product_name:
        product_name = (soup.title.string or "").strip() if soup.title else ""

    if not brand:
        brand_meta = soup.select_one('meta[property="product:brand"]')

        if brand_meta:
            brand = str(brand_meta.get("content") or "").strip()

    host = urlparse(normalized).hostname or ""

    if not brand:
        brand = host.removeprefix("www.").split(".")[0].replace("-", " ").title()

    if not product_name:
        slug = urlparse(normalized).path.rstrip("/").split("/")[-1]
        product_name = slug.replace("-", " ").replace("_", " ").strip()

    if not brand or not product_name:
        raise ValueError("Could not resolve brand and product name from URL.")

    return {
        "brand": brand,
        "product_name": product_name,
        "normalized_url": normalized,
        "source_domain": host,
    }
