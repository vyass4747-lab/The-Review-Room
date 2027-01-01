async def detect_review_provider(page):
    """Detect common official D2C / Shopify review widget providers."""
    print("\n[Provider Detector] Detecting review provider...")

    html = await page.content()
    html_lower = html.lower()

    if (
        "judge.me" in html_lower
        or "judgeme" in html_lower
        or "jdgm" in html_lower
    ):
        print("[Provider Detector] Judge.me detected")
        return "judgeme"

    if "loox.io" in html_lower or "loox-rating" in html_lower:
        print("[Provider Detector] Loox detected")
        return "loox"

    if "yotpo" in html_lower:
        print("[Provider Detector] Yotpo detected")
        return "yotpo"

    if "okendo" in html_lower or "oke-reviews" in html_lower:
        print("[Provider Detector] Okendo detected")
        return "okendo"

    if "stamped.io" in html_lower or "stamped-reviews" in html_lower:
        print("[Provider Detector] Stamped detected")
        return "stamped"

    if "junip" in html_lower:
        print("[Provider Detector] Junip detected")
        return "junip"

    if '"@type":"review"' in html_lower or '"@type": "review"' in html_lower:
        print("[Provider Detector] JSON-LD reviews detected")
        return "json_ld"

    print("[Provider Detector] Unknown review provider")
    return "unknown"
