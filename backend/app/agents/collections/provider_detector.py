async def detect_review_provider(page):

    print(
        "\n[Provider Detector] "
        "Detecting review provider..."
    )

    html = await page.content()

    html_lower = html.lower()

    if (
        "judge.me" in html_lower
        or "judgeme" in html_lower
        or "jdgm" in html_lower
    ):

        print(
            "[Provider Detector] "
            "Judge.me detected"
        )

        return "judgeme"

    print(
        "[Provider Detector] "
        "Unknown review provider"
    )

    return "unknown"