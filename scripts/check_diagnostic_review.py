"""Verify the generated read-only diagnostic page in a real Chromium browser.

Usage: python scripts/check_diagnostic_review.py --url http://127.0.0.1:8765/...
--out NEW_JSON. Inputs: served review.html and its images. Outputs: browser/image/
filter assertions and a compact verification JSON; never edits annotations.
Requires the optional playwright package and its Chromium installation.
"""
import argparse
import json
from pathlib import Path


def main():
    from playwright.sync_api import sync_playwright
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    output = Path(args.out)
    if output.exists():
        raise FileExistsError(output)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=['--no-sandbox', '--disable-gpu'])
        page = browser.new_page(viewport={'width': 1440, 'height': 1000})
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.goto(args.url)
        assert page.locator('article').count() == 64
        assert page.locator('input,textarea,button,form').count() == 0
        images = page.evaluate('''async () => {
            const urls = [...new Set([...document.querySelectorAll('img')].map(i=>i.src))];
            const bad = [];
            for (const url of urls) {
                const image = new Image(); image.src = url;
                try { await image.decode(); if (!image.naturalWidth) bad.push(url); }
                catch (_) { bad.push(url); }
            }
            return {count:urls.length, bad};
        }''')
        assert images['count'] == 32 and not images['bad'], images
        filters = {}
        for value in ('all', 'error', 'improve', 'harm'):
            page.locator('#filter').select_option(value)
            expected = 64 if value == 'all' else page.locator(f'article[data-{value}="1"]').count()
            observed = page.locator('article:visible').count()
            assert observed == expected, (value, expected, observed)
            filters[value] = observed
        page.locator('#filter').select_option('all')
        page.locator('summary').first.click()
        assert page.locator('svg').first.is_visible()
        assert page.locator('svg rect').count() == 128
        assert page.locator('svg circle').count() == 128
        assert not errors, errors
        result = dict(browser='chromium', url=args.url, cards=64, images=images,
                      filters=filters, overlays=True, page_errors=errors,
                      read_only=True, human_annotations_modified=False)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
        print(json.dumps(result, ensure_ascii=False))
        browser.close()


if __name__ == '__main__':
    main()
