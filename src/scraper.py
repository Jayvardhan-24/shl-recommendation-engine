"""
SHL Product Catalog Scraper
Scrapes https://www.shl.com/solutions/products/product-catalog/
to extract Individual Test Solutions (not Pre-packaged Job Solutions).

Requirements:
- Must crawl SHL website
- Must find >= 377 Individual Test Solutions
- Extract: name, url, description, duration, adaptive_support, remote_support, test_type

Run this script when network access is available.
Results are saved to data/shl_catalog_scraped.json
"""

import requests
from bs4 import BeautifulSoup
import json
import time
import re
import os

BASE_URL = "https://www.shl.com"
CATALOG_URL = "https://www.shl.com/solutions/products/product-catalog/"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
}

TEST_TYPE_MAP = {
    "A": "Ability & Aptitude",
    "B": "Biodata & Situational Judgement",
    "C": "Competencies",
    "D": "Development & 360",
    "E": "Assessment Exercises",
    "K": "Knowledge & Skills",
    "P": "Personality & Behavior",
    "S": "Simulations",
}


def get_all_catalog_pages():
    """Paginate through the catalog and collect all assessment links."""
    all_items = []
    page = 1
    start = 0

    while True:
        params = {
            "start": start,
            "type": "1",  # Individual Test Solutions
            "ajax": "1",
        }
        try:
            url = f"{CATALOG_URL}?start={start}&type=1"
            resp = requests.get(url, headers=HEADERS, timeout=15)
            soup = BeautifulSoup(resp.text, "html.parser")

            # Find assessment rows/items
            rows = soup.find_all("tr", {"data-course-id": True})
            if not rows:
                rows = soup.select(".product-catalogue__row, .catalogue-row")

            if not rows:
                break

            for row in rows:
                # Extract link
                link_tag = row.find("a")
                if not link_tag:
                    continue
                href = link_tag.get("href", "")
                if not href.startswith("http"):
                    href = BASE_URL + href

                name = link_tag.get_text(strip=True)

                # Extract test types
                type_badges = row.find_all(class_=re.compile(r"badge|type|pill"))
                test_types = []
                for badge in type_badges:
                    abbrev = badge.get_text(strip=True).upper()
                    if abbrev in TEST_TYPE_MAP:
                        test_types.append(TEST_TYPE_MAP[abbrev])

                all_items.append({
                    "name": name,
                    "url": href,
                    "test_type": test_types,
                })

            # Check if more pages
            next_btn = soup.find("a", class_=re.compile(r"next|pagination"))
            if not next_btn:
                break

            start += len(rows)
            time.sleep(0.5)  # polite crawling

        except Exception as e:
            print(f"Error on page {page}: {e}")
            break

        page += 1

    return all_items


def scrape_assessment_detail(url: str) -> dict:
    """Scrape individual assessment page for full details."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        soup = BeautifulSoup(resp.text, "html.parser")

        # Description
        desc_tag = soup.find(class_=re.compile(r"description|overview|content"))
        description = desc_tag.get_text(strip=True)[:500] if desc_tag else ""

        # Duration
        duration = 0
        dur_text = soup.get_text()
        dur_match = re.search(r"(\d+)\s*(?:minutes?|mins?)", dur_text, re.IGNORECASE)
        if dur_match:
            duration = int(dur_match.group(1))

        # Adaptive support
        adaptive = "No"
        if "adaptive" in dur_text.lower():
            adaptive = "Yes"

        # Remote support
        remote = "Yes"
        if "remote" in dur_text.lower() and "not remote" not in dur_text.lower():
            remote = "Yes"

        # Test types
        test_types = []
        for abbrev, full_name in TEST_TYPE_MAP.items():
            pattern = re.compile(rf'\b{re.escape(abbrev)}\b')
            if pattern.search(dur_text) or full_name.lower() in dur_text.lower():
                test_types.append(full_name)

        return {
            "description": description,
            "duration": duration,
            "adaptive_support": adaptive,
            "remote_support": remote,
            "test_type": test_types,
        }
    except Exception as e:
        print(f"Error scraping {url}: {e}")
        return {"description": "", "duration": 0, "adaptive_support": "No",
                "remote_support": "Yes", "test_type": []}


def run_full_scrape(output_path: str = None):
    """
    Main scraping function.
    Crawls SHL catalog and saves results to JSON.
    """
    if output_path is None:
        output_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "shl_catalog_scraped.json"
        )

    print("=" * 60)
    print("SHL PRODUCT CATALOG SCRAPER")
    print("Target: Individual Test Solutions only")
    print("=" * 60)

    print("\n[1] Fetching catalog pages...")
    items = get_all_catalog_pages()
    print(f"    Found {len(items)} items from catalog listing")

    print("\n[2] Scraping individual assessment pages...")
    complete_catalog = []
    for i, item in enumerate(items):
        print(f"    [{i+1}/{len(items)}] {item['name'][:50]}...")
        details = scrape_assessment_detail(item["url"])
        item.update(details)
        complete_catalog.append(item)
        time.sleep(0.3)  # polite crawling

    print(f"\n[3] Saving {len(complete_catalog)} assessments to {output_path}")
    with open(output_path, "w") as f:
        json.dump(complete_catalog, f, indent=2)

    print(f"\nSCRAPE COMPLETE: {len(complete_catalog)} Individual Test Solutions scraped")
    if len(complete_catalog) < 377:
        print(f"WARNING: Expected >= 377, got {len(complete_catalog)}. "
              f"Check pagination or filtering.")
    return complete_catalog


if __name__ == "__main__":
    # NOTE: Run this script when network access to shl.com is available.
    # The scraped catalog will be saved and used by the recommendation engine.
    print("Starting SHL catalog scrape...")
    print("NOTE: Requires network access to https://www.shl.com")
    print("The current recommender uses a pre-built catalog.")
    print("Run this to refresh/expand the catalog.\n")
    catalog = run_full_scrape()
