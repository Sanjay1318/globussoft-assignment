"""
Task 1 - Amazon.in Laptop Scraper
Scrapes laptop listings from Amazon.in and saves to a timestamped CSV file.
"""

import requests
from bs4 import BeautifulSoup
import csv
import time
import random
from datetime import datetime
import os

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_URL = "https://www.amazon.in/s"
SEARCH_QUERY = "laptops"
MAX_PAGES = 5  # Increase to scrape more pages

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-IN,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Referer": "https://www.amazon.in/",
    "Connection": "keep-alive",
}


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def get_page(url: str, params: dict = None) -> BeautifulSoup | None:
    """Fetch a page and return a BeautifulSoup object, or None on failure."""
    try:
        response = requests.get(url, headers=HEADERS, params=params, timeout=15)
        response.raise_for_status()
        return BeautifulSoup(response.text, "html.parser")
    except requests.RequestException as e:
        print(f"[ERROR] Failed to fetch {url}: {e}")
        return None


def parse_products(soup: BeautifulSoup) -> list[dict]:
    """Extract product details from a search-results page."""
    products = []

    # Each product card sits inside a <div data-component-type="s-search-result">
    items = soup.find_all("div", {"data-component-type": "s-search-result"})

    for item in items:
        # --- Title ---
        title_tag = item.find("h2", class_="a-size-mini")
        if not title_tag:
            title_tag = item.find("h2")
        title = title_tag.get_text(strip=True) if title_tag else "N/A"

        # --- Rating ---
        rating_tag = item.find("span", class_="a-icon-alt")
        rating = rating_tag.get_text(strip=True) if rating_tag else "N/A"

        # --- Price ---
        price_tag = item.find("span", class_="a-price-whole")
        price = price_tag.get_text(strip=True).replace(",", "") if price_tag else "N/A"
        if price != "N/A":
            price = f"₹{price}"

        # --- Image URL ---
        img_tag = item.find("img", class_="s-image")
        image_url = img_tag["src"] if img_tag and img_tag.get("src") else "N/A"

        # --- Ad or Organic ---
        # Sponsored items contain a "Sponsored" label
        sponsored_tag = item.find(
            "span",
            string=lambda t: t and "sponsored" in t.lower() if t else False,
        )
        # Also check for data-component-type="sp-sponsored-result"
        is_ad = bool(sponsored_tag) or item.get("data-component-type") == "sp-sponsored-result"
        result_type = "Ad" if is_ad else "Organic"

        # --- Product URL ---
        link_tag = item.find("a", class_="a-link-normal", href=True)
        product_url = (
            "https://www.amazon.in" + link_tag["href"]
            if link_tag and link_tag["href"].startswith("/")
            else (link_tag["href"] if link_tag else "N/A")
        )

        products.append(
            {
                "Title": title,
                "Rating": rating,
                "Price": price,
                "Image URL": image_url,
                "Result Type": result_type,
                "Product URL": product_url,
            }
        )

    return products


def save_to_csv(products: list[dict], output_dir: str = ".") -> str:
    """Save the product list to a timestamped CSV file and return the filename."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(output_dir, f"amazon_laptops_{timestamp}.csv")

    fieldnames = ["Title", "Rating", "Price", "Image URL", "Result Type", "Product URL"]

    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(products)

    return filename


# ---------------------------------------------------------------------------
# Main scraper
# ---------------------------------------------------------------------------

def scrape_amazon_laptops(max_pages: int = MAX_PAGES) -> list[dict]:
    """Scrape Amazon.in laptop search results across multiple pages."""
    all_products = []

    for page_num in range(1, max_pages + 1):
        print(f"[INFO] Scraping page {page_num} ...")
        params = {
            "k": SEARCH_QUERY,
            "page": page_num,
            "ref": f"sr_pg_{page_num}",
        }

        soup = get_page(BASE_URL, params=params)
        if soup is None:
            print(f"[WARN] Skipping page {page_num} due to fetch error.")
            continue

        products = parse_products(soup)
        if not products:
            print(f"[INFO] No products found on page {page_num}. Stopping.")
            break

        print(f"[INFO] Found {len(products)} products on page {page_num}.")
        all_products.extend(products)

        # Polite delay to avoid getting blocked
        delay = random.uniform(2.0, 4.5)
        print(f"[INFO] Waiting {delay:.1f}s before next request ...")
        time.sleep(delay)

    return all_products


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("  Amazon.in Laptop Scraper — Task 1")
    print("=" * 60)

    products = scrape_amazon_laptops(max_pages=MAX_PAGES)

    if products:
        output_file = save_to_csv(products, output_dir=".")
        print(f"\n[SUCCESS] Scraped {len(products)} products.")
        print(f"[SUCCESS] Data saved to: {output_file}")
    else:
        print("\n[ERROR] No products scraped. Amazon may be blocking requests.")
        print("  Tips:")
        print("  - Try changing the User-Agent string.")
        print("  - Use a proxy or VPN.")
        print("  - Reduce MAX_PAGES and add longer delays.")
