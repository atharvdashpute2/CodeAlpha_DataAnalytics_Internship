
import requests
from bs4 import BeautifulSoup
import csv
import json
import time
import os

from urllib.parse import urljoin
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from requests.exceptions import RequestException

# --------------------------------
# 1. Website Configuration
# --------------------------------

BASE_URL = "https://books.toscrape.com/"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0 Safari/537.36"
}

books_data = []

# --------------------------------
# 2. Create Requests Session
# --------------------------------

session = requests.Session()

retry_strategy = Retry(
    total=5,
    connect=5,
    read=5,
    status=5,
    backoff_factor=1,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET"]
)

adapter = HTTPAdapter(max_retries=retry_strategy)

session.mount("https://", adapter)
session.mount("http://", adapter)

# --------------------------------
# 3. Save Data Function
# --------------------------------

def save_data():

    # Save CSV
    with open(
        "books_dataset.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        fieldnames = [
            "Title",
            "Price",
            "Rating",
            "Availability",
            "Product_URL",
            "Image_URL"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(books_data)

    # Save JSON
    with open(
        "books_dataset.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            books_data,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("Data saved successfully!")

# --------------------------------
# 4. Web Scraping Function
# --------------------------------

def scrape_books():

    current_url = BASE_URL
    page = 1

    while current_url:

        print(f"\nScraping page {page}...")

        try:

            response = session.get(
                current_url,
                headers=HEADERS,
                timeout=30
            )

            response.raise_for_status()

            soup = BeautifulSoup(
                response.text,
                "html.parser"
            )

            books = soup.select("article.product_pod")

            if not books:
                print("No books found. Stopping scraping.")
                break

            # Extract Book Information
            for book in books:

                title_tag = book.select_one("h3 a")
                price_tag = book.select_one(".price_color")
                rating_tag = book.select_one(".star-rating")
                availability_tag = book.select_one(".availability")
                image_tag = book.select_one("img")

                title = (
                    title_tag.get("title", "")
                    if title_tag else ""
                )

                price = (
                    price_tag.get_text(strip=True)
                    if price_tag else ""
                )

                rating = "Unknown"

                if rating_tag:

                    rating_classes = rating_tag.get("class", [])

                    rating = next(
                        (
                            x for x in rating_classes
                            if x != "star-rating"
                        ),
                        "Unknown"
                    )

                availability = (
                    availability_tag.get_text(" ", strip=True)
                    if availability_tag else "Unknown"
                )

                product_url = (
                    urljoin(
                        current_url,
                        title_tag.get("href", "")
                    )
                    if title_tag else ""
                )

                image_url = (
                    urljoin(
                        current_url,
                        image_tag.get("src", "")
                    )
                    if image_tag else ""
                )

                book_info = {
                    "Title": title,
                    "Price": price,
                    "Rating": rating,
                    "Availability": availability,
                    "Product_URL": product_url,
                    "Image_URL": image_url
                }

                books_data.append(book_info)

            print(f"Page {page} completed!")
            print(f"Books collected: {len(books_data)}")

            # Save after every page
            save_data()

            # Find Next Page
            next_page = soup.select_one("li.next a")

            if next_page:

                current_url = urljoin(
                    current_url,
                    next_page.get("href")
                )

            else:

                current_url = None

            page += 1

            # Small delay between requests
            time.sleep(1)

        except RequestException as error:

            print("\nConnection error:", error)
            print("Unable to scrape this page.")
            print("Saving collected data...")

            break

        except Exception as error:

            print("\nUnexpected error:", error)
            print("Saving collected data...")

            break

# --------------------------------
# 5. Main Program
# --------------------------------

if __name__ == "__main__":

    print("================================")
    print(" CODEALPHA WEB SCRAPING PROJECT")
    print("================================")

    try:

        scrape_books()

    finally:

        save_data()

        print("\n================================")
        print(" SCRAPING PROCESS FINISHED")
        print("================================")

        print("Total Books Collected:", len(books_data))

        print("\nGenerated Files:")

        print("1. books_dataset.csv")
        print("2. books_dataset.json")
