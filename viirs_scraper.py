import os
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin

BASE_URL = "https://data.ngdc.noaa.gov/instruments/remote-sensing/passive/spectrometers-radiometers/imaging/viirs/vbd/v23/global-saa/daily/"
OUT_DIR = "vbd_csvs"

os.makedirs(OUT_DIR, exist_ok=True)

resp = requests.get(BASE_URL)
resp.raise_for_status()

soup = BeautifulSoup(resp.text, "html.parser")

for link in soup.find_all("a"):
    href = link.get("href")
    if not href:
        continue

    # grab CSVs (compressed or not)
    if href.endswith(".csv") or href.endswith(".csv.gz"):
        file_url = urljoin(BASE_URL, href)
        out_path = os.path.join(OUT_DIR, href)

        if os.path.exists(out_path):
            print(f"Skipping (already exists): {href}")
            continue

        print(f"Downloading {href}...")
        with requests.get(file_url, stream=True) as r:
            r.raise_for_status()
            with open(out_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)

print("Done.")
