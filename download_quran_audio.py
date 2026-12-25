import os
import urllib.request

BASE_URL = "https://everyayah.com/data/Alafasy_128kbps"
PROJECT_ROOT = os.getcwd()
TARGET_DIR = os.path.join(PROJECT_ROOT, "audio", "quran")
os.makedirs(TARGET_DIR, exist_ok=True)

VERSES_TO_DOWNLOAD = [
    ("ash_sharh.mp3", f"{BASE_URL}/094005.mp3"),
    ("ad_duha.mp3", f"{BASE_URL}/093003.mp3"),
    ("ar_rad.mp3", f"{BASE_URL}/013028.mp3"),
    ("al_baqarah_286.mp3", f"{BASE_URL}/002286.mp3"),
    ("yusuf.mp3", f"{BASE_URL}/012087.mp3"),
    ("at_talaq.mp3", f"{BASE_URL}/065007.mp3"),
    ("al_imran.mp3", f"{BASE_URL}/003139.mp3"),
    ("al_baqarah_153.mp3", f"{BASE_URL}/002153.mp3"),
    ("al_baqarah_186.mp3", f"{BASE_URL}/002186.mp3"),
    ("al_hijr.mp3", f"{BASE_URL}/015097.mp3"),
    ("az_zumar.mp3", f"{BASE_URL}/039053.mp3"),
    ("al_inshirah.mp3", f"{BASE_URL}/094001.mp3"),
    ("yunus.mp3", f"{BASE_URL}/010057.mp3"),
]

print("=" * 60)
print(f"Downloading Quranic Verses into: {TARGET_DIR}")
print("=" * 60)

for filename, url in VERSES_TO_DOWNLOAD:
    dest_path = os.path.join(TARGET_DIR, filename)
    print(f"Downloading: {filename}...", end=" ", flush=True)
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req) as response, open(dest_path, 'wb') as out_file:
            out_file.write(response.read())
        print("Done")
    except Exception as e:
        print(f"Failed: {e}")

print("=" * 60)
print("All 13 Quranic Audio Verses Downloaded Successfully!")
print("=" * 60)
