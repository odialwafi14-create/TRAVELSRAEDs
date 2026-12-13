"""Example client. Install requests with: pip install requests"""
import os
import requests

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000/api/v1/recognize")
API_KEY = os.environ["API_KEY"]
IMAGE_PATH = os.getenv("IMAGE_PATH", "sample.webp")

with open(IMAGE_PATH, "rb") as image_file:
    response = requests.post(
        API_URL,
        headers={"X-API-Key": API_KEY, "X-Client-Request-ID": "python-client-001"},
        files={"file": (os.path.basename(IMAGE_PATH), image_file, "image/webp")},
        timeout=30,
    )
response.raise_for_status()
print(response.json())
