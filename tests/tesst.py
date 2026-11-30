import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient

load_dotenv(override=True)

url = os.getenv("QDRANT_URL")
api_key = os.getenv("QDRANT_API_KEY")

print("URL configured:", bool(url))
print("API key configured:", bool(api_key))

try:
    client = QdrantClient(
        url=url,
        api_key=api_key,
        timeout=30
    )

    collections = client.get_collections()

    print("\nQdrant connection successful!")
    print("Collections:")

    for collection in collections.collections:
        print("-", collection.name)

except Exception as e:
    print("\nQdrant connection failed:")
    print(type(e).__name__, str(e))