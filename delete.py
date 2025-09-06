from qdrant_client import QdrantClient

# Connect to your local Qdrant instance
QDRANT_CLIENT = QdrantClient(host="localhost", port=6333)

# The name of the collection to delete
COLLECTION_NAME = "nursery_rhymes"

print(f"Attempting to delete collection '{COLLECTION_NAME}'...")
try:
    QDRANT_CLIENT.delete_collection(collection_name=COLLECTION_NAME)
    print("Collection deleted successfully.")
except Exception as e:
    print(f"Error deleting collection: {e}")
    print("The collection may not exist, which is fine. Please proceed.")
