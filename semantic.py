import json
import os
from groq import Groq
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse
from sentence_transformers import SentenceTransformer
from spellchecker import SpellChecker  # Import the SpellChecker module

# --- Groq API Configuration ---
client = Groq(api_key="")

# --- Qdrant and Embedding Model Configuration ---
QDRANT_CLIENT = QdrantClient(host="localhost", port=6333)
COLLECTION_NAME = "nursery_rhymes"
EMBEDDING_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
EMBEDDING_SIZE = EMBEDDING_MODEL.get_sentence_embedding_dimension()

# Initialize spell checker
spell = SpellChecker()

# --- Knowledge Base Loading ---
def load_knowledge_base_from_file(file_path="knowledge_base.json"):
    """Loads knowledge base data from a JSON file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found.")
        return []
    except json.JSONDecodeError:
        print(f"Error: The file '{file_path}' is not a valid JSON file.")
        return []

# --- Indexing Functions ---
def create_qdrant_collection():
    """Creates a new collection in Qdrant if it doesn't exist."""
    print(f"Checking for collection '{COLLECTION_NAME}'...")
    try:
        QDRANT_CLIENT.get_collection(collection_name=COLLECTION_NAME)
        print("Collection already exists.")
    except Exception:
        print("Collection not found. Creating a new one...")
        QDRANT_CLIENT.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(size=EMBEDDING_SIZE, distance=models.Distance.COSINE),
        )
        print("Collection created.")

def index_data(data):
    """Indexes the provided data into the Qdrant collection."""
    print(f"Indexing {len(data)} documents into Qdrant...")
    points = []
    for i, doc in enumerate(data):
        embedding = EMBEDDING_MODEL.encode(doc["content"]).tolist()
        points.append(
            models.PointStruct(
                id=i,
                vector=embedding,
                payload=doc
            )
        )
    
    QDRANT_CLIENT.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
    )
    print("Indexing complete.")

def correct_typo(query):
    """Corrects typos in the user query using a spell checker."""
    # Split query into words
    words = query.split()
    corrected_words = []

    for word in words:
        corrected_word = spell.correction(word)
        if corrected_word is None:  # If no correction is found, keep the original word
            corrected_word = word
        corrected_words.append(corrected_word)

    corrected_query = " ".join(corrected_words)  # Join corrected words back into a string
    return corrected_query


def perform_semantic_search(query):
    """
    Performs a semantic search by querying Qdrant for relevant documents
    and then using those documents to ground the LLM response.
    """
    if not QDRANT_CLIENT.count(collection_name=COLLECTION_NAME).count > 0:
        print("No documents found in Qdrant collection. Please index the data first.")
        return

    # Correct any typos in the user's query
    corrected_query = correct_typo(query)

    # Convert the corrected query to an embedding
    query_vector = EMBEDDING_MODEL.encode(corrected_query).tolist()

    # Query Qdrant for the top N most relevant documents
    search_result = QDRANT_CLIENT.search(
        collection_name=COLLECTION_NAME,
        query_vector=query_vector,
        limit=3,  # Retrieve the top 3 most relevant documents
    )

    # Extract the relevant content from the search results
    relevant_content = [f'Title: {hit.payload["title"]}\nContent: {hit.payload["content"]}' for hit in search_result]

    # Construct the system prompt with the retrieved content
    system_prompt = f"""
    You are a helpful and knowledgeable assistant. Your primary task is to act as a search engine.
    The user will provide a query. You must analyze the query's meaning and provide the most relevant
    information from the following knowledge base. If the user's query is outside the scope of
    the knowledge base, you can use your general knowledge, but you must prioritize the
    provided context.

    Knowledge Base:
    {os.linesep.join(relevant_content)}
    """

    user_query = f"Search query: \"{corrected_query}\""

    full_prompt = f"{system_prompt}\n\n{user_query}"
    
    print("\n--- Search Result (Streaming) ---")
    
    try:
        completion = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[{
                "role": "user",
                "content": full_prompt
            }],
            temperature=1,
            max_completion_tokens=8192,
            top_p=1,
            reasoning_effort="medium",
            stream=True,
            stop=None
        )

        for chunk in completion:
            print(chunk.choices[0].delta.content or "", end="")

        print("\n" + "-" * 20)

    except Exception as e:
        print(f"An error occurred: {e}")


if __name__ == "__main__":
    knowledge_base_data = load_knowledge_base_from_file()
    if not knowledge_base_data:
        exit()
    
    # Check if the collection is indexed. If not, create and index it.
    try:
        if QDRANT_CLIENT.count(collection_name=COLLECTION_NAME).count == 0:
            print("Collection is empty. Indexing data...")
            index_data(knowledge_base_data)
        else:
            print("Collection already indexed. Skipping indexing.")
    except UnexpectedResponse as e:
        if e.status_code == 404:
            print("Collection not found. Creating and indexing data...")
            create_qdrant_collection()
            index_data(knowledge_base_data)
    except Exception as e:
        print(f"Failed to connect to Qdrant or count documents: {e}")
        print("Please ensure your Qdrant instance is running.")
        exit()

    print("Welcome to the Python Semantic Search demo with Qdrant.")
    print("Type 'exit' to quit.")
    while True:
        user_input = input("Enter your query: ")
        if user_input.lower() == 'exit':
            break
        perform_semantic_search(user_input)
