import chromadb
import hashlib


class VectorStoreManager:

    def __init__(self, persist_path="./storage/chroma_db"):

        self.client = chromadb.PersistentClient(
            path=persist_path
        )

        self.collection = self.client.get_or_create_collection(
            name="pdf_chunks"
        )

    def add_chunks(
        self,
        chunks: list[str],
        metadata_list: list[dict],
        embeddings: list[list[float]]
    ):

        ids = []

        for index, chunk in enumerate(chunks):

            filename = metadata_list[index].get(
                "filename",
                "unknown"
            )

            # Create a stable ID
            unique_string = f"{filename}_{index}_{chunk}"

            chunk_id = hashlib.md5(
                unique_string.encode("utf-8")
            ).hexdigest()

            ids.append(chunk_id)

        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadata_list,
            documents=chunks
        )

    def search_vectors(
        self,
        query_embedding: list[float],
        top_k=3
    ):

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )

        return results