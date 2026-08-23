from rank_bm25 import BM25Okapi
from ai.rag.embeddings_service import EmbeddingsService
from ai.rag.vector_store import VectorStoreManager


class HybridRetriever:

    def __init__(
        self,
        vector_store: VectorStoreManager,
        embeddings_service: EmbeddingsService
    ):
        self.vector_store = vector_store
        self.embeddings_service = embeddings_service


    def retrieve(
        self,
        query: str,
        all_chunks: list[dict],
        top_k=3
    ) -> list[dict]:

        # --------------------------------------------------
        # 1. Vector Semantic Search
        # --------------------------------------------------

        query_vector = self.embeddings_service.get_embedding(query)

        vector_results = self.vector_store.search_vectors(
            query_vector,
            top_k=top_k
        )


        # --------------------------------------------------
        # 2. BM25 Lexical Search
        # --------------------------------------------------

        tokenized_corpus = [
            chunk["text"].lower().split()
            for chunk in all_chunks
        ]

        bm25 = BM25Okapi(tokenized_corpus)

        tokenized_query = query.lower().split()

        bm25_scores = bm25.get_scores(
            tokenized_query
        )

        top_bm25_indices = sorted(
            range(len(bm25_scores)),
            key=lambda i: bm25_scores[i],
            reverse=True
        )[:top_k]


        # --------------------------------------------------
        # 3. Combine Results
        # --------------------------------------------------

        final_hits = []

        # Vector results
        if (
            vector_results
            and vector_results.get("documents")
            and vector_results.get("metadatas")
        ):

            documents = vector_results["documents"][0]
            metadatas = vector_results["metadatas"][0]

            for doc, meta in zip(documents, metadatas):

                final_hits.append(
                    {
                        "text": doc,
                        "metadata": meta or {}
                    }
                )


        # BM25 results
        existing_texts = {
            hit["text"]
            for hit in final_hits
        }

        for idx in top_bm25_indices:

            hit = all_chunks[idx]

            if hit["text"] not in existing_texts:

                final_hits.append(hit)

                existing_texts.add(
                    hit["text"]
                )


        # --------------------------------------------------
        # 4. Attach Images From Nearby Chunks
        # --------------------------------------------------

        enhanced_hits = []

        for hit in final_hits[:top_k]:

            metadata = hit.get("metadata", {}).copy()

            # Already has image
            if metadata.get("image_path"):

                enhanced_hits.append(
                    {
                        "text": hit["text"],
                        "metadata": metadata
                    }
                )

                continue


            # Find matching chunk in all_chunks
            matching_index = None

            for index, chunk in enumerate(all_chunks):

                if chunk["text"] == hit["text"]:

                    matching_index = index
                    break


            # Search nearby chunks for an image
            if matching_index is not None:

                start = max(
                    0,
                    matching_index - 1
                )

                end = min(
                    len(all_chunks),
                    matching_index + 2
                )

                for nearby_chunk in all_chunks[start:end]:

                    nearby_metadata = nearby_chunk.get(
                        "metadata",
                        {}
                    )

                    image_path = nearby_metadata.get(
                        "image_path"
                    )

                    if image_path:

                        metadata["image_path"] = image_path

                        print(
                            f"Image associated with retrieved chunk: "
                            f"{image_path}"
                        )

                        break


            enhanced_hits.append(
                {
                    "text": hit["text"],
                    "metadata": metadata
                }
            )


        return enhanced_hits