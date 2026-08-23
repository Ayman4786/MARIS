from fastapi import APIRouter
from pydantic import BaseModel

from ai.rag.chunk_storage import load_chunks
from ai.rag.embeddings_service import EmbeddingsService
from ai.rag.vector_store import VectorStoreManager
from ai.rag.retriever import HybridRetriever
from ai.rag.context_builder import ContextBuilder

from ai.llm.prompt_builder import build_prompt
from ai.llm.llm_service import generate_answer


router = APIRouter()


class QuestionRequest(BaseModel):
    question: str


# --------------------------------------------------
# Detect whether the question requires an image
# --------------------------------------------------

def requires_image(question: str) -> bool:

    visual_keywords = [
        "figure",
        "diagram",
        "image",
        "picture",
        "chart",
        "graph",
        "table",
        "illustration",
        "visual",
        "arrow",
        "shown in",
        "shown on",
        "what does it look like"
    ]

    question = question.lower()

    return any(
        keyword in question
        for keyword in visual_keywords
    )


# --------------------------------------------------
# Chat Route
# --------------------------------------------------

@router.post("/chat")
async def chat(request: QuestionRequest):

    # --------------------------------------------------
    # Load chunks
    # --------------------------------------------------

    all_chunks = load_chunks(
        "storage/chunked_docs/CC_test_chunks.json"
    )

    print(f"Loaded Chunks: {len(all_chunks)}")

    # --------------------------------------------------
    # Create RAG components
    # --------------------------------------------------

    embedder = EmbeddingsService()

    vector_store = VectorStoreManager()

    retriever = HybridRetriever(
        vector_store=vector_store,
        embeddings_service=embedder
    )

    # --------------------------------------------------
    # Retrieve relevant chunks
    # --------------------------------------------------

    retrieved_chunks = retriever.retrieve(
        query=request.question,
        all_chunks=all_chunks,
        top_k=3
    )

    print("\nRETRIEVED CHUNKS:\n")

    for chunk in retrieved_chunks:

        print(chunk["text"][:200])
        print("-" * 50)

    # --------------------------------------------------
    # Build text context
    # --------------------------------------------------

    context = ContextBuilder.build_context(
        retrieved_chunks
    )

    # --------------------------------------------------
    # Decide whether image is required
    # --------------------------------------------------

    use_images = requires_image(
        request.question
    )

    print("\nIMAGE MODE:")
    print(use_images)

    # --------------------------------------------------
    # Collect images ONLY if required
    # --------------------------------------------------

    image_paths = []

    if use_images:

        for chunk in retrieved_chunks:

            image_path = chunk.get(
                "metadata",
                {}
            ).get("image_path")

            if image_path and image_path not in image_paths:

                image_paths.append(
                    image_path
                )

    # --------------------------------------------------
    # Verification
    # --------------------------------------------------

    print("\nIMAGES BEING SENT TO LLM:\n")

    if image_paths:

        for image_path in image_paths:

            print(
                f"Image found: {image_path}"
            )

    else:

        print(
            "No images will be sent."
        )

    # --------------------------------------------------
    # Context verification
    # --------------------------------------------------

    print("\nCONTEXT:\n")
    print(context[:1000])

    # --------------------------------------------------
    # Build prompt
    # --------------------------------------------------

    prompt = build_prompt(
        document_text=context,
        user_question=request.question,
        has_images=bool(image_paths)
    )

    # --------------------------------------------------
    # Generate answer
    # --------------------------------------------------

    answer = generate_answer(
        prompt,
        image_paths=image_paths
    )

    # --------------------------------------------------
    # Return response
    # --------------------------------------------------

    return {
        "question": request.question,
        "answer": answer
    }