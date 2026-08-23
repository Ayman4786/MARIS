from fastapi import APIRouter
from fastapi import UploadFile
from fastapi import File

from pathlib import Path

from ai.extraction.docling_extractor import extract_text

from ai.rag.chunker import RecursiveChunker
from ai.rag.chunk_storage import save_chunks
from ai.rag.embeddings_service import EmbeddingsService
from ai.rag.vector_store import VectorStoreManager


router = APIRouter()


UPLOAD_DIR = Path("storage/uploaded_pdfs")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MARKDOWN_DIR = Path("storage/extracted_docs")
MARKDOWN_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_DIR = Path("storage/chunked_docs")
CHUNK_DIR.mkdir(parents=True, exist_ok=True)


@router.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):

    # Save PDF

    pdf_path = UPLOAD_DIR / file.filename

    content = await file.read()

    with open(pdf_path, "wb") as pdf_file:
        pdf_file.write(content)

    # Extract Markdown

    extracted_data = extract_text(str(pdf_path))

    markdown = extracted_data["markdown"]

    # Save Markdown

    markdown_filename = pdf_path.stem + ".md"

    markdown_path = MARKDOWN_DIR / markdown_filename

    with open(
        markdown_path,
        "w",
        encoding="utf-8"
    ) as md_file:
        md_file.write(markdown)

    # --------------------------------------------------
    # Chunk Markdown + Attach Images
    # --------------------------------------------------

    chunker = RecursiveChunker()

    chunks = chunker.split_text(markdown)

    image_dir = Path(extracted_data["image_dir"])
    image_count = extracted_data["image_count"]

    all_chunks = []

    for index, chunk in enumerate(chunks):

        metadata = {
            "filename": markdown_filename,
            "chunk_id": index
        }

        # Check whether this chunk contains an image marker
        if "<!-- image -->" in chunk:

            # Find which image belongs to this marker
            image_number = 1

            # Count image markers before this chunk
            previous_text = "\n".join(chunks[:index])
            image_number += previous_text.count("<!-- image -->")

            image_path = image_dir / f"image_{image_number}.png"

            if image_path.exists():

                metadata["image_path"] = str(image_path)

                print(
                    f"Image attached to chunk {index}: "
                    f"{image_path}"
                )

        all_chunks.append(
            {
                "text": chunk,
                "metadata": metadata
            }
        )

    # Save Chunks JSON

    chunk_filename = pdf_path.stem + "_chunks.json"

    chunk_path = CHUNK_DIR / chunk_filename

    save_chunks(
        str(chunk_path),
        all_chunks
    )

    # Generate Embeddings

    embedder = EmbeddingsService()

    embeddings = []

    for chunk in chunks:

        embedding = embedder.get_embedding(chunk)

        embeddings.append(embedding)

    # Extract Metadata

    metadata_list = []

    for item in all_chunks:

        metadata_list.append(
            item["metadata"]
        )

    # Store In ChromaDB

    vector_store = VectorStoreManager()

    vector_store.add_chunks(
        chunks=chunks,
        metadata_list=metadata_list,
        embeddings=embeddings
    )

    return {
        "filename": file.filename,
        "status": "success",
        "chunks_created": len(chunks),
        "embeddings_created": len(embeddings),
        "preview": markdown[:1000]
    }