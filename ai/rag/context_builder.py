class ContextBuilder:
    @staticmethod
    def build_context(retrieved_chunks: list[dict]) -> str:
        context_blocks = []
        for idx, chunk in enumerate(retrieved_chunks):
            text = chunk.get("text", "")
            meta = chunk.get("metadata", {})
            filename = meta.get("filename", "Unknown Source")
            page = meta.get("page_number", "N/A")
            heading = meta.get("heading", "General")
            
            block = (
                f"--- Chunk {idx + 1} ---\n"
                f"Source: {filename} (Page {page}) | Section: {heading}\n"
                f"Content:\n{text}\n"
            )
            context_blocks.append(block)
            
        return "\n".join(context_blocks)