
import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 150
) -> list[Document]:

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be between 0 and chunk_size."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len
    )

    all_chunks = []

    for document in documents:

        text = document.page_content.strip()

        # Find FAQ boundaries such as Q001:, Q009:, Q100:
        faq_pattern = r"(?m)^\s*Q\d{3}:"
        faq_matches = list(re.finditer(faq_pattern, text))

        page_chunks = []

        if len(faq_matches) >= 2:

            # Keep any introductory content before the first FAQ.
            prefix = text[:faq_matches[0].start()].strip()

            if prefix:
                page_chunks.extend(
                    splitter.split_text(prefix)
                )

            # Split the page into individual FAQ entries.
            for index, match in enumerate(faq_matches):

                start = match.start()

                if index + 1 < len(faq_matches):
                    end = faq_matches[index + 1].start()
                else:
                    end = len(text)

                faq_text = text[start:end].strip()

                if not faq_text:
                    continue

                # Preserve the FAQ question and answer together
                # whenever they fit within the chunk size.
                if len(faq_text) <= chunk_size:
                    page_chunks.append(faq_text)
                else:
                    page_chunks.extend(
                        splitter.split_text(faq_text)
                    )

        else:
            # Normal policy pages use recursive chunking.
            page_chunks = splitter.split_text(text)

        # Attach original metadata to every resulting chunk.
        for chunk in page_chunks:

            if not chunk.strip():
                continue

            metadata = document.metadata.copy()
            metadata["chunk_index"] = len(all_chunks)

            # Mark chunks that contain a FAQ question.
            faq_match = re.search(
                r"^\s*(Q\d{3}:)",
                chunk
            )

            if faq_match:
                metadata["chunk_type"] = "faq"
                metadata["faq_id"] = faq_match.group(1).rstrip(":")
            else:
                metadata["chunk_type"] = "policy"

            all_chunks.append(
                Document(
                    page_content=chunk.strip(),
                    metadata=metadata
                )
            )

    print("Total chunks generated:", len(all_chunks))

    return all_chunks
