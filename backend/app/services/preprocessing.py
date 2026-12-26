
import re

from langchain_core.documents import Document


def clean_text(text: str) -> str:
    """
    Normalize extracted PDF text without removing
    important financial information.
    """

    if not text:
        return ""

    
    text = text.replace("\x00", "")


    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    text = re.sub(r"[ \t]+", " ", text)

    
    lines = [line.strip() for line in text.split("\n")]

    # Remove Markdown table-of-contents navigation links.
    # Preserve actual section headings and policy content.
    lines = [
        line for line in lines
        if not re.match(
            r"^[•*+-]?\s*\[.*\]\(#.*\)\s*$",
            line
        )
    ]

    
    cleaned_lines = []
    previous_blank = False

    for line in lines:
        if not line:
            if not previous_blank:
                cleaned_lines.append("")
            previous_blank = True
        else:
            cleaned_lines.append(line)
            previous_blank = False

    return "\n".join(cleaned_lines).strip()


def preprocess_documents(
    documents: list[Document]
) -> list[Document]:
    """
    Clean page content while preserving document metadata.
    """

    processed_documents = []

    for document in documents:

        cleaned_content = clean_text(document.page_content)

        
        if not cleaned_content:
            continue

        processed_document = Document(
            page_content=cleaned_content,
            metadata=document.metadata.copy()
        )

        processed_documents.append(processed_document)

    print(f"Documents before preprocessing: {len(documents)}")
    print(f"Documents after preprocessing: {len(processed_documents)}")

    return processed_documents
