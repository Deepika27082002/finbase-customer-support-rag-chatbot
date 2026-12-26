
from app.services.document_loader import load_pdfs
from app.services.preprocessing import preprocess_documents
from app.services.chunking import split_documents


# Step 1: Load all PDFs
documents = load_pdfs("data")

# Step 2: Preprocess extracted text
cleaned_documents = preprocess_documents(documents)

# Step 3: Split documents into chunks
chunks = split_documents(
    cleaned_documents,
    chunk_size=1000,
    chunk_overlap=150
)

# Step 4: Display results
print("\n========== PIPELINE RESULTS ==========")

print("Total pages:", len(documents))
print("Cleaned pages:", len(cleaned_documents))
print("Total chunks:", len(chunks))

print("\n========== FIRST CHUNK ==========")

print("Metadata:")
print(chunks[0].metadata)

print("\nText:")
print(chunks[0].page_content)

print("\nChunk length:", len(chunks[0].page_content))
