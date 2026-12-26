import pymupdf
from pathlib import Path

from langchain_core.documents import Document

Default_data_dir=Path(__file__).resolve().parents[2] / "data"

PDF_CATEGORIES = {
    "sample_1.pdf": "Fixed Deposits",
    "sample_2.pdf": "UPI",
    "sample_3.pdf": "Credit Cards",
    "sample_4.pdf": "Savings Accounts",
    "sample_5.pdf": "Personal Loans",
    "sample_6.pdf": "KYC, Compliance and Security",
}

def load_pdfs(data_dir:str | Path=Default_data_dir)->list[Document]:
    """
    Extract text from every PDF, one page at a time.

    Returns: 
        A list of langchain Document objects.
        Each object contains page text and source metadata
    """

    data_path=Path(data_dir)

    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found at: {data_path}")
    if not data_path.is_dir():
        raise ValueError(f"Data directory is not a directory: {data_path}")

    pdf_files=sorted(data_path.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {data_path}")
    
    documents= []
    
    for pdf_path in pdf_files:

        print(f"Processing {pdf_path.name}")

        try:
            with pymupdf.open(pdf_path) as pdf:

                total_pages = len(pdf)

                
                for page_index, page in enumerate(pdf):

                    page_text = page.get_text("text")

                    
                    if not page_text or not page_text.strip():
                        print(
                            f"Skipping empty page {page_index + 1}"
                        )
                        continue

                    
                    metadata = {
                        "source": pdf_path.name,
                        "page": page_index + 1,
                        "total_pages": total_pages,
                        "category": PDF_CATEGORIES.get(
                            pdf_path.name,
                            "General"
                        ),
                    }

                   
                    document = Document(
                        page_content=page_text.strip(),
                        metadata=metadata
                    )

                    documents.append(document)

                print(
                    f"Extracted {total_pages} pages "
                    f"from {pdf_path.name}"
                )

        except Exception as error:
            raise RuntimeError(
                f"Failed to process {pdf_path.name}: {error}"
            ) from error

    print("\nPDF ingestion completed.")
    print(f"Total extracted pages: {len(documents)}")

    return documents


    
