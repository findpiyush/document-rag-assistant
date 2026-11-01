# read all files, perform chunking
import csv
import logging
from pathlib import Path
from typing import List, Any
from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader
from pypdf.errors import PyPdfError

logger = logging.getLogger(__name__)

LOADERS = {
    ".pdf": PyPDFLoader,
    ".txt": TextLoader,
    ".md": TextLoader,
    ".csv": CSVLoader,
}

def load_all_documents(data_dir: str) -> List[Any]: #take input of string datatype and return list of any datatypw
    """
    Load all supported files from the data directory and convert to LangChain document structure.
    Supported: PDF, TXT, MD, CSV
    """
    # Use project root data folder
    data_path = Path(data_dir).resolve()
    files = sorted(p for p in data_path.glob("**/*") if p.is_file() and p.suffix.lower() in LOADERS)
    documents = []

    for path in files:
        loader = LOADERS[path.suffix.lower()](str(path))
        try:
            loaded = loader.load()
        except (OSError, RuntimeError, ValueError, csv.Error, PyPdfError) as e:
            logger.warning("Skipping %s: %s", path, e)
            continue

        source = path.relative_to(data_path).as_posix()
        for doc in loaded:
            doc.metadata["source"] = source
            # pypdf numbers pages from 0
            page = doc.metadata.get("page")
            doc.metadata["page"] = page + 1 if isinstance(page, int) else None
        documents.extend(loaded)

    logger.info("Loaded %d documents from %d files in %s", len(documents), len(files), data_path)
    return documents

# Example usage
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    docs = load_all_documents("data")
    print(f"Loaded {len(docs)} documents.")
    print("Example document:", docs[0] if docs else None)
