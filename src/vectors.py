import json
from pathlib import Path
from typing import List, Dict, Any

def load_documents(file_path: str) -> List[Dict[str, Any]]:
    """
    Loads and validates documents from a JSON file.
    
    Args:
        file_path (str): Path to the documents JSON file.
        
    Returns:
        List[Dict[str, Any]]: List of parsed document dictionaries.
        
    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If JSON is invalid or document structures are missing fields.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Document store not found at path: {file_path}")

    try:
        with open(path, "r", encoding="utf-8") as f:
            documents = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON format in document store: {str(e)}")

    if not isinstance(documents, list):
        raise ValueError("Document store root must be a JSON array (list).")

    validated_docs = []
    for idx, doc in enumerate(documents):
        validated_doc = validate_document(doc, idx)
        validated_docs.append(validated_doc)

    return validated_docs

def validate_document(doc: Dict[str, Any], index: int) -> Dict[str, Any]:
    """Validates that a single document dictionary contains required fields and correct data types."""
    required_fields = ["id", "title", "content", "vector"]
    
    for field in required_fields:
        if field not in doc:
            raise ValueError(f"Document at index {index} missing required field: '{field}'")

    if not isinstance(doc["vector"], list) or not doc["vector"]:
        raise ValueError(f"Document '{doc['id']}' must have a non-empty vector list.")

    if not all(isinstance(x, (int, float)) for x in doc["vector"]):
        raise ValueError(f"Document '{doc['id']}' vector elements must all be numeric.")

    return doc