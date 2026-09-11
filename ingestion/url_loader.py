"""Web article loader module.

Uses trafilatura to extract clean main text content and metadata from arbitrary URLs.
"""

from typing import Dict, Any
import trafilatura


def load_article(url: str) -> Dict[str, Any]:
    """Fetch and extract readable main content and title from a web article URL.

    Args:
        url (str): Web URL of reference article or blog post.

    Returns:
        Dict[str, Any]: Dictionary containing 'text', 'title', and 'url'.

    Raises:
        ValueError: If webpage cannot be fetched, extracted text is empty, or paywalled.
    """
    try:
        downloaded = trafilatura.fetch_url(url)
    except Exception as exc:
        raise ValueError(f"Failed to fetch content from URL '{url}': {str(exc)}") from exc

    if not downloaded:
        raise ValueError(f"Could not reach or download webpage at URL: {url}")

    # Extract text content and metadata
    extracted_text = trafilatura.extract(
        downloaded,
        include_links=False,
        include_comments=False,
        output_format="txt"
    )

    if not extracted_text or len(extracted_text.strip()) < 50:
        raise ValueError(f"Extraction yielded empty or insufficient content from URL (may be paywalled or dynamic): {url}")

    # Extract metadata for title extraction
    metadata = trafilatura.extract_metadata(downloaded)
    title = metadata.title if metadata and metadata.title else "Web Article"

    return {
        "text": extracted_text.strip(),
        "title": title,
        "url": url
    }
