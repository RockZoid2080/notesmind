"""Context-grounded QA generation module.

Constructs strict context prompts with citation requirements and calls OpenRouter/OpenAI API
to generate accurate answers anchored to retrieved document passages.
"""

import os
import re
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables from .env
load_dotenv()


def get_openai_client() -> OpenAI:
    """Initialize OpenAI client configured for OpenRouter base URL, API key, and default headers.

    Returns:
        OpenAI: Configured OpenAI API client instance.

    Raises:
        ValueError: If OPENAI_API_KEY is not set in environment.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is missing from environment. Please update your .env file.")

    base_url = os.getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
    return OpenAI(
        api_key=api_key,
        base_url=base_url,
        default_headers={
            "HTTP-Referer": "https://notesmind.local",
            "X-Title": "NotesMind"
        }
    )


def build_prompt(query: str, context_chunks: List[Dict[str, Any]]) -> str:
    """Build a context-grounded user prompt for LLM answer generation with citation instructions.

    Args:
        query (str): User question string.
        context_chunks (List[Dict[str, Any]]): Retrieved context chunk dicts.

    Returns:
        str: Formatted user prompt string.
    """
    if not context_chunks:
        return f"Question: {query}\n\nContext: No relevant context passages available."

    formatted_context_blocks: List[str] = []
    for idx, chunk in enumerate(context_chunks):
        title = chunk.get("title", "Untitled Source")
        loc = chunk.get("location_identifier", "Unknown Location")
        source_type = chunk.get("source_type", "document")
        text = chunk.get("text", "").strip()

        block = f"[{idx + 1}] Source: {title} ({source_type}, {loc})\nContent: {text}"
        formatted_context_blocks.append(block)

    context_str = "\n\n".join(formatted_context_blocks)

    prompt = (
        f"You are NotesMind, an expert study assistant. Answer the user's question using ONLY the provided context passages below.\n\n"
        f"Strict Guidelines:\n"
        f"1. Base your answer STRICTLY on the facts contained within the provided context passages.\n"
        f"2. If the answer cannot be determined from the context passages, explicitly respond: 'I don't know based on the provided material.' Do not invent information.\n"
        f"3. Whenever you state a fact or point in your answer, cite the corresponding context passage number using bracketed numbers like [1], [2], etc.\n\n"
        f"Context Passages:\n{context_str}\n\n"
        f"Question: {query}\n\n"
        f"Answer (with bracketed citations):"
    )

    return prompt


def extract_citations(answer: str, context_chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extract cited context chunks from the LLM generated answer string.

    Parses bracketed numbers like [1], [2] in answer text and maps them to chunk metadata.

    Args:
        answer (str): Generated LLM answer string.
        context_chunks (List[Dict[str, Any]]): Context chunks provided to LLM.

    Returns:
        List[Dict[str, Any]]: List of cited chunk dicts.
    """
    cited_indices = re.findall(r"\[(\d+)\]", answer)
    unique_indices = sorted(list(set(int(idx) for idx in cited_indices)))

    cited_chunks: List[Dict[str, Any]] = []
    for idx in unique_indices:
        if 1 <= idx <= len(context_chunks):
            cited_chunks.append(context_chunks[idx - 1])

    return cited_chunks


def generate_answer(
    query: str,
    context_chunks: List[Dict[str, Any]],
    model: Optional[str] = None
) -> Dict[str, Any]:
    """Generate answer string and extracted citation list for a given query and retrieved context chunks.

    Args:
        query (str): User query.
        context_chunks (List[Dict[str, Any]]): Retrieved shortlist of candidate context chunks.
        model (Optional[str]): OpenRouter model ID. Defaults to env LLM_MODEL or 'inclusionai/ling-3.0-flash-fin:free'.

    Returns:
        Dict[str, Any]: Dictionary containing 'answer', 'cited_chunks', and 'prompt'.
    """
    if not model:
        model = os.getenv("LLM_MODEL", "inclusionai/ling-3.0-flash-fin:free")

    if not context_chunks:
        return {
            "answer": "I don't know based on the provided material.",
            "cited_chunks": [],
            "prompt": ""
        }

    prompt = build_prompt(query, context_chunks)
    client = get_openai_client()

    system_message = (
        "You are NotesMind, a grounded academic study assistant. "
        "You answer questions strictly using provided material and cite sources using [1], [2] notation."
    )

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
            max_tokens=800
        )
        choice = response.choices[0]
        message = choice.message
        
        # Robust content extraction handling thinking/reasoning model objects
        content = message.content
        if not content and hasattr(message, "reasoning") and message.reasoning:
            content = message.reasoning
        
        answer_text = (content or "I don't know based on the provided material.").strip()
    except Exception as exc:
        raise RuntimeError(f"OpenRouter API call failed: {str(exc)}") from exc

    cited_chunks = extract_citations(answer_text, context_chunks)

    return {
        "answer": answer_text,
        "cited_chunks": cited_chunks,
        "prompt": prompt
    }
