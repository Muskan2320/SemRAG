import tiktoken

_tokenizer = tiktoken.get_encoding("cl100k_base")

def count_tokens(text: str) -> int:
    return len(_tokenizer.encode(text))


def split_with_overlap(
    text: str,
    max_tokens: int = 1024,
    overlap: int = 128
):
    """
    Split text into sub-chunks with token overlap
    (SemRAG Equation 2).
    """
    tokens = _tokenizer.encode(text)
    chunks = []

    start = 0
    step = max_tokens - overlap

    while start < len(tokens):
        end = start + max_tokens
        sub_tokens = tokens[start:end]
        sub_text = _tokenizer.decode(sub_tokens)
        chunks.append(sub_text)
        start += step

    return chunks 
