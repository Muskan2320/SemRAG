import subprocess

def call_llm(prompt: str, model: str = "mistral"):
    """
    Calls local LLM via Ollama. 
    """

    result = subprocess.run(
        ["ollama", "run", model],
        input=prompt.encode("utf-8"),   
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )

    return result.stdout.decode("utf-8", errors="ignore").strip()
