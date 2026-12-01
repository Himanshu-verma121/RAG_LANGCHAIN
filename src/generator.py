import re
from typing import Any, Dict, List

PROMPT_TEMPLATE = """You are a helpful assistant. Answer the question using ONLY the context below.
If the answer is not in the context, say "I could not find this in the provided documents."

Context:
{context}

Question: {question}

Answer:"""


def build_llm(provider: str, model: str, api_key: str, temperature: float = 0.1, max_tokens: int = 2048):
    """Create a LangChain chat model for the chosen provider."""
    if not api_key:
        raise ValueError(f"Missing API key for {provider}. Add it to .env or paste it in the sidebar.")
    if provider == "Groq":
        from langchain_groq import ChatGroq

        return ChatGroq(api_key=api_key, model=model, temperature=temperature, max_tokens=max_tokens)
    if provider == "OpenAI":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(api_key=api_key, model=model, temperature=temperature, max_tokens=max_tokens)
    raise ValueError(f"Unknown provider: {provider}")


def _strip_thinking(text: str) -> str:
    """Some models (like qwen3) return <think>...</think> reasoning. Hide it."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def generate_answer(question: str, retrieved: List[Dict[str, Any]], llm) -> str:
    if not retrieved:
        return "I could not find anything relevant in the indexed documents."
    context = "\n\n".join(item["document"] for item in retrieved)
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)
    response = llm.invoke(prompt)
    return _strip_thinking(response.content)
