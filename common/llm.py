"""One place to pick the LLM for every agent.

MODEL_BACKEND=openai (default): any OpenAI-compatible server -- Ollama, vLLM -- at LLM_BASE_URL.
MODEL_BACKEND=gemini: Google Gemini (GOOGLE_API_KEY).
"""
import os


def get_llm():
    if os.getenv("MODEL_BACKEND", "openai") == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"), temperature=0)
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model=os.getenv("LLM_MODEL", "qwen3.5:2b"),
        base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),  # Ollama; vLLM: http://<host>:8000/v1
        api_key=os.getenv("LLM_API_KEY", "EMPTY"),
        temperature=0,
        # Thinking off: Qwen3.x otherwise spends its whole output budget "thinking" before the JSON / tool call.
        # Ollama reads reasoning_effort="none"; vLLM reads chat_template_kwargs (set LLM_REASONING_EFFORT= empty there).
        reasoning_effort=os.getenv("LLM_REASONING_EFFORT", "none") or None,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        max_tokens=int(os.getenv("LLM_MAX_TOKENS", "4096")),  # a runaway answer fails fast instead of looping
        timeout=float(os.getenv("LLM_TIMEOUT_S", "300")),
    )
