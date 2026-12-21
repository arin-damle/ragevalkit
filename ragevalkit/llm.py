import json
import os
import urllib.request


def _chat_once(system: str, user: str, max_tokens: int = 500) -> str:
    """One call to the configured model. Backend is chosen with RAGEVALKIT_LLM."""
    backend = os.environ.get("RAGEVALKIT_LLM", "ollama")

    if backend == "anthropic":
        import anthropic  # reads ANTHROPIC_API_KEY from the environment
        client = anthropic.Anthropic()
        model = os.environ.get("RAGEVALKIT_MODEL", "claude-haiku-5-5")
        resp = client.messages.create(
            model=model, max_tokens=max_tokens, system=system,
            messages=[{"role": "user", "content": user}],
        )
        return resp.content[0].text

    if backend == "gemini":
        from google import genai
        from google.genai import types

        client = genai.Client()  # reads GEMINI_API_KEY from the environment
        models = [m.strip() for m in os.environ["RAGEVALKIT_MODEL"].split(",")]
        last_error = None
        for model in models:
            try:
                resp = client.models.generate_content(
                    model=model,
                    contents=user,
                    config=types.GenerateContentConfig(
                        system_instruction=system,
                        max_output_tokens=max_tokens,
                        temperature=0,
                    ),
                )
                return resp.text
            except Exception as e:
                last_error = e
                if not any(t in str(e) for t in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED")):
                    raise
                print(f"[llm] {model} unavailable, trying next model")
        raise last_error
    
    if backend == "ollama":
        model = os.environ.get("RAGEVALKIT_MODEL", "qwen2.5:3b")
        payload = {
            "model": model,
            "stream": False,
            "options": {"temperature": 0, "num_predict": max_tokens},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
        }
        req = urllib.request.Request(
            "http://localhost:11434/api/chat",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())["message"]["content"]

    raise ValueError(f"Unknown RAGEVALKIT_LLM backend: {backend}")

import time

RETRYABLE = ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "overloaded")


def chat(system: str, user: str, max_tokens: int = 500, retries: int = 5) -> str:
    """Call the model, waiting and retrying when the provider is busy or rate-limited."""
    delay = 3
    for attempt in range(retries + 1):
        try:
            return _chat_once(system, user, max_tokens)
        except Exception as e:
            if attempt == retries or not any(t in str(e) for t in RETRYABLE):
                raise
            print(f"[llm] busy ({str(e)[:60]}...), retrying in {delay}s")
            time.sleep(delay)
            delay = min(delay * 2, 60)