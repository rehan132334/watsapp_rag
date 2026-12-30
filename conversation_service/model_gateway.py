from __future__ import annotations

import time
from typing import Callable, Iterable

from groq import Groq


class ModelGateway:
    def __init__(
        self,
        api_key: str,
        models: Iterable[str],
        max_retries: int = 3,
    ):
        self.client = Groq(api_key=api_key)
        self.models = list(dict.fromkeys(models))
        self.max_retries = max_retries

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 700,
        event_callback: Callable[[str, int, str, str], None] | None = None,
    ) -> tuple[str, str]:
        last_error: Exception | None = None

        for model in self.models:
            for attempt in range(self.max_retries):
                try:
                    response = self.client.chat.completions.create(
                        model=model,
                        messages=messages,
                        temperature=temperature,
                        max_completion_tokens=max_tokens,
                    )
                    content = response.choices[0].message.content or ""
                    if content.strip():
                        if event_callback:
                            event_callback(model, attempt + 1, "passed", "Model returned a response")
                        return content, model
                    raise RuntimeError("Model returned an empty response.")
                except Exception as error:
                    last_error = error
                    if event_callback:
                        event_callback(model, attempt + 1, "retry" if attempt + 1 < self.max_retries else "failed", str(error))
                    if attempt + 1 < self.max_retries:
                        time.sleep(0.5 * (attempt + 1))

        raise RuntimeError(
            f"All model attempts failed after {self.max_retries} retries per model: {last_error}"
        )
