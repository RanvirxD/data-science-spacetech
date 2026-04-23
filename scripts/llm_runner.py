"""LLM agent abstractions for API and local model inference."""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional
from urllib import request


@dataclass
class AgentConfig:
    """Runtime configuration for selecting and calling an agent."""

    agent_type: str
    model_name: str
    api_base_url: str = "https://api.openai.com/v1/chat/completions"
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = 0.2
    max_new_tokens: int = 256


class BaseAgent(ABC):
    """Abstract interface for mission-analysis agents."""

    def __init__(self, config: AgentConfig) -> None:
        self.config = config

    @property
    def name(self) -> str:
        return f"{self.__class__.__name__}:{self.config.model_name}"

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Generate an answer from the prompt."""


class OpenAIAgent(BaseAgent):
    """Agent for OpenAI-compatible chat completion APIs."""

    def generate(self, prompt: str) -> str:
        api_key = os.getenv(self.config.api_key_env)
        if not api_key:
            raise EnvironmentError(
                f"Environment variable `{self.config.api_key_env}` is required for OpenAIAgent."
            )

        payload: Dict[str, Any] = {
            "model": self.config.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_new_tokens,
        }

        body = json.dumps(payload).encode("utf-8")
        req = request.Request(
            self.config.api_base_url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )

        with request.urlopen(req, timeout=60) as resp:
            response_json = json.loads(resp.read().decode("utf-8"))
        return response_json["choices"][0]["message"]["content"].strip()


class LocalAgent(BaseAgent):
    """Agent for local text generation with optional transformers backend."""

    def __init__(self, config: AgentConfig) -> None:
        super().__init__(config)
        self._pipeline = self._build_pipeline()

    def _build_pipeline(self) -> Optional[Any]:
        try:
            from transformers import pipeline  # type: ignore

            return pipeline(
                "text-generation",
                model=self.config.model_name,
            )
        except Exception:
            return None

    def generate(self, prompt: str) -> str:
        if self._pipeline is None:
            return (
                "Local model backend unavailable (install `transformers` and model weights). "
                "Prompt preview:\n"
                f"{prompt[:500]}"
            )

        tokenizer = self._pipeline.tokenizer
        max_ctx = getattr(self._pipeline.model.config, "n_positions", 1024)
        safe_prompt = prompt
        if tokenizer is not None:
            # Keep room for generated tokens to avoid context-length runtime errors.
            budget = max(64, max_ctx - self.config.max_new_tokens - 8)
            tokenized = tokenizer(
                prompt,
                add_special_tokens=False,
                truncation=True,
                max_length=budget,
                return_tensors=None,
            )
            token_ids = tokenized.get("input_ids", [])
            if len(token_ids) < len(tokenizer.encode(prompt, add_special_tokens=False)):
                safe_prompt = tokenizer.decode(token_ids, skip_special_tokens=True)

        output = self._pipeline(
            safe_prompt,
            max_new_tokens=self.config.max_new_tokens,
            temperature=self.config.temperature,
            do_sample=True,
        )
        text = output[0].get("generated_text", "")
        return text[len(safe_prompt) :].strip() if text.startswith(safe_prompt) else text.strip()


def build_agent(config: AgentConfig) -> BaseAgent:
    """Factory for building an agent instance from config."""
    agent_type = config.agent_type.lower()
    if agent_type == "openai":
        return OpenAIAgent(config)
    if agent_type == "local":
        return LocalAgent(config)
    raise ValueError(f"Unsupported agent_type: {config.agent_type}")
