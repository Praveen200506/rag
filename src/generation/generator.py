"""Vision-language answer generation with OpenAI and local fallback."""

from __future__ import annotations

import base64
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

LOGGER = logging.getLogger(__name__)

try:
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None


class AnswerGenerator:
    """Generates grounded answers using GPT-4o or local fallback strategy."""

    def __init__(self, model_name: str = "gpt-4o-mini") -> None:
        self.model_name = model_name
        self.api_key = os.getenv("OPENAI_API_KEY", "")
        self.client = OpenAI(api_key=self.api_key) if (self.api_key and OpenAI) else None

    @staticmethod
    def _to_base64(image_path: str | Path) -> str:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode("utf-8")

    def _build_prompt(self, query: str, context: Dict[str, Any]) -> str:
        sources = "\n".join(
            [
                f"- doc={s['document_id']} page={s['page_number']} type={s['content_type']} snippet={str(s['snippet'])[:180]}"
                for s in context.get("sources", [])[:10]
            ]
        )
        return (
            "You are a multimodal RAG assistant. Answer only from retrieved evidence. "
            "Cite page numbers and visual references explicitly using phrases like "
            "'As shown in the chart on page 3'.\n"
            f"User question: {query}\n"
            f"Retrieved sources:\n{sources}\n"
            "Provide a concise answer and mention uncertainty if evidence is weak."
        )

    def _openai_generate(self, query: str, context: Dict[str, Any]) -> str:
        prompt = self._build_prompt(query, context)
        content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        for image in context.get("images", [])[:3]:
            image_path = image.get("metadata", {}).get("image_path") or image.get("metadata", {}).get("content")
            if image_path and Path(image_path).exists():
                b64 = self._to_base64(image_path)
                content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": content}],
            temperature=0.2,
        )
        return response.choices[0].message.content or "No answer returned."

    def _local_fallback(self, query: str, context: Dict[str, Any]) -> str:
        """LLaVA-style fallback: deterministic grounded summary when VLM unavailable."""
        sources = context.get("sources", [])[:3]
        if not sources:
            return "I could not find relevant evidence in the indexed documents."
        pieces = []
        for src in sources:
            pieces.append(
                f"{src['document_id']} (page {src['page_number']}, {src['content_type']}): {str(src['snippet'])[:140]}"
            )
        return (
            f"Based on retrieved evidence for '{query}', "
            + " ; ".join(pieces)
            + ". As shown in the referenced pages, these sources collectively support the answer."
        )

    def generate(self, query: str, context: Dict[str, Any]) -> Tuple[str, List[Dict[str, Any]]]:
        """Generate final answer with source citations payload."""
        try:
            if self.client:
                answer = self._openai_generate(query, context)
            else:
                answer = self._local_fallback(query, context)
        except Exception as exc:  # pragma: no cover - network or provider failures
            LOGGER.warning("Primary generator failed, using fallback: %s", exc)
            answer = self._local_fallback(query, context)
        return answer, context.get("sources", [])
