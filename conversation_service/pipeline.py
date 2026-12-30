from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from groq import Groq
from pinecone import Pinecone

from .cache import SemanticCache
from .config import MODELS, SETTINGS
from .guardrails import Guardrails
from .memory import ConversationMemory, Message
from .model_gateway import ModelGateway
from .retriever import HybridRetriever
from .embedding_provider import LazyHuggingFaceEmbeddings
from .observability import log_event
from .query_normalization import add_implicit_domain


PROJECT_ROOT = Path(__file__).resolve().parent.parent

UNRELATED_RESPONSE = (
    "Please ask a question related to ALS or motor neuron disease."
)


@dataclass(frozen=True)
class ConversationResult:
    answer: str
    sources: list[str]
    model: str | None = None
    cache_hit: bool = False


class ALSConversationService:
    def __init__(self, selected_model: str = MODELS.primary):
        self.require_environment()

        self.pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
        self.embeddings = LazyHuggingFaceEmbeddings(
            model_name=SETTINGS.embedding_model,
        )
        self.memory = ConversationMemory(SETTINGS.database_path)
        self.cache = SemanticCache(
            SETTINGS.database_path,
            self.embeddings,
            SETTINGS.semantic_cache_threshold,
        )
        self.guardrails = Guardrails(
            groq_api_key=os.environ["GROQ_API_KEY"],
            prompt_guard_model=MODELS.prompt_guard,
        )

        allowed_models = (
            MODELS.primary,
            MODELS.fallback_1,
            MODELS.fallback_2,
        )
        selected = selected_model if selected_model in allowed_models else MODELS.primary
        self.model_gateway = ModelGateway(
            api_key=os.environ["GROQ_API_KEY"],
            models=[selected, *allowed_models],
            max_retries=SETTINGS.max_retries,
        )

        self.retriever = HybridRetriever(
            pc=self.pc,
            index_name=SETTINGS.pinecone_index,
            embeddings=self.embeddings,
            rerank_model=SETTINGS.rerank_model,
            dense_candidate_count=SETTINGS.dense_candidate_count,
            rerank_candidate_count=SETTINGS.rerank_candidate_count,
            final_context_count=SETTINGS.final_context_count,
            rerank_threshold=SETTINGS.rerank_threshold,
        )

        self.system_prompt = self._build_system_prompt()

    @staticmethod
    def require_environment() -> None:
        missing = [
            name
            for name in ("PINECONE_API_KEY", "GROQ_API_KEY")
            if not os.environ.get(name)
        ]
        if missing:
            raise RuntimeError(f"Missing environment variables: {', '.join(missing)}")

    @staticmethod
    def _build_system_prompt() -> str:
        prompt_path = PROJECT_ROOT / "conversation_service" / "system_prompt.txt"
        if prompt_path.exists():
            stable_prompt = prompt_path.read_text(encoding="utf-8").strip()
        else:
            stable_prompt = "You are a careful ALS/MND RAG assistant."

        return stable_prompt

    def _summarize_if_needed(self, session_id: str) -> None:
        summary, recent = self.memory.get_context(session_id)
        message_count = self.memory.get_message_count(session_id)
        if len(recent) < 5 or message_count % 5 != 0:
            return

        # The prompt and summary are kept stable. Groq can prompt-cache this prefix.
        groq = Groq(api_key=os.environ["GROQ_API_KEY"])
        transcript = "\n".join(
            f"{message.role}: {message.content}" for message in recent
        )
        response = groq.chat.completions.create(
            model=MODELS.fallback_2,
            temperature=0,
            max_completion_tokens=180,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Summarize the conversation for future ALS/MND assistance. "
                        "Preserve user symptoms, constraints, decisions, and unanswered questions."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Previous summary:\n{summary}\n\nRecent messages:\n{transcript}",
                },
            ],
        )
        summary = response.choices[0].message.content or summary
        self.memory.update_summary(session_id, summary)

    def ask(self, session_id: str, user_input: str) -> ConversationResult:
        user_input = user_input.strip()
        log_event(session_id, "request", "received", {
            "input_length": len(user_input),
        })
        if not user_input:
            return ConversationResult("Please enter a question.", [], None, False)

        summary, recent = self.memory.get_context(session_id)
        guardrail_context = "\n".join(
            part for part in [summary, *(message.content for message in recent)] if part
        )
        input_result = self.guardrails.check_input(
            user_input,
            conversation_context=guardrail_context,
        )
        if not input_result.allowed:
            log_event(session_id, "input_guardrail", "blocked", {
                "reason": input_result.reason,
                "pii_types": list(input_result.pii_types),
            })
            return ConversationResult(input_result.reason, [], None, False)

        log_event(session_id, "personal_information", "redacted" if input_result.pii_types else "clean", {
            "pii_types": list(input_result.pii_types),
        })

        sanitized_input = input_result.sanitized_text or user_input
        scoped_query = add_implicit_domain(sanitized_input)
        log_event(session_id, "input_guardrail", "passed", {
            "reason": input_result.reason,
            "pii_types": list(input_result.pii_types),
        })

        cache_hit = self.cache.find(scoped_query)
        if cache_hit:
            log_event(session_id, "semantic_cache", "hit", {
                "similarity": cache_hit.similarity,
                "threshold": SETTINGS.semantic_cache_threshold,
            })
            output_result = self.guardrails.check_output(cache_hit.answer)
            if not output_result.allowed:
                log_event(session_id, "output_guardrail", "blocked", {
                    "reason": output_result.reason,
                })
                return ConversationResult(output_result.reason, [], None, False)

            cache_answer = output_result.sanitized_text or cache_hit.answer
            log_event(session_id, "output_guardrail", "redacted" if output_result.pii_types else "passed", {
                "reason": output_result.reason,
                "pii_types": list(output_result.pii_types),
            })

            self.memory.add_messages(
                session_id,
                [
                    Message("user", sanitized_input),
                    Message("assistant", cache_answer),
                ],
            )
            return ConversationResult(
                cache_answer,
                cache_hit.sources,
                "semantic-cache",
                True,
            )

        log_event(session_id, "semantic_cache", "miss", {
            "threshold": SETTINGS.semantic_cache_threshold,
        })
        context, sources, accepted = self.retriever.retrieve(scoped_query)
        log_event(session_id, "retrieval", "completed", {
            "reranked_documents": len(accepted),
            "sources": sources,
        })
        if not context:
            log_event(session_id, "document_gate", "blocked", {
                "reason": "No reranked document passed the relevance threshold",
            })
            answer = (
                "I could not find sufficiently relevant information in the stored ALS/MND documents. "
                "Please ask a more specific question or consult a qualified healthcare professional."
            )
            self.memory.add_messages(
                session_id,
                [Message("user", sanitized_input), Message("assistant", answer)],
            )
            return ConversationResult(answer, sources, None, False)

        log_event(session_id, "document_gate", "passed", {
            "document_count": len(accepted),
        })

        summary, recent = self.memory.get_context(session_id)
        recent_context = "\n".join(
            f"{message.role}: {message.content}" for message in recent
        )

        messages = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "system",
                "content": (
                    "Conversation summary before recent messages:\n"
                    f"{summary or 'No earlier summary.'}\n\n"
                    "Last five messages:\n"
                    f"{recent_context or 'No earlier messages.'}"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question: {sanitized_input}\n\n"
                    f"Retrieved context:\n{context}\n\n"
                    "Reply with: (1) the answer, (2) a criticality label, "
                    "and (3) the precautions or escalation advice when relevant."
                ),
            },
        ]

        answer, used_model = self.model_gateway.chat(
            messages=messages,
            temperature=float(os.getenv("GROQ_TEMPERATURE", "0.2")),
            max_tokens=int(os.getenv("GROQ_MAX_TOKENS", "700")),
            event_callback=lambda model, attempt, status, detail: log_event(
                session_id,
                "model_gateway",
                status,
                {"model": model, "attempt": attempt, "detail": detail},
            ),
        )

        output_result = self.guardrails.check_output(answer)
        if not output_result.allowed:
            log_event(session_id, "output_guardrail", "blocked", {
                "reason": output_result.reason,
            })
            answer = output_result.reason
            used_model = None
        else:
            answer = output_result.sanitized_text or answer
            log_event(session_id, "output_guardrail", "redacted" if output_result.pii_types else "passed", {
                "reason": output_result.reason,
                "pii_types": list(output_result.pii_types),
            })

        self.cache.add(scoped_query, answer, sources)
        self.memory.add_messages(
            session_id,
            [Message("user", sanitized_input), Message("assistant", answer)],
        )
        self._summarize_if_needed(session_id)

        return ConversationResult(answer, sources, used_model, False)
