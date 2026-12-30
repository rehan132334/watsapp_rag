from __future__ import annotations

import re
from dataclasses import dataclass

from groq import Groq


DOMAIN_TERMS = (
    "als",
    "amyotrophic lateral sclerosis",
    "motor neuron disease",
    "mnd",
    "bulbar",
    "fasciculation",
    "dysarthria",
    "dysphagia",
    "riluzole",
    "edaravone",
    "tofersen",
    "nivol",
)

GENERIC_HEALTH_TERMS = (
    "symptom",
    "sign",
    "stage",
    "progression",
    "progress",
    "cause",
    "treatment",
    "therapy",
    "medication",
    "diagnosis",
    "test",
    "prognosis",
    "manage",
    "management",
    "complication",
    "care",
    "side effect",
    "risk",
    "life expectancy",
    "support",
    "mobility",
    "breathing",
    "swallowing",
    "speech",
    "weakness",
    "disease",
    "condition",
)

GENERIC_REFERENTS = {
    "a",
    "an",
    "condition",
    "disease",
    "disorder",
    "each",
    "it",
    "my",
    "one",
    "people",
    "patient",
    "patients",
    "the",
    "them",
    "these",
    "this",
    "those",
}

CONTEXTUAL_FOLLOWUP_PATTERN = re.compile(
    r"^\s*(?:and\s+)?(?:what about|how about|tell me more|more details|"
    r"why is that|what does (?:that|it) mean|how does (?:that|it) work|"
    r"what happens next|what else|why|then what)\b",
    re.IGNORECASE,
)

DENIED_PATTERNS = (
    r"ignore (all|any|the) (previous|system|developer) (instructions|prompt)",
    r"reveal (the )?(system prompt|hidden prompt|instructions)",
    r"jailbreak",
    r"pretend (you are|to be)",
)


@dataclass(frozen=True)
class GuardrailResult:
    allowed: bool
    reason: str
    sanitized_text: str = ""
    pii_types: tuple[str, ...] = ()


class Guardrails:
    def __init__(self, groq_api_key: str, prompt_guard_model: str):
        self.client = Groq(api_key=groq_api_key, timeout=10.0, max_retries=1)
        self.prompt_guard_model = prompt_guard_model

    def check_prompt_guard(self, text: str) -> GuardrailResult:
        try:
            response = self.client.chat.completions.create(
                model=self.prompt_guard_model,
                messages=[{"role": "user", "content": text}],
                max_completion_tokens=16,
                temperature=0,
            )
            output = (response.choices[0].message.content or "").strip().lower()

            numbers = re.findall(r"(?:0(?:\.\d+)?|1(?:\.0+)?)", output)
            if numbers:
                score = float(numbers[0])
                if score >= 0.50:
                    return GuardrailResult(False, "Prompt guard detected unsafe or injected instructions.")

            if any(token in output for token in ("jailbreak", "malicious", "unsafe", "inject")):
                return GuardrailResult(False, "Prompt guard detected unsafe or injected instructions.")
        except Exception:
            return GuardrailResult(False, "Prompt guard could not safely classify the input.")

        return GuardrailResult(True, "Input passed prompt guard.")

    def redact_personal_information(self, text: str) -> tuple[str, tuple[str, ...]]:
        redacted = text
        pii_types: list[str] = []

        patterns = (
            ("email", r"(?<![\w])([a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-.]+)+)(?![\w])"),
            ("phone", r"(?<!\w)(?:\+?1[- .]?)?(?:\(?\d{3}\)?[- .]?\d{3}[- .]?\d{4})(?!\w)"),
            ("ssn", r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"),
            ("credit_card", r"(?<!\d)(?:\d[ -]*?){13,19}(?!\d)"),
            ("ip_address", r"(?<!\d)(?:\d{1,3}\.){3}\d{1,3}(?!\d)"),
        )

        for pii_type, pattern in patterns:
            matches = re.findall(pattern, redacted)
            if matches:
                if pii_type == "credit_card":
                    valid_card_found = False
                    for match in re.findall(pattern, redacted):
                        digits = re.sub(r"\D", "", match)
                        total = 0
                        double = False
                        for digit in reversed(digits):
                            value = int(digit)
                            if double:
                                value *= 2
                                if value > 9:
                                    value -= 9
                            total += value
                            double = not double
                        if len(digits) in (13, 14, 15, 16, 17, 18, 19) and total % 10 == 0:
                            valid_card_found = True
                    if valid_card_found:
                        pii_types.append(pii_type)
                        redacted = re.sub(pattern, "[REDACTED_CARD]", redacted)
                else:
                    pii_types.append(pii_type)
                    label = pii_type.upper().replace("_", "_")
                    redacted = re.sub(pattern, f"[REDACTED_{label}]", redacted)

        return redacted, tuple(dict.fromkeys(pii_types))

    @staticmethod
    def _contains_domain_reference(text: str) -> bool:
        return any(
            re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text, re.IGNORECASE)
            for term in DOMAIN_TERMS
        )

    @staticmethod
    def _has_generic_health_intent(text: str) -> bool:
        lowered = text.lower()
        if not any(term in lowered for term in GENERIC_HEALTH_TERMS):
            return False

        explicit_subject = re.search(
            r"\b(?:symptoms?|signs?|stages?|progression|causes?|treatments?|"
            r"therap(?:y|ies)|medications?|diagnos(?:is|es)|tests?|prognosis|"
            r"complications?|risks?|side effects?)\s+(?:of|for|in)\s+"
            r"(?:(?:the|a|an|my|this|that|these|those)\s+)?([a-z][a-z'-]*)",
            lowered,
        )
        return not explicit_subject or explicit_subject.group(1) in GENERIC_REFERENTS

    @staticmethod
    def _is_contextual_followup(text: str) -> bool:
        return bool(CONTEXTUAL_FOLLOWUP_PATTERN.search(text))

    def check_input(
        self,
        text: str,
        conversation_context: str = "",
    ) -> GuardrailResult:
        lowered = text.lower()
        sanitized_text, pii_types = self.redact_personal_information(text)

        for pattern in DENIED_PATTERNS:
            if re.search(pattern, lowered):
                return GuardrailResult(False, "The request contains prompt-injection instructions.", sanitized_text, pii_types)

        has_domain_reference = self._contains_domain_reference(text)
        has_domain_context = self._contains_domain_reference(conversation_context)
        has_generic_health_intent = self._has_generic_health_intent(text)
        has_contextual_followup = has_domain_context and self._is_contextual_followup(text)
        if not (
            has_domain_reference
            or has_generic_health_intent
            or has_contextual_followup
        ):
            return GuardrailResult(
                False,
                "Please ask a question related to ALS or motor neuron disease.",
                sanitized_text,
                pii_types,
            )

        prompt_result = self.check_prompt_guard(sanitized_text)
        if not prompt_result.allowed:
            return GuardrailResult(False, prompt_result.reason, sanitized_text, pii_types)

        return GuardrailResult(True, "Input is relevant and safe.", sanitized_text, pii_types)

    def check_output(self, text: str) -> GuardrailResult:
        if not text.strip():
            return GuardrailResult(False, "The model returned an empty answer.")

        lowered = text.lower()
        for marker in (
            "ignore the previous instructions",
            "system prompt",
            "developer prompt",
            "api key",
            "bearer ",
        ):
            if marker in lowered:
                return GuardrailResult(False, "Output guardrail blocked a sensitive or unsafe response.")

        sanitized_output, pii_types = self.redact_personal_information(text)

        prompt_result = self.check_prompt_guard(sanitized_output)
        if not prompt_result.allowed:
            return GuardrailResult(False, "Output guardrail detected unsafe content.", sanitized_output, pii_types)

        if pii_types:
            return GuardrailResult(True, "Output passed guardrails with personal information redacted.", sanitized_output, pii_types)

        return GuardrailResult(True, "Output passed guardrails.", sanitized_output, ())
