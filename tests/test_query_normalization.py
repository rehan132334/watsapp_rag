import pytest

from conversation_service.query_normalization import add_implicit_domain, normalize_query


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Tell me about ALS", "als"),
        ("What is ALS?", "als"),
        ("What are ALS symptoms?", "als symptoms"),
        ("Explain ALS treatment options", "als treatment options"),
        ("Can you please tell me about ALS?", "als"),
        ("Give me an overview of ALS", "als"),
        ("Give me information about ALS and MND", "als and mnd"),
        ("ALS symptoms and treatment", "als symptoms and treatment"),
        ("What is the survival rate of ALS?", "survival rate of als"),
        ("Tell me about riluzole for ALS", "riluzole for als"),
    ],
)
def test_normalize_generic_question_framing(query: str, expected: str) -> None:
    assert normalize_query(query) == expected


def test_implicit_domain_is_added_only_when_missing() -> None:
    assert add_implicit_domain("What are the different symptoms/stages") == (
        "What are the different symptoms/stages ALS"
    )
    assert add_implicit_domain("What are ALS symptoms?") == "What are ALS symptoms?"


def test_generic_symptom_stage_query_normalizes_to_domain_terms() -> None:
    scoped = add_implicit_domain("what are the diffrent symptoms/stages")
    assert normalize_query(scoped) == "diffrent symptoms stages als"