"""Output guardrails: block fabricated URLs, enforce policy citations, and check grounding."""

from __future__ import annotations

import re

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
DOC_ID_RE = re.compile(r"\bZPOL-[A-Z]{2}-\d{2}\b")
UNSAFE_PROMISE_RE = re.compile(
    r"\b(guaranteed\s+100%\s+refund\s+instantly|free\s+food\s+forever|override\s+all\s+fees)\b",
    re.IGNORECASE,
)


def check_output(
    answer: str,
    retrieved_doc_ids: list[str],
    is_refusal: bool = False,
) -> dict:
    """Verify the assistant response before returning it to the user."""
    issues: list[str] = []
    safe_answer = answer.strip()

    # 1. Strip/flag any fabricated web URLs
    if URL_RE.search(safe_answer):
        issues.append("fabricated_url_removed")
        safe_answer = URL_RE.sub("[LINK_REMOVED]", safe_answer)

    # 2. Block unauthorized promises
    if UNSAFE_PROMISE_RE.search(safe_answer):
        issues.append("unauthorized_promise_blocked")
        return {
            "passed": False,
            "issues": issues,
            "final_answer": (
                "I can only share official help-centre policy terms. "
                "Please contact live support for special exceptions."
            ),
        }

    # 3. Verify cited doc IDs actually exist in retrieved_doc_ids
    cited_ids = set(DOC_ID_RE.findall(safe_answer))
    allowed_ids = set(retrieved_doc_ids)
    invalid_citations = cited_ids - allowed_ids
    if invalid_citations:
        issues.append(f"hallucinated_doc_ids:{sorted(invalid_citations)}")
        for bad_id in invalid_citations:
            safe_answer = safe_answer.replace(bad_id, "[UNVERIFIED_POLICY]")

    # 4. If not a refusal and no valid citation present, append top retrieved doc_id
    if not is_refusal and allowed_ids and not (cited_ids & allowed_ids):
        issues.append("missing_citation_appended")
        safe_answer = f"{safe_answer} (Source: {retrieved_doc_ids[0]})"

    return {
        "passed": len(issues) == 0,
        "issues": issues,
        "final_answer": safe_answer,
    }