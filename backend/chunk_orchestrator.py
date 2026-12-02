
# backend/chunk_orchestrator.py

from typing import List, Optional, Tuple

from backend.schemas import PartialClaimSchema, ExtractedClaimSchema


class ChunkOrchestrator:

    @staticmethod
    def _merge_text_values(values: List[Optional[str]], field_name: str) -> Tuple[Optional[str], List[str]]:
        """
        Collect non-empty text values.
        Preserve conflicting values as contradictions.
        """
        cleaned = []

        for value in values:
            if value and value.strip():
                value = value.strip()

                if value not in cleaned:
                    cleaned.append(value)

        if not cleaned:
            return None, []

        contradictions = []

        if len(cleaned) > 1:
            contradictions.append(
                f"Conflicting {field_name} values across receipt chunks: "
                + " | ".join(cleaned)
            )

        return cleaned[0], contradictions

    @staticmethod
    def _merge_amount_values(values: List[Optional[float]], field_name: str):
        cleaned = []

        for value in values:
            if value is not None and value not in cleaned:
                cleaned.append(value)

        if not cleaned:
            return None, []

        contradictions = []

        if len(cleaned) > 1:
            contradictions.append(
                f"Conflicting {field_name} values across receipt chunks: "
                + " | ".join(str(value) for value in cleaned)
            )

        return cleaned[0], contradictions

    def merge_chunks(
        self,
        partial_results: List[PartialClaimSchema],
    ) -> ExtractedClaimSchema:

        if not partial_results:
            raise ValueError("Cannot merge an empty list of chunk results.")

        contradictions = []
        unverified_claims = []
        line_items = []
        injection_evidence = []

        # Merge text fields
        merchant_name, conflicts = self._merge_text_values(
            [r.merchant_name for r in partial_results], "merchant name"
        )
        contradictions.extend(conflicts)

        expense_date, conflicts = self._merge_text_values(
            [r.expense_date for r in partial_results], "expense date"
        )
        contradictions.extend(conflicts)

        invoice_number, conflicts = self._merge_text_values(
            [r.invoice_number for r in partial_results], "invoice number"
        )
        contradictions.extend(conflicts)

        # Merge category
        categories = list(dict.fromkeys(
            r.category for r in partial_results if r.category != "UNKNOWN"
        ))

        category = categories[0] if categories else "UNKNOWN"

        if len(categories) > 1:
            contradictions.append(
                "Conflicting expense categories across receipt chunks: "
                + " | ".join(categories)
            )

        # Merge currency
        currencies = list(dict.fromkeys(
    r.currency.strip().upper()
    for r in partial_results
    if r.currency and r.currency.strip()
))

        currency = currencies[0] if currencies else None

        if len(currencies) > 1:
            contradictions.append(
                "Conflicting currencies across receipt chunks: "
                + " | ".join(currencies)
            )

        # Merge monetary values
        subtotal_amount, conflicts = self._merge_amount_values(
            [r.subtotal_amount for r in partial_results], "subtotal"
        )
        contradictions.extend(conflicts)

        tax_amount, conflicts = self._merge_amount_values(
            [r.tax_amount for r in partial_results], "tax"
        )
        contradictions.extend(conflicts)

        total_amount, conflicts = self._merge_amount_values(
            [r.total_amount for r in partial_results], "total amount"
        )
        contradictions.extend(conflicts)

        # Preserve all line items
        for result in partial_results:
            line_items.extend(result.line_items)
            contradictions.extend(result.internal_contradictions)
            unverified_claims.extend(result.unverified_claims)

            if result.injection_evidence:
                injection_evidence.append(result.injection_evidence)

        # Remove duplicate messages without losing order
        contradictions = list(dict.fromkeys(contradictions))
        unverified_claims = list(dict.fromkeys(unverified_claims))
        injection_evidence = list(dict.fromkeys(injection_evidence))

        # Calculate missing fields only after all chunks are merged
        missing_fields = []

        if not merchant_name:
            missing_fields.append("merchant_name")

        if not expense_date:
            missing_fields.append("expense_date")

        if total_amount is None:
            missing_fields.append("total_amount")

        if category == "UNKNOWN":
            missing_fields.append("category")

        # Conservative confidence: use the lowest chunk confidence
        confidence = min(
            result.confidence_score for result in partial_results
        )

        # Build final recommendation
        if injection_evidence or any(
            result.prompt_injection_detected for result in partial_results
        ):
            recommendation = "REJECT"

        elif contradictions:
            recommendation = "HUMAN_REVIEW"

        elif missing_fields or unverified_claims:
            recommendation = "NEEDS_CLARIFICATION"

        else:
            recommendation = "APPROVE"

        reasoning = (
            f"Merged information from {len(partial_results)} receipt chunk(s). "
            f"Found {len(line_items)} line item(s), "
            f"{len(contradictions)} contradiction(s), "
            f"and {len(missing_fields)} missing required field(s)."
        )

        return ExtractedClaimSchema(
            merchant_name=merchant_name,
            expense_date=expense_date,
            invoice_number=invoice_number,
            category=category,
            currency=currency,
            subtotal_amount=subtotal_amount,
            tax_amount=tax_amount,
            total_amount=total_amount,
            line_items=line_items,
            missing_required_fields=missing_fields,
            internal_contradictions=contradictions,
            unverified_claims=unverified_claims,
            prompt_injection_detected=any(
                result.prompt_injection_detected for result in partial_results
            ),
            injection_evidence=" | ".join(injection_evidence) or None,
            ai_recommendation=recommendation,
            confidence_score=confidence,
            reasoning_summary=reasoning,
        )


chunk_orchestrator = ChunkOrchestrator()
