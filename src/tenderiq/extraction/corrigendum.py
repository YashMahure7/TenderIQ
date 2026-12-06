
"""Apply tender amendments without losing original values."""

from tenderiq.schemas import (
    ParameterRecord,
    AmendmentRecord,
    CorrigendumLogEntry,
    SourceReference,
)


def apply_parameter_amendment(
    parameter: ParameterRecord,
    amended_value,
    corrigendum_file,
    target_reference,
    source_reference,
    amended_unit="Not specified",
    issue_date="Not specified",
):
    """Update a parameter and preserve its amendment history."""

    original_value = parameter.original_value

    if original_value == "Not specified":
        original_value = parameter.effective_value

    if original_value == "Not specified":
        raise ValueError(
            "Cannot apply amendment: original value is missing."
        )

    # Keep the original value and record the amendment
    amendment = AmendmentRecord(
        corrigendum_file=corrigendum_file,
        issue_date=issue_date,
        clause_or_reference=target_reference,
        original_value=original_value,
        original_unit=parameter.original_unit,
        amended_value=amended_value,
        amended_unit=amended_unit,
        effective_value=amended_value,
        effective_unit=amended_unit,
        source_references=[source_reference],
    )

    # Create the updated parameter
    updated_parameter = parameter.model_copy(deep=True)

    updated_parameter.status = "amended_by_corrigendum"
    updated_parameter.original_value = original_value
    updated_parameter.effective_value = amended_value
    updated_parameter.effective_unit = amended_unit
    updated_parameter.amendment_history.append(amendment)
    updated_parameter.source_references.append(source_reference)
    updated_parameter.review_required = True
    updated_parameter.review_reason = (
        "Amendment applied. Human verification required."
    )

    # Create a separate audit log
    log = CorrigendumLogEntry(
        corrigendum_file=corrigendum_file,
        issue_date=issue_date,
        target_reference=target_reference,
        change_summary=(
            f"Value changed from {original_value} "
            f"to {amended_value}."
        ),
        original_value=original_value,
        amended_value=amended_value,
        effective_value=amended_value,
        amended_unit=amended_unit,
        effective_unit=amended_unit,
        source_references=[source_reference],
        review_required=True,
        review_reason="Verify amendment against the original tender.",
    )

    return updated_parameter, log
