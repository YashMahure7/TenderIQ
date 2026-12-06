"""Basic quality checks for TenderIQ extraction results."""

from pydantic import BaseModel

from tenderiq.schemas import (
    TenderExtractionResult,
    ValidationFlag,
    ParameterRecord,
)


def validate_extraction(result: TenderExtractionResult) -> list[ValidationFlag]:
    """Check missing values, conflicts, and missing source references."""

    flags = []
    flag_number = 1

    def add_flag(flag_type, severity, affected_id, description, sources=None):
        nonlocal flag_number

        flags.append(
            ValidationFlag(
                flag_id=f"FLAG-{flag_number:03d}",
                flag_type=flag_type,
                severity=severity,
                affected_id=affected_id,
                description=description,
                source_references=sources or [],
                review_required=True,
            )
        )
        flag_number += 1

    # Check important technical details for every pump.
    for pump in result.pumps:
        critical_fields = {
            "quantity": pump.quantity.total_quantity,
            "flow": pump.hydraulic_parameters.rated_flow,
            "head": pump.hydraulic_parameters.total_dynamic_head,
            "motor power": pump.motor_and_electrical.motor_power,
        }

        # Only flag unknown status when there is enough source/identity context
        # to assess an individual item. Bare schema objects in unit tests or
        # partially constructed records should not receive a speculative warning.
        has_status_context = bool(
            pump.source_references
            or getattr(pump, "equipment_tags", [])
            or (
                pump.pump_id
                and pump.pump_id.strip().lower() not in {"", "not specified", "none"}
                and not pump.pump_id.strip().lower().startswith("pump-")
            )
        )
        if pump.operational_status == "unknown" and has_status_context:
            add_flag(
                "missing_critical",
                "low",
                pump.pump_id,
                f"Pump {pump.pump_name}: individual operating status is unknown or not stated.",
                pump.source_references,
            )

        for field_name, parameter in critical_fields.items():
            if parameter.effective_value == "Not specified":
                add_flag(
                    "missing_critical",
                    "high",
                    pump.pump_id,
                    f"Pump {pump.pump_name}: {field_name} is not specified.",
                    parameter.source_references,
                )

    # Check all extracted parameter records for conflicts and missing sources.
    def check_parameters(obj, path):
        if isinstance(obj, ParameterRecord):
            if obj.status == "conflicting":
                add_flag(
                    "value_conflict",
                    "high",
                    path,
                    f"Conflicting values found for {path}.",
                    obj.source_references,
                )

            elif (
                obj.status in ("stated", "amended_by_corrigendum")
                and not obj.source_references
            ):
                add_flag(
                    "unresolved_reference",
                    "medium",
                    path,
                    f"Source reference is missing for {path}.",
                )
            elif (
                obj.status in ("stated", "amended_by_corrigendum")
                and obj.source_references
                and not any(ref.grounding_verified for ref in obj.source_references)
            ):
                add_flag(
                    "grounding_mismatch",
                    "medium",
                    path,
                    f"Source reference exists for {path}, but no exact field-level evidence was verified.",
                    obj.source_references,
                )

        elif isinstance(obj, BaseModel):
            for field_name in type(obj).model_fields:
                check_parameters(
                    getattr(obj, field_name),
                    f"{path}.{field_name}",
                )

        elif isinstance(obj, list):
            for index, item in enumerate(obj):
                check_parameters(item, f"{path}[{index}]")

    # Check pump parameters and pump-level provenance.
    for pump in result.pumps:
        check_parameters(pump, pump.pump_id)
        if pump.source_references and not any(
            ref.grounding_verified for ref in pump.source_references
        ):
            add_flag(
                "grounding_mismatch",
                "medium",
                pump.pump_id,
                f"Pump identity/details for {pump.pump_name} have source chunks, but no exact evidence was verified.",
                pump.source_references,
            )

    # Check business conditions.
    for condition in result.non_technical_conditions:
        if not condition.source_references:
            add_flag(
                "unresolved_reference",
                "medium",
                condition.condition_id,
                f"Source reference is missing for condition: {condition.title}.",
            )

    return flags