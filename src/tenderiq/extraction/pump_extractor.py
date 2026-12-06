"""Structured pump extraction for TenderIQ.

The LLM returns explicit, separately named fields. This prevents values such as
BHP at duty point from being silently mapped to motor rating.
"""
import re
from pydantic import BaseModel, Field

from tenderiq.schemas import (
    PumpSpec, PumpQuantity, ParameterRecord, HydraulicParameters,
    FluidProperties, MotorAndElectrical, ConstructionAndMaterials,
    StandardsAndTesting, SpecialRequirement, NonPumpEquipmentItem, SourceReference,
    PackIngestionResult,
)
from tenderiq.llm.client import LLMClient


class FieldEvidence(BaseModel):
    field_name: str
    evidence: str


class ExtractedPump(BaseModel):
    pump_id: str = "Not specified"
    pump_name: str = "Not specified"
    service_application: str = "Not specified"
    pump_category: str = "Not specified"
    pump_subtype: str = "Not specified"
    equipment_tags: list[str] = Field(default_factory=list)
    operational_status: str = "unknown"

    quantity: str = "Not specified"
    working_count: str = "Not specified"
    standby_count: str = "Not specified"
    configuration_note: str = "Not specified"

    rated_flow: str = "Not specified"
    min_flow: str = "Not specified"
    max_flow: str = "Not specified"
    total_dynamic_head: str = "Not specified"
    static_head: str = "Not specified"
    discharge_pressure: str = "Not specified"
    suction_condition_or_lift: str = "Not specified"
    npsha: str = "Not specified"
    npshr_max: str = "Not specified"
    operating_speed_rpm: str = "Not specified"
    min_efficiency_pct: str = "Not specified"
    turndown_ratio: str = "Not specified"

    liquid_name: str = "Not specified"
    temperature_min: str = "Not specified"
    temperature_normal: str = "Not specified"
    temperature_max: str = "Not specified"
    specific_gravity: str = "Not specified"
    viscosity: str = "Not specified"
    ph: str = "Not specified"
    solids_concentration: str = "Not specified"
    max_particle_size: str = "Not specified"
    chemical_characteristics: str = "Not specified"

    casing_material: str = "Not specified"
    impeller_or_wetted_material: str = "Not specified"
    shaft_material: str = "Not specified"
    wear_ring_or_trim_material: str = "Not specified"
    shaft_seal_type: str = "Not specified"
    suction_nozzle_size: str = "Not specified"
    discharge_nozzle_size: str = "Not specified"
    flange_standard: str = "Not specified"
    mounting_type: str = "Not specified"

    motor_power: str = "Not specified"
    voltage: str = "Not specified"
    frequency: str = "Not specified"
    phases: str = "Not specified"
    enclosure_ip_rating: str = "Not specified"
    efficiency_class: str = "Not specified"
    hazardous_area_classification: str = "Not specified"
    starter_or_vfd_requirement: str = "Not specified"

    manufacturer: str = "Not specified"
    model: str = "Not specified"
    bhp_at_duty_point: str = "Not specified"
    shut_off_head: str = "Not specified"
    column_length: str = "Not specified"
    column_diameter: str = "Not specified"
    shaft_diameter: str = "Not specified"
    test_certificate_number: str = "Not specified"
    year_of_supply: str = "Not specified"
    remarks: list[str] = Field(default_factory=list)
    applicable_standards: list[str] = Field(default_factory=list)
    required_tests: list[str] = Field(default_factory=list)
    approved_makes: list[str] = Field(default_factory=list)
    special_requirements: list[str] = Field(default_factory=list)
    source_chunk_ids: list[str] = Field(default_factory=list)
    source_evidence: list[FieldEvidence] = Field(default_factory=list)


class SimpleExtractionResult(BaseModel):
    pumps: list[ExtractedPump] = Field(default_factory=list)
    non_pump_equipment_excluded: list[str] = Field(default_factory=list)


class PumpExtractionResult(BaseModel):
    pumps: list[PumpSpec] = Field(default_factory=list)
    non_pump_equipment_excluded: list[NonPumpEquipmentItem] = Field(default_factory=list)


PROMPT = """
Extract every pump specification from the supplied tender text. Read tables row by
row and preserve the exact value and unit as printed. Return one pump object per distinct pump tag / numbered pump / distinct pump type.
Do not combine values from different pump tags. If several identical pumps are
described together, retain the shared quantity and list explicitly stated tags.

CRITICAL FIELD SEPARATION:
- motor_power = motor nameplate/rated output only (e.g. 132 kW, 16 HP).
- bhp_at_duty_point = brake horsepower at pump duty point only.
- rated_flow = pump discharge/capacity/flow only.
- total_dynamic_head = TDH/head only.
Never copy BHP into motor_power, or head/flow into another field.
If the document gives a motor power in kW and a separate BHP, keep both separate.
Do not convert units. Preserve exact units and raw wording.

Extract all available fields in the response schema, including quantity and working/
standby split, flow range, head, speed, efficiency, fluid properties, materials,
motor electrical details, manufacturer/model, column/shaft diameters, test certificate number, standards, tests, remarks and special requirements. Extract operational_status separately for each numbered pump when stated:
operational, standby, under_maintenance, out_of_service, damaged, unknown.
If a field is absent, return "Not specified" (or unknown for status).
Do not infer missing values or calculate values.

The source may be a scanned table with imperfect OCR. Use surrounding row labels
to associate values with fields. If a value-to-label association is uncertain,
leave that field "Not specified" rather than guessing. Do not treat reference-only
existing equipment data as new contractual requirements.
Exclude valves, cranes, panels and other non-pump equipment from pump objects.
For source_evidence, return a list of records. Each record must contain:
- field_name: the exact response-schema field name
- evidence: the shortest exact verbatim supporting phrase copied from the source chunk
Never invent or paraphrase evidence. Use only exact chunk_id values from SOURCE
headers. Return valid JSON matching schema.
"""


def _clean(value):
    if value is None:
        return "Not specified"
    if isinstance(value, str):
        value = value.strip()
        return value if value and value.lower() not in {"n/a", "na", "none", "null"} else "Not specified"
    return str(value)


def make_parameter(value, references):
    value = _clean(value)
    if value == "Not specified":
        return ParameterRecord()
    return ParameterRecord(
        status="stated",
        original_value=value,
        raw_text=value,
        source_references=references,
        confidence="medium",
        review_required=True,
        review_reason="AI-extracted value requires human verification.",
    )


def _int_or_missing(value):
    match = re.search(r"\d+", _clean(value))
    return int(match.group()) if match else "Not specified"


def _normalize_evidence(text):
    return " ".join(str(text or "").lower().split())


def _chunk_search_text(chunk):
    table_text = " ".join(
        str(cell)
        for table in (chunk.tables or [])
        for row in table
        for cell in row
    )
    return f"{chunk.text or ''} {table_text}"


def _references_for(pump, chunk_map, field_name=None):
    """Create field-specific references; exact text matches alone are verified."""
    evidence = ""
    if field_name:
        for item in (pump.source_evidence or []):
            if item.field_name == field_name:
                evidence = item.evidence
                break
    normalized_evidence = _normalize_evidence(evidence)
    selected = []
    for chunk_id in pump.source_chunk_ids:
        chunk = chunk_map.get(chunk_id)
        if chunk is None:
            continue
        matched = bool(
            normalized_evidence
            and normalized_evidence in _normalize_evidence(_chunk_search_text(chunk))
        )
        if field_name and not matched:
            continue
        selected.append(SourceReference(
            filename=chunk.filename,
            page_number=chunk.page_number,
            excel_sheet=chunk.excel_sheet,
            row_or_cell=chunk.row_or_cell,
            excerpt=evidence if matched else (_chunk_search_text(chunk)[:500] or "Not specified"),
            grounding_verified=matched,
            grounding_note=(
                "Exact supporting text matched in source chunk."
                if matched else
                "Source chunk identified, but field-specific evidence was not verified."
            ),
        ))
    return selected


def _merge_values(existing, incoming):
    """Fill missing values from repeated pump mentions without overwriting data."""
    missing = (None, "", "Not specified")
    if isinstance(existing, dict) and isinstance(incoming, dict):
        merged = dict(existing)
        for key, value in incoming.items():
            if key not in merged:
                merged[key] = value
            else:
                merged[key] = _merge_values(merged[key], value)
        return merged
    if isinstance(existing, list) and isinstance(incoming, list):
        merged = list(existing)
        for value in incoming:
            if value not in merged:
                merged.append(value)
        return merged
    if existing in missing:
        return incoming if incoming not in missing else existing
    return existing



def _pump_identity(pump):
    """Identify pumps using source IDs or stable descriptive fields."""

    tags = tuple(sorted(
        str(x).strip().lower()
        for x in getattr(pump, "equipment_tags", [])
        if x and str(x).strip()
    ))

    if tags:
        return ("tags", tags)

    explicit_id = str(getattr(pump, "pump_id", "") or "").strip().lower()

    # Generated IDs are not actual equipment identifiers.
    is_generated_id = bool(
        re.fullmatch(r"pump[-_ ]?\d+", explicit_id)
    )

    if (
        explicit_id
        and explicit_id not in {"not specified", "none"}
        and not is_generated_id
    ):
        return ("id", explicit_id)

    # Fall back to descriptive identity when no real ID exists.
    name = _normalize_evidence(getattr(pump, "pump_name", ""))
    service = _normalize_evidence(
        getattr(pump, "service_application", "")
    )
    category = _normalize_evidence(
        getattr(pump, "pump_category", "")
    )

    missing = {"", "not specified", "none", "unknown"}

    if (
        name not in missing
        and service not in missing
        and category not in missing
    ):
        return ("description", name, service, category)

    return ("unidentified", id(pump))


def extract_pumps(ingestion, llm_client=None):
    if not ingestion.chunks:
        return PumpExtractionResult()

    client = llm_client or LLMClient()
    results = client.generate_structured_batched(
        prompt=PROMPT,
        response_model=SimpleExtractionResult,
        chunks=ingestion.chunks,
    )

    final = PumpExtractionResult()
    chunk_map = {chunk.chunk_id: chunk for chunk in ingestion.chunks}

    parameter_groups = {
        "hydraulic_parameters": {
            "rated_flow": "rated_flow", "min_flow": "min_flow",
            "max_flow": "max_flow", "total_dynamic_head": "total_dynamic_head",
            "static_head": "static_head", "discharge_pressure": "discharge_pressure",
            "suction_condition_or_lift": "suction_condition_or_lift",
            "npsha": "npsha", "npshr_max": "npshr_max",
            "operating_speed_rpm": "operating_speed_rpm",
            "min_efficiency_pct": "min_efficiency_pct", "turndown_ratio": "turndown_ratio",
        },
        "fluid_properties": {
            "liquid_name": "liquid_name", "temperature_min": "temperature_min",
            "temperature_normal": "temperature_normal", "temperature_max": "temperature_max",
            "specific_gravity": "specific_gravity", "viscosity": "viscosity",
            "ph": "ph", "solids_concentration": "solids_concentration",
            "max_particle_size": "max_particle_size",
            "chemical_characteristics": "chemical_characteristics",
        },
        "construction_and_materials": {
            "casing_material": "casing_material",
            "impeller_or_wetted_material": "impeller_or_wetted_material",
            "shaft_material": "shaft_material", "wear_ring_or_trim_material": "wear_ring_or_trim_material",
            "shaft_seal_type": "shaft_seal_type", "suction_nozzle_size": "suction_nozzle_size",
            "discharge_nozzle_size": "discharge_nozzle_size",
            "flange_standard": "flange_standard", "mounting_type": "mounting_type",
            "column_diameter": "column_diameter", "shaft_diameter": "shaft_diameter",
        },
        "motor_and_electrical": {
            "motor_power": "motor_power", "voltage": "voltage",
            "frequency": "frequency", "phases": "phases",
            "enclosure_ip_rating": "enclosure_ip_rating",
            "efficiency_class": "efficiency_class",
            "hazardous_area_classification": "hazardous_area_classification",
            "starter_or_vfd_requirement": "starter_or_vfd_requirement",
        },
    }

    for batch in (results or []):
        for item in batch.non_pump_equipment_excluded:
            item = _clean(item)
            if item != "Not specified":
                final.non_pump_equipment_excluded.append(NonPumpEquipmentItem(item_name=item))

        for pump in batch.pumps:
            name = _clean(pump.pump_name)
            if name == "Not specified":
                continue

            refs = _references_for(pump, chunk_map)
            pump_id = _clean(pump.pump_id)
            if pump_id == "Not specified":
                pump_id = f"PUMP-{len(final.pumps) + 1:02d}"

            group_values = {}
            for group, fields in parameter_groups.items():
                group_values[group] = {
                    schema_field: make_parameter(
                        getattr(pump, model_field),
                        _references_for(pump, chunk_map, model_field)
                    )
                    for schema_field, model_field in fields.items()
                }

            quantity = _clean(pump.quantity)
            total_quantity = make_parameter(quantity, _references_for(pump, chunk_map, "quantity"))
            working = _int_or_missing(pump.working_count)
            standby = _int_or_missing(pump.standby_count)
            config_note = _clean(pump.configuration_note)
            if working != "Not specified" or standby != "Not specified":
                config_note = f"Working: {working}; Standby: {standby}"

            standards = StandardsAndTesting(
                applicable_standards=[make_parameter(x, refs) for x in pump.applicable_standards if _clean(x) != "Not specified"],
                required_tests=[make_parameter(x, refs) for x in pump.required_tests if _clean(x) != "Not specified"],
                approved_makes=[make_parameter(x, _references_for(pump, chunk_map, "approved_makes")) for x in pump.approved_makes if _clean(x) != "Not specified"],
                test_certificate_number=make_parameter(
                    pump.test_certificate_number,
                    _references_for(pump, chunk_map, "test_certificate_number")
                ),
            )

            special = []

            # Preserve pump identity and reference-performance details that are
            # present in the extraction model but do not have dedicated PumpSpec
            # fields in the current schema. Keep each item separately labelled.
            additional_details = [
                ("Manufacturer", pump.manufacturer),
                ("Model", pump.model),
                ("BHP at duty point", pump.bhp_at_duty_point),
                ("Shut-off head", pump.shut_off_head),
                ("Column length", pump.column_length),
                ("Year of supply", pump.year_of_supply),
            ]
            for title, raw_value in additional_details:
                value = _clean(raw_value)
                if value != "Not specified":
                    special.append(SpecialRequirement(
                        requirement_title=title,
                        requirement_detail=value,
                        source_references=refs,
                        confidence="medium",
                        review_required=True,
                        review_reason=(
                            "Extracted from the source; verify the value and unit "
                            "against the original document."
                        ),
                    ))

            for remark in pump.special_requirements + pump.remarks:
                remark = _clean(remark)
                if remark != "Not specified":
                    special.append(SpecialRequirement(
                        requirement_title="Document remark / special requirement",
                        requirement_detail=remark,
                        source_references=refs,
                        confidence="medium",
                        review_required=True,
                        review_reason="Verify against the original document.",
                    ))

            # Normalize the LLM category to the exact values accepted by PumpSpec.
            raw_category = _clean(pump.pump_category)
            normalized_category = raw_category.strip().lower().replace(" ", "_").replace("-", "_")
            category_aliases = {
                "centrifugal": "centrifugal",
                "positive_displacement_dosing": "positive_displacement_dosing",
                "positive_displacement": "positive_displacement_dosing",
                "dosing": "positive_displacement_dosing",
                "submersible": "submersible",
                "vertical_turbine": "vertical_turbine",
                "other": "other",
                "not_specified": "Not specified",
            }
            normalized_category = category_aliases.get(normalized_category, "other")

            referenced_chunks = [
                chunk_map[cid] for cid in pump.source_chunk_ids if cid in chunk_map
            ]
            document_roles = {
                (chunk.metadata or {}).get("document_role", "unknown")
                for chunk in referenced_chunks
            }
            source_document_role = (
                "reference_only" if "reference_only" in document_roles else
                "amendment" if "amendment" in document_roles else
                "contractual_requirement" if "contractual_requirement" in document_roles else
                "supporting_information" if "supporting_information" in document_roles else
                "unknown"
            )
            status_refs = _references_for(pump, chunk_map, "operational_status")
            candidate = PumpSpec(
                pump_id=pump_id,
                pump_name=name,
                service_application=_clean(pump.service_application),
                pump_category=normalized_category,
                pump_subtype=_clean(pump.pump_subtype),
                equipment_tags=list(dict.fromkeys(pump.equipment_tags)),
                operational_status=(
                    _clean(pump.operational_status).lower()
                    if _clean(pump.operational_status).lower() in {
                        "operational", "standby", "under_maintenance",
                        "out_of_service", "damaged", "unknown"
                    } else "unknown"
                ),
                source_document_role=source_document_role,
                source_references=list({(r.filename, r.page_number, r.excerpt): r
                                        for r in (refs + status_refs)}.values()),
                quantity=PumpQuantity(
                    total_quantity=total_quantity,
                    working_count=working,
                    standby_count=standby,
                    configuration_note=config_note,
                    source_references=refs,
                    confidence="medium",
                    review_required=True,
                    review_reason="Verify pump quantity and working/standby split.",
                ),
                hydraulic_parameters=HydraulicParameters(**group_values["hydraulic_parameters"]),
                fluid_properties=FluidProperties(**group_values["fluid_properties"]),
                construction_and_materials=ConstructionAndMaterials(**group_values["construction_and_materials"]),
                motor_and_electrical=MotorAndElectrical(**group_values["motor_and_electrical"]),
                standards_and_testing=standards,
                special_and_unusual_requirements=special,
                overall_confidence="medium",
                review_required=True,
                review_reason="AI-extracted specifications require human verification.",
            )

            # Batch boundaries can split repeated mentions of one pump. Prefer
            # explicit tags/IDs, then use a normalized descriptive identity.
            identity = _pump_identity(candidate)
            existing_index = next(
                (i for i, old in enumerate(final.pumps)
                 if _pump_identity(old) == identity),
                None,
            )
            if existing_index is None:
                final.pumps.append(candidate)
            else:
                old = final.pumps[existing_index]
                merged_data = _merge_values(
                    old.model_dump(), candidate.model_dump()
                )
                # Preserve the first stable ID after consolidation.
                merged_data["pump_id"] = old.pump_id
                final.pumps[existing_index] = PumpSpec.model_validate(merged_data)

    # De-duplicate excluded equipment labels without losing their first occurrence.
    unique_excluded = []
    seen_excluded = set()
    for equipment in final.non_pump_equipment_excluded:
        key = equipment.item_name.strip().lower()
        if key not in seen_excluded:
            unique_excluded.append(equipment)
            seen_excluded.add(key)
    final.non_pump_equipment_excluded = unique_excluded
    return final
