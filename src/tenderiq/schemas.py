"""Pydantic v2 data schemas for TenderIQ output.

Defines the exact structure for:
- Processing summary (files succeeded, failed, and pages requiring review)
- Pump technical requirements (with original, normalized, and effective values)
- Non-pump equipment exclusions
- Non-technical bidding conditions (critical vs routine)
- Corrigendum audit history (never silently overwriting original values)
- Conflicts, engineering review flags, and OCR uncertainty markers

All missing values are explicitly represented as "Not specified".
"""

from datetime import datetime, timezone
from typing import Any, Literal, Union

from pydantic import BaseModel, Field, model_validator

from tenderiq.config import NOT_SPECIFIED

# Reusable type aliases for clarity and strict validation.
NotSpecifiedLiteral = Literal["Not specified"]
ScalarValue = Union[float, int, str]
ConfidenceLevel = Literal["high", "medium", "low"]


# ---------------------------------------------------------------------------
# 1. Source Traceability & Grounding
# ---------------------------------------------------------------------------


class SourceReference(BaseModel):
    """Exact location in the tender pack where a fact or value was found."""

    filename: str = Field(..., min_length=1, description="Original uploaded filename.")
    page_number: Union[int, NotSpecifiedLiteral] = Field(
        default=NOT_SPECIFIED,
        description="1-based PDF page number, or 'Not specified' for non-PDF files.",
    )
    excel_sheet: str = Field(
        default=NOT_SPECIFIED,
        description="Excel worksheet name, or 'Not specified' if not an Excel file.",
    )
    row_or_cell: str = Field(
        default=NOT_SPECIFIED,
        description="Excel row/cell reference (e.g., 'Row 12, Col D') when available.",
    )
    clause: str = Field(
        default=NOT_SPECIFIED,
        description="Clause, section, or item number (e.g., 'Clause 6.7.2') when available.",
    )
    excerpt: str = Field(
        default=NOT_SPECIFIED,
        description="Short verbatim text snippet supporting the extracted requirement.",
    )
    grounding_verified: bool = Field(
        default=False,
        description="True when parameter, value, unit, identity, and context match source text.",
    )
    grounding_note: str = Field(
        default=NOT_SPECIFIED,
        description="Details from the grounding check (e.g., matched or mismatch reason).",
    )


# ---------------------------------------------------------------------------
# 2. Corrigendum History & Conflict Structures
# ---------------------------------------------------------------------------


class AmendmentRecord(BaseModel):
    """Records a single corrigendum change while preserving original and effective values."""

    corrigendum_file: str = Field(..., min_length=1)
    issue_date: str = Field(default=NOT_SPECIFIED)
    clause_or_reference: str = Field(default=NOT_SPECIFIED)

    original_value: ScalarValue = Field(default=NOT_SPECIFIED)
    original_unit: str = Field(default=NOT_SPECIFIED)

    amended_value: ScalarValue
    amended_unit: str = Field(default=NOT_SPECIFIED)

    normalized_value: ScalarValue = Field(default=NOT_SPECIFIED)
    normalized_unit: str = Field(default=NOT_SPECIFIED)

    effective_value: ScalarValue
    effective_unit: str = Field(default=NOT_SPECIFIED)

    source_references: list[SourceReference] = Field(default_factory=list)


class ConflictingReading(BaseModel):
    """One side of an unresolved contradiction found across tender documents."""

    value: ScalarValue
    unit: str = Field(default=NOT_SPECIFIED)
    normalized_value: ScalarValue = Field(default=NOT_SPECIFIED)
    normalized_unit: str = Field(default=NOT_SPECIFIED)
    source_references: list[SourceReference] = Field(default_factory=list)


class ParameterRecord(BaseModel):
    """Standard container for every extracted pump parameter or numeric condition value.

    Preserves original values/units, normalized values/units for software & database
    analytics, effective values after corrigenda, source citations, and review flags.
    """

    status: Literal["stated", "amended_by_corrigendum", "conflicting", "Not specified"] = Field(
        default=NOT_SPECIFIED
    )
    original_value: ScalarValue = Field(default=NOT_SPECIFIED)
    original_unit: str = Field(default=NOT_SPECIFIED)

    normalized_value: ScalarValue = Field(default=NOT_SPECIFIED)
    normalized_unit: str = Field(default=NOT_SPECIFIED)

    effective_value: ScalarValue = Field(default=NOT_SPECIFIED)
    effective_unit: str = Field(default=NOT_SPECIFIED)

    raw_text: str = Field(default=NOT_SPECIFIED)

    amendment_history: list[AmendmentRecord] = Field(default_factory=list)
    conflicting_alternatives: list[ConflictingReading] = Field(default_factory=list)
    source_references: list[SourceReference] = Field(default_factory=list)

    confidence: ConfidenceLevel = Field(default="low")
    review_required: bool = Field(default=False)
    review_reason: str = Field(default=NOT_SPECIFIED)

    @model_validator(mode="after")
    def _enforce_consistency(self) -> "ParameterRecord":
        """Ensure missing, conflicting, and ungrounded states behave safely."""
        # If stated cleanly without an explicit effective_value, mirror original_value.
        if (
            self.status == "stated"
            and self.effective_value == NOT_SPECIFIED
            and self.original_value != NOT_SPECIFIED
        ):
            self.effective_value = self.original_value
            if self.effective_unit == NOT_SPECIFIED:
                self.effective_unit = self.original_unit

        # Conflicting values must always be flagged for human review.
        if self.status == "conflicting":
            self.review_required = True
            self.confidence = "low"
            if self.review_reason == NOT_SPECIFIED:
                self.review_reason = "Conflicting values found across tender documents."

        # Any stated or amended value without a source reference requires review.
        if self.status in ("stated", "amended_by_corrigendum") and not self.source_references:
            self.review_required = True
            if self.review_reason == NOT_SPECIFIED:
                self.review_reason = "Missing source reference for extracted value."

        # Amended status should carry amendment history.
        if self.status == "amended_by_corrigendum" and not self.amendment_history:
            self.review_required = True
            if self.review_reason == NOT_SPECIFIED:
                self.review_reason = "Marked as amended, but amendment history is empty."

        return self


def not_specified_param() -> ParameterRecord:
    """Factory helper returning a clean 'Not specified' ParameterRecord."""
    return ParameterRecord(status=NOT_SPECIFIED, confidence="high", review_required=False)


# ---------------------------------------------------------------------------
# 3. Part A: Pump Technical Specifications
# ---------------------------------------------------------------------------


class PumpQuantity(BaseModel):
    """Total pump count plus working/standby breakdown when stated."""

    total_quantity: ParameterRecord = Field(default_factory=not_specified_param)
    working_count: Union[int, NotSpecifiedLiteral] = Field(default=NOT_SPECIFIED)
    standby_count: Union[int, NotSpecifiedLiteral] = Field(default=NOT_SPECIFIED)
    configuration_note: str = Field(default=NOT_SPECIFIED)
    source_references: list[SourceReference] = Field(default_factory=list)
    confidence: ConfidenceLevel = Field(default="low")
    review_required: bool = Field(default=False)
    review_reason: str = Field(default=NOT_SPECIFIED)


class HydraulicParameters(BaseModel):
    """Core hydraulic duty-point parameters needed for pump selection."""

    rated_flow: ParameterRecord = Field(default_factory=not_specified_param)
    min_flow: ParameterRecord = Field(default_factory=not_specified_param)
    max_flow: ParameterRecord = Field(default_factory=not_specified_param)
    total_dynamic_head: ParameterRecord = Field(default_factory=not_specified_param)
    static_head: ParameterRecord = Field(default_factory=not_specified_param)
    discharge_pressure: ParameterRecord = Field(default_factory=not_specified_param)
    suction_condition_or_lift: ParameterRecord = Field(default_factory=not_specified_param)
    npsha: ParameterRecord = Field(default_factory=not_specified_param)
    npshr_max: ParameterRecord = Field(default_factory=not_specified_param)
    operating_speed_rpm: ParameterRecord = Field(default_factory=not_specified_param)
    min_efficiency_pct: ParameterRecord = Field(default_factory=not_specified_param)
    turndown_ratio: ParameterRecord = Field(default_factory=not_specified_param)


class FluidProperties(BaseModel):
    """Pumped liquid properties affecting power, cavitation, and corrosion resistance."""

    liquid_name: ParameterRecord = Field(default_factory=not_specified_param)
    temperature_min: ParameterRecord = Field(default_factory=not_specified_param)
    temperature_normal: ParameterRecord = Field(default_factory=not_specified_param)
    temperature_max: ParameterRecord = Field(default_factory=not_specified_param)
    specific_gravity: ParameterRecord = Field(default_factory=not_specified_param)
    viscosity: ParameterRecord = Field(default_factory=not_specified_param)
    ph: ParameterRecord = Field(default_factory=not_specified_param)
    solids_concentration: ParameterRecord = Field(default_factory=not_specified_param)
    max_particle_size: ParameterRecord = Field(default_factory=not_specified_param)
    chemical_characteristics: ParameterRecord = Field(default_factory=not_specified_param)


class ConstructionAndMaterials(BaseModel):
    """Mechanical metallurgy, sealing, nozzle sizing, and mounting specifications."""

    casing_material: ParameterRecord = Field(default_factory=not_specified_param)
    impeller_or_wetted_material: ParameterRecord = Field(default_factory=not_specified_param)
    shaft_material: ParameterRecord = Field(default_factory=not_specified_param)
    wear_ring_or_trim_material: ParameterRecord = Field(default_factory=not_specified_param)
    shaft_seal_type: ParameterRecord = Field(default_factory=not_specified_param)
    suction_nozzle_size: ParameterRecord = Field(default_factory=not_specified_param)
    discharge_nozzle_size: ParameterRecord = Field(default_factory=not_specified_param)
    flange_standard: ParameterRecord = Field(default_factory=not_specified_param)
    mounting_type: ParameterRecord = Field(default_factory=not_specified_param)
    column_diameter: ParameterRecord = Field(default_factory=not_specified_param)
    shaft_diameter: ParameterRecord = Field(default_factory=not_specified_param)


class MotorAndElectrical(BaseModel):
    """Prime mover (motor) power, electrical supply, protection, and drive control."""

    motor_power: ParameterRecord = Field(default_factory=not_specified_param)
    voltage: ParameterRecord = Field(default_factory=not_specified_param)
    frequency: ParameterRecord = Field(default_factory=not_specified_param)
    phases: ParameterRecord = Field(default_factory=not_specified_param)
    enclosure_ip_rating: ParameterRecord = Field(default_factory=not_specified_param)
    efficiency_class: ParameterRecord = Field(default_factory=not_specified_param)
    hazardous_area_classification: ParameterRecord = Field(default_factory=not_specified_param)
    starter_or_vfd_requirement: ParameterRecord = Field(default_factory=not_specified_param)


class StandardsAndTesting(BaseModel):
    """Design codes, inspection/witness tests, and approved vendor lists with sources."""

    applicable_standards: list[ParameterRecord] = Field(default_factory=list)
    required_tests: list[ParameterRecord] = Field(default_factory=list)
    approved_makes: list[ParameterRecord] = Field(default_factory=list)
    test_certificate_number: ParameterRecord = Field(default_factory=not_specified_param)


class SpecialRequirement(BaseModel):
    """Unusual or tender-specific pump requirement not covered by standard fields."""

    requirement_title: str = Field(..., min_length=1)
    requirement_detail: str = Field(..., min_length=1)
    source_references: list[SourceReference] = Field(default_factory=list)
    confidence: ConfidenceLevel = Field(default="medium")
    review_required: bool = Field(default=False)
    review_reason: str = Field(default=NOT_SPECIFIED)


PumpCategory = Literal[
    "centrifugal",
    "positive_displacement_dosing",
    "submersible",
    "vertical_turbine",
    "other",
    "Not specified",
]


class PumpSpec(BaseModel):
    """Complete technical specification for a single pump type/tag in the tender."""

    pump_id: str = Field(..., min_length=1, description="Unique ID such as PUMP-01.")
    pump_name: str = Field(..., min_length=1)
    service_application: str = Field(default=NOT_SPECIFIED)
    pump_category: PumpCategory = Field(default=NOT_SPECIFIED)
    pump_subtype: str = Field(default=NOT_SPECIFIED)
    equipment_tags: list[str] = Field(default_factory=list)
    operational_status: Literal[
        "operational", "standby", "under_maintenance",
        "out_of_service", "damaged", "unknown"
    ] = Field(default="unknown")
    source_document_role: Literal[
        "contractual_requirement", "reference_only", "amendment",
        "supporting_information", "unknown"
    ] = Field(default="unknown")
    source_references: list[SourceReference] = Field(default_factory=list)

    quantity: PumpQuantity = Field(default_factory=PumpQuantity)
    hydraulic_parameters: HydraulicParameters = Field(default_factory=HydraulicParameters)
    fluid_properties: FluidProperties = Field(default_factory=FluidProperties)
    construction_and_materials: ConstructionAndMaterials = Field(
        default_factory=ConstructionAndMaterials
    )
    motor_and_electrical: MotorAndElectrical = Field(default_factory=MotorAndElectrical)
    standards_and_testing: StandardsAndTesting = Field(default_factory=StandardsAndTesting)
    special_and_unusual_requirements: list[SpecialRequirement] = Field(default_factory=list)

    missing_critical_parameters: list[str] = Field(default_factory=list)
    overall_confidence: ConfidenceLevel = Field(default="medium")
    review_required: bool = Field(default=False)
    review_reason: str = Field(default=NOT_SPECIFIED)


class NonPumpEquipmentItem(BaseModel):
    """Non-pump items (valves, cranes, panels, etc.) kept separate from pumps."""

    item_name: str = Field(..., min_length=1)
    equipment_type: Literal[
        "valve",
        "crane",
        "electrical_panel",
        "piping",
        "instrumentation",
        "civil",
        "other",
    ] = Field(default="other")
    reason: str = Field(default="Excluded from pump specifications per manufacturer scope.")
    source_references: list[SourceReference] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 4. Part B: Non-Technical Bidding Conditions
# ---------------------------------------------------------------------------

ConditionCategory = Literal[
    "eligibility_qualification",
    "documents_to_submit",
    "deadlines",
    "deposits_and_fees",
    "penalties_and_ld",
    "payment_and_contract",
    "site_and_delivery",
    "warranty_and_maintenance",
    "other_business_critical",
]


class TenderCondition(BaseModel):
    """Single commercial, legal, or procedural condition extracted from the tender."""

    condition_id: str = Field(..., min_length=1)
    category: ConditionCategory
    importance: Literal["critical", "routine"]
    importance_reason: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)

    original_statement: str = Field(..., min_length=1)
    effective_statement: str = Field(..., min_length=1)
    key_value: ParameterRecord = Field(default_factory=not_specified_param)

    status: Literal["active", "amended_by_corrigendum", "conflicting", "Not specified"] = Field(
        default="active"
    )
    amendment_history: list[AmendmentRecord] = Field(default_factory=list)
    source_references: list[SourceReference] = Field(default_factory=list)

    confidence: ConfidenceLevel = Field(default="medium")
    review_required: bool = Field(default=False)
    review_reason: str = Field(default=NOT_SPECIFIED)

    @model_validator(mode="after")
    def _enforce_condition_traceability(self) -> "TenderCondition":
        """Require human review whenever a condition is conflicting or lacks sources."""
        if self.status == "conflicting":
            self.review_required = True
            self.confidence = "low"
            if self.review_reason == NOT_SPECIFIED:
                self.review_reason = "Conflicting condition wording across documents."

        if not self.source_references:
            self.review_required = True
            if self.review_reason == NOT_SPECIFIED:
                self.review_reason = "Missing source reference for tender condition."

        if self.status == "amended_by_corrigendum" and not self.amendment_history:
            self.review_required = True
            if self.review_reason == NOT_SPECIFIED:
                self.review_reason = "Marked as amended, but amendment history is empty."

        return self


# ---------------------------------------------------------------------------
# 5. Corrigendum Log, Flags, File Tracking & Processing Summary
# ---------------------------------------------------------------------------


class CorrigendumLogEntry(BaseModel):
    """Top-level chronological log of every corrigendum amendment."""

    corrigendum_file: str = Field(..., min_length=1)
    issue_date: str = Field(default=NOT_SPECIFIED)
    target_reference: str = Field(default=NOT_SPECIFIED)
    target_entity_id: str = Field(default="global")
    change_summary: str = Field(..., min_length=1)

    original_value: ScalarValue = Field(default=NOT_SPECIFIED)
    original_unit: str = Field(default=NOT_SPECIFIED)
    amended_value: ScalarValue
    amended_unit: str = Field(default=NOT_SPECIFIED)
    normalized_value: ScalarValue = Field(default=NOT_SPECIFIED)
    normalized_unit: str = Field(default=NOT_SPECIFIED)
    effective_value: ScalarValue
    effective_unit: str = Field(default=NOT_SPECIFIED)

    source_references: list[SourceReference] = Field(default_factory=list)
    confidence: ConfidenceLevel = Field(default="medium")
    review_required: bool = Field(default=False)
    review_reason: str = Field(default=NOT_SPECIFIED)


ValidationFlagType = Literal[
    "value_conflict",
    "missing_critical",
    "unrealistic_value",
    "npsha_margin_review",
    "unresolved_reference",
    "hidden_sheet_detected",
    "draft_sheet_detected",
    "ocr_uncertainty",
    "drawing_unverified",
    "grounding_mismatch",
]


class ValidationFlag(BaseModel):
    """Alert surfaced to the Sales Engineer for risks, gaps, or conflicts."""

    flag_id: str = Field(..., min_length=1)
    flag_type: ValidationFlagType
    severity: Literal["high", "medium", "low"]
    affected_id: str = Field(default="global")
    description: str = Field(..., min_length=1)
    conflicting_readings: list[ConflictingReading] = Field(default_factory=list)
    source_references: list[SourceReference] = Field(default_factory=list)
    review_required: bool = Field(default=True)


class FileProcessInfo(BaseModel):
    """Per-file ingestion record including hidden sheets and OCR review pages."""

    filename: str = Field(..., min_length=1)
    detected_type: Literal["pdf_digital", "pdf_scanned", "pdf_mixed", "excel", "image", "unknown"]
    detected_role: Literal[
        "main_nit",
        "corrigendum",
        "boq",
        "site_data",
        "fluid_report",
        "drawing",
        "existing_equipment",
        "other",
    ] = Field(default="other")
    status: Literal["success", "partial", "failed"] = Field(default="success")
    pages_or_sheets: int = Field(default=0, ge=0)
    hidden_sheets_found: list[str] = Field(default_factory=list)
    pages_requiring_review: list[int] = Field(default_factory=list)
    extraction_methods: list[str] = Field(default_factory=list)
    ocr_average_confidence: Union[float, NotSpecifiedLiteral] = Field(default=NOT_SPECIFIED)
    warnings: list[str] = Field(default_factory=list)
    error_message: str = Field(default=NOT_SPECIFIED)


class ReviewLocation(BaseModel):
    """Points to a specific page, sheet, or drawing needing human verification."""

    filename: str
    page_or_sheet: str
    reason: str


class FailedFileDetail(BaseModel):
    """Records why a specific file failed during ingestion or extraction."""

    filename: str
    error_message: str


class ProcessingSummary(BaseModel):
    """High-level run status required for transparency and auditability."""

    total_files: int = Field(default=0, ge=0)
    successfully_processed_files: int = Field(default=0, ge=0)
    partially_processed_files: int = Field(default=0, ge=0)
    failed_files: int = Field(default=0, ge=0)
    failed_file_details: list[FailedFileDetail] = Field(default_factory=list)
    pages_requiring_review: list[ReviewLocation] = Field(default_factory=list)
    hidden_sheets_inspected: list[ReviewLocation] = Field(default_factory=list)
    ocr_uncertainty_present: bool = Field(default=False)


class TenderMetadata(BaseModel):
    """General metadata identifying the tender pack and extraction run."""

    tender_id: str = Field(default=NOT_SPECIFIED)
    tender_title: str = Field(default=NOT_SPECIFIED)
    issuing_authority: str = Field(default=NOT_SPECIFIED)
    project_location: str = Field(default=NOT_SPECIFIED)
    processed_at_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    vision_llm_used: bool = Field(default=False)
    files_processed: list[FileProcessInfo] = Field(default_factory=list)


class TenderExtractionResult(BaseModel):
    """Top-level JSON output contract produced by TenderIQ."""

    schema_version: str = Field(default="2.0.0")
    tender_metadata: TenderMetadata = Field(default_factory=TenderMetadata)
    processing_summary: ProcessingSummary = Field(default_factory=ProcessingSummary)
    pumps: list[PumpSpec] = Field(default_factory=list)
    non_pump_equipment_excluded: list[NonPumpEquipmentItem] = Field(default_factory=list)
    non_technical_conditions: list[TenderCondition] = Field(default_factory=list)
    corrigendum_log: list[CorrigendumLogEntry] = Field(default_factory=list)
    conflicts_and_flags: list[ValidationFlag] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 6. Unified Ingestion Output Models (Step 2)
# ---------------------------------------------------------------------------

FileTypeLiteral = Literal["pdf_digital", "pdf_scanned", "pdf_mixed", "excel", "image", "unknown"]

ExtractionMethodLiteral = Literal[
    "digital_text",
    "table_parser",
    "digital_text+table_parser",
    "ocr",
    "vision_llm",
    "ocr+vision_llm",
    "excel_parser",
]



class DocumentChunk(BaseModel):
    """Unified extracted unit (one PDF page, Excel sheet, or image file)."""

    chunk_id: str = Field(..., min_length=1)
    filename: str = Field(..., min_length=1)
    file_type: FileTypeLiteral
    page_number: Union[int, NotSpecifiedLiteral] = Field(default=NOT_SPECIFIED)
    excel_sheet: str = Field(default=NOT_SPECIFIED)
    row_or_cell: str = Field(default=NOT_SPECIFIED)

    text: str = Field(default="")
    tables: list[list[list[str]]] = Field(default_factory=list)

    extraction_method: ExtractionMethodLiteral
    confidence: ConfidenceLevel = Field(default="high")
    ocr_confidence: Union[float, NotSpecifiedLiteral] = Field(default=NOT_SPECIFIED)
    review_required: bool = Field(default=False)
    review_reason: str = Field(default=NOT_SPECIFIED)

    is_hidden_sheet: bool = Field(default=False)
    is_draft_sheet: bool = Field(default=False)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_source_reference(
        self,
        clause: str = NOT_SPECIFIED,
        excerpt: str = NOT_SPECIFIED,
    ) -> SourceReference:
        """Build a source reference with an excerpt from the document."""

        if excerpt == NOT_SPECIFIED and self.text:
            excerpt = self.text[:500]

        return SourceReference(
            filename=self.filename,
            page_number=self.page_number,
            excel_sheet=self.excel_sheet,
            row_or_cell=self.row_or_cell,
            clause=clause,
            excerpt=excerpt,
            grounding_verified=False,
            grounding_note="Source chunk attached. Human verification required.",
        )


class PackIngestionResult(BaseModel):
    """Aggregated output returned by the ingestion layer for a complete tender pack."""

    chunks: list[DocumentChunk] = Field(default_factory=list)
    files_processed: list[FileProcessInfo] = Field(default_factory=list)
    processing_summary: ProcessingSummary = Field(default_factory=ProcessingSummary)
    flags: list[ValidationFlag] = Field(default_factory=list)
    vision_llm_used: bool = Field(default=False)
