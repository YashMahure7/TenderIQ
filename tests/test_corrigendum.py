
from tenderiq.schemas import ParameterRecord, SourceReference

from tenderiq.extraction.corrigendum import (
    apply_parameter_amendment,
)


def test_amendment_preserves_original_value():

    original = ParameterRecord(
        status="stated",
        original_value=100,
        original_unit="m3/hr",
        effective_value=100,
        effective_unit="m3/hr",
        source_references=[
            SourceReference(
                filename="original_tender.pdf",
                page_number=5,
            )
        ],
    )

    amendment_source = SourceReference(
        filename="corrigendum_01.pdf",
        page_number=2,
        excerpt="Revised flow shall be 120 m3/hr.",
    )

    updated, log = apply_parameter_amendment(
        parameter=original,
        amended_value=120,
        amended_unit="m3/hr",
        corrigendum_file="corrigendum_01.pdf",
        target_reference="Clause 5.1",
        source_reference=amendment_source,
    )

    assert updated.original_value == 100
    assert updated.effective_value == 120
    assert updated.status == "amended_by_corrigendum"
    assert len(updated.amendment_history) == 1
    assert log.amended_value == 120


def test_missing_original_value():

    original = ParameterRecord()

    source = SourceReference(
        filename="corrigendum_01.pdf",
        page_number=2,
    )

    try:
        apply_parameter_amendment(
            parameter=original,
            amended_value=120,
            corrigendum_file="corrigendum_01.pdf",
            target_reference="Clause 5.1",
            source_reference=source,
        )
    except ValueError:
        return

    assert False, "Expected ValueError for missing original value"
