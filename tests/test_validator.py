from tenderiq.schemas import (
    TenderExtractionResult,
    PumpSpec,
)
from tenderiq.validation.validator import validate_extraction


def test_missing_pump_details_are_flagged():
    result = TenderExtractionResult(
        pumps=[
            PumpSpec(
                pump_id="PUMP-01",
                pump_name="Clear Water Pump",
            )
        ]
    )

    flags = validate_extraction(result)

    assert len(flags) == 4
    assert all(flag.flag_type == "missing_critical" for flag in flags)


def test_empty_result_has_no_flags():
    result = TenderExtractionResult()

    flags = validate_extraction(result)

    assert flags == []