
from tenderiq.schemas import DocumentChunk, PackIngestionResult
from tenderiq.extraction.pump_extractor import extract_pumps

# Synthetic tender text for testing
sample_text = """
TENDER: Water Supply Project

1. Pump P-101: Clear water transfer pump.
Quantity: 2 units.
Required flow: 100 m3/hr.
Required head: 45 metres.
Motor power: 30 kW.
Material: Cast iron casing.

2. Pump P-102: Raw water pump.
Quantity: 1 unit.
Required flow: 60 m3/hr.
Required head: 35 metres.
Motor power: 15 kW.

3. Valve V-101: Butterfly valve, quantity 4.
This is not a pump.
"""

# Create a document chunk
chunk = DocumentChunk(
    chunk_id="DEMO-01",
    filename="synthetic_tender.pdf",
    file_type="pdf_digital",
    page_number=1,
    text=sample_text,
    extraction_method="digital_text",
)

# Create the ingestion result
ingestion = PackIngestionResult(chunks=[chunk])

# Extract information using the real LLM
result = extract_pumps(ingestion)

# Display the result
print("\n===== PUMP EXTRACTION RESULT =====")
print(result.model_dump_json(indent=2))
