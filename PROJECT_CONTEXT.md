# TenderIQ - Project Context

## Project
Build an intelligent Tender Requirement Extraction System for Analyzer Tensor Technologies' Round 1 Fresher Programming Challenge.

## Official requirements
Build an application for a pump manufacturer's Sales Engineer.

Input: Complete tender packs, typically 5-15 files:
- Digital PDFs
- Scanned PDFs
- Excel (.xlsx)
- Images (.png, .jpg)

Output Part A - Technical requirements of EVERY pump:
- Identify each pump separately.
- Extract quantity.
- Research and capture relevant pump-selection parameters.
- Preserve correct numerical values and units.
- Capture special and unusual requirements.
- Do not mix valves, cranes, electrical panels or other equipment with pumps.

Output Part B - Non-technical requirements:
- Eligibility and qualification
- Documents to submit
- Deadlines
- Deposits and fees
- Penalties
- Payment and contract terms
- Site and delivery conditions
- Other business-important conditions
- Classify critical versus routine conditions.

## Mandatory rules
1. Extract only information supported by the tender.
2. Never guess missing values. Explicitly mark information as not stated.
3. Handle references across files, annexures and clauses.
4. Handle corrigendums and conflicting information.
5. Flag missing, inconsistent and unrealistic values.
6. Work on unseen tender packs, not just the sample.
7. Output must be structured, consistent and suitable for future database storage.
8. Interface must be simple for a non-technical Sales Engineer.
9. Keep challenge files and documents confidential.
10. The candidate must understand and explain all code.

## Proposed technologies (subject to actual implementation needs)
- Python
- PyMuPDF / pdfplumber
- Pandas / openpyxl
- OpenCV / Tesseract OCR
- LLM API
- Pydantic
- Streamlit
- JSON
- Git/GitHub

The challenge allows any programming language and does not mandate a particular LLM provider. Select an API that can be used within the no-spending constraint where possible. Never invent API availability.

## Development approach
1. Inspect project files and sample pack locally.
2. Research pump-selection parameters.
3. Design a robust JSON schema.
4. Implement multi-format extraction.
5. Implement OCR.
6. Integrate the LLM API.
7. Extract pump-wise requirements.
8. Extract non-technical bidding conditions.
9. Implement source references and validation.
10. Handle corrigendums and conflicts.
11. Build the Streamlit UI.
12. Test and document the application.

## Important working instructions
- First inspect and explain the project plan.
- Do not generate the entire application in one step.
- Implement one module at a time.
- Explain important code in beginner-friendly language.
- Run tests after each module.
- Do not hardcode sample filenames, values, page numbers or prompts to the sample tender.
- Do not silently discard information.
- Do not fabricate test results.
- Never commit confidential tender documents, API keys or .env files.
- Ask before making major architectural changes.
- Keep a README with setup, execution and usage instructions.

The goal is a reliable, general-purpose tender extraction application, not merely a PDF chatbot.