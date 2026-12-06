# TenderIQ – Tender Requirements Extraction System

TenderIQ is an AI-assisted application that analyses tender document packs and extracts pump-related technical requirements and important business conditions into structured reports.

## Features

- Upload multiple tender documents through a Streamlit interface.
- Supports PDF, Excel (`.xlsx`), and image (`.png`, `.jpg`, `.jpeg`) inputs.
- Reads digital PDFs and uses local OCR for scanned documents and images.
- Uses an LLM provider to extract structured information from tender content.
- Extracts pump specifications and special requirements.
- Extracts non-technical/business conditions such as deadlines, deposits, eligibility, penalties, and contract terms.
- Maintains source references and surfaces missing information or validation warnings.
- Supports corrigendum-related extraction utilities.
- Exports analysis results as JSON and Excel workbooks.

> **Important:** AI/OCR extraction results should be checked against the original tender documents, especially scanned pages, drawings, handwritten annotations, and conflicting clauses. TenderIQ is an assistance tool, not a substitute for engineering or commercial review.

## Technology Stack

The final project uses the following technologies:

- **Programming language:** Python
- **Frontend / application interface:** Streamlit
- **LLM integration:** Google Gemini API using the `google-genai` Python SDK
- **Structured data models and validation:** Pydantic v2 and pydantic-settings
- **PDF processing:** PyMuPDF (`pymupdf`) and pdfplumber
- **Excel processing and report generation:** pandas, openpyxl, and XlsxWriter
- **Image handling and OCR:** Pillow, OpenCV, RapidOCR, and ONNX Runtime
- **Configuration and secrets:** python-dotenv
- **Testing:** pytest
- **Output formats:** JSON and Excel (`.xlsx`)

The repository also contains provider adapter code for other LLM backends, but Gemini is the cloud LLM configured in the supplied `.env.example`. This README lists the technologies used by the final project rather than every provider option mentioned in the implementation or challenge description.

## Project Structure

```text
TenderIQ/
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── run_pump_demo.py
├── src/
│   └── tenderiq/
│       ├── config.py
│       ├── schemas.py
│       ├── pipeline.py
│       ├── ingestion/
│       ├── llm/
│       ├── extraction/
│       ├── validation/
│       └── export/
└── tests/
```

## Prerequisites

- Python 3.10 or later (Python 3.13 was used during development).
- Git (optional, for version control).
- A Google Gemini API key for LLM-based extraction.

Some OCR and document-processing dependencies may take a few minutes to install.

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/TenderIQ.git
cd TenderIQ
```

Replace `YOUR_USERNAME` with the GitHub account that hosts the repository.

### 2. Create and activate a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure the LLM

Create a local `.env` file by copying `.env.example`.

**Windows PowerShell:**

```powershell
Copy-Item .env.example .env
```

**macOS / Linux:**

```bash
cp .env.example .env
```

Open `.env` and add your Google Gemini API key. The supplied `.env.example` is configured for Gemini:

```env
LLM_PROVIDER=gemini
LLM_MODEL=gemini-3.5-flash-lite
LLM_API_KEY=your_gemini_api_key
```

Use a Gemini model available to your API account if the example model is unavailable. Keep your real API key only in the local `.env` file; never commit it.

**Never commit `.env` or publish API keys.** The repository's `.gitignore` excludes local secrets and confidential tender inputs.

## Run the Application

From the project root:

```bash
python -m streamlit run app.py
```

Streamlit will display a local URL, normally:

```text
http://localhost:8501
```

Open the URL in your browser, upload the tender files, and select **Analyse Tender Pack**. Review the extracted information and download the generated JSON and Excel reports.

## Run Tests

From the project root:

**Windows PowerShell:**

```powershell
$env:PYTHONPATH = "src"
python -m pytest -q
```

**macOS / Linux:**

```bash
PYTHONPATH=src python -m pytest -q
```

## Configuration

The main configuration is managed in `src/tenderiq/config.py`. Environment variables are loaded from `.env`. `.env.example` provides the available configuration keys and example defaults.

The final `.env.example` selects Google Gemini. The LLM client contains adapters for additional providers, but they are optional and are not listed as part of the primary final-project technology stack above.

## Limitations and Review Notes

- Extraction quality depends on document quality, OCR output, model availability, and the clarity of tender language.
- Drawings, tables, low-quality scans, and cross-document references may need manual verification.
- A provider may be temporarily unavailable or rate-limited.
- Missing values should be treated as not specified rather than assumed.
- Always verify extracted technical values, units, quantities, amendments, and contractual dates against the source documents before using the report.

## Confidentiality

Do not upload confidential tender packs, challenge PDFs, API keys, `.env` files, or customer documents to a public repository unless you have explicit permission. The sample tender input folder and challenge document are intentionally excluded from this repository package.

## Author

**Yash Mahure**
