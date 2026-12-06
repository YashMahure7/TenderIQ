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

- **Language:** Python
- **User interface:** Streamlit
- **Data validation and schemas:** Pydantic
- **Document processing:** PyMuPDF, pdfplumber, pandas, openpyxl
- **OCR:** RapidOCR and ONNX Runtime
- **LLM integrations:** Gemini, Groq, OpenAI-compatible APIs, and Ollama (depending on configuration)
- **Reports:** JSON and Excel
- **Testing:** pytest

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
- An LLM provider configured for extraction:
  - A local Ollama installation and a compatible model, or
  - An API key for a supported cloud provider.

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

Open `.env` and configure the provider, model, and API key as required by your chosen provider. For example, for Gemini:

```env
LLM_PROVIDER=gemini
LLM_MODEL=your-supported-gemini-model
LLM_API_KEY=your_api_key
```

For local Ollama, configure `LLM_PROVIDER=ollama`, set `LLM_MODEL` to a model already installed locally, and ensure the Ollama service is running.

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

The application supports multiple LLM provider options in its configuration. The selected provider and model must be compatible with the installed client and your local/API setup.

## Limitations and Review Notes

- Extraction quality depends on document quality, OCR output, model availability, and the clarity of tender language.
- Drawings, tables, low-quality scans, and cross-document references may need manual verification.
- A provider may be temporarily unavailable or rate-limited.
- Missing values should be treated as not specified rather than assumed.
- Always verify extracted technical values, units, quantities, amendments, and contractual dates against the source documents before using the report.

## Confidentiality

Do not upload confidential tender packs, challenge PDFs, API keys, `.env` files, or customer documents to a public repository unless you have explicit permission. The sample tender input folder and challenge document are intentionally excluded from this repository package.

## Author

**TenderIQ – Tender Requirements Extraction Project**
