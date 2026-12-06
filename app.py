
"""TenderIQ - Intelligent Tender Analysis Dashboard."""

import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

# Make the src folder available to Python.
PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

from tenderiq.pipeline import process_tender_pack
from tenderiq.export.exporters import export_json, export_excel
from tenderiq.config import get_config


st.set_page_config(
    page_title="TenderIQ",
    page_icon="📑",
    layout="wide",
)

st.title("📑 TenderIQ")
st.subheader("Tender Requirements Extraction System")
st.write(
    "Upload tender documents to extract pump specifications, "
    "business conditions, amendments and validation warnings."
)

st.info(
    "Supported formats: PDF, XLSX, PNG and JPG. "
    "For a complete tender pack, upload 5–15 documents."
)

uploaded_files = st.file_uploader(
    "Upload tender documents",
    type=["pdf", "xlsx", "png", "jpg", "jpeg"],
    accept_multiple_files=True,
)

if uploaded_files:
    st.write(f"**Files selected:** {len(uploaded_files)}")

    for file in uploaded_files:
        st.write(f"📄 {file.name} ({file.size / 1024:.1f} KB)")

    if len(uploaded_files) > 15:
        st.error("Please upload no more than 15 files.")

    elif st.button("🚀 Analyse Tender Pack", type="primary"):

        config = get_config()
        provider_label = config.llm_provider.upper()
        model_label = config.llm_model
        with st.spinner(
            f"Processing documents with TenderIQ ({provider_label}: {model_label})..."
        ):
            try:
                with tempfile.TemporaryDirectory() as temp_dir:
                    temp_dir = Path(temp_dir)
                    file_paths = []

                    # Save uploaded files temporarily for ingestion.
                    for index, uploaded_file in enumerate(uploaded_files):
                        safe_name = Path(uploaded_file.name).name
                        file_path = temp_dir / f"{index}_{safe_name}"

                        file_path.write_bytes(uploaded_file.getvalue())
                        file_paths.append(file_path)

                    # Run the complete TenderIQ pipeline.
                    result = process_tender_pack(file_paths)

                    # Generate downloadable reports.
                    json_path = temp_dir / "tenderiq_report.json"
                    excel_path = temp_dir / "tenderiq_report.xlsx"

                    export_json(result, json_path)
                    export_excel(result, excel_path)

                    # Keep results in session after temporary files are removed.
                    st.session_state["tenderiq_result"] = (
                        result.model_dump(mode="json")
                    )
                    st.session_state["tenderiq_json"] = json_path.read_bytes()
                    st.session_state["tenderiq_excel"] = excel_path.read_bytes()

                st.success("Tender analysis completed!")

            except Exception as error:
                st.error(f"Processing failed: {error}")
                st.exception(error)


# Display results after successful processing.
if "tenderiq_result" in st.session_state:

    data = st.session_state["tenderiq_result"]

    st.divider()
    st.header("📊 Tender Analysis Results")

    pumps = data.get("pumps", [])
    conditions = data.get("non_technical_conditions", [])
    flags = data.get("conflicts_and_flags", [])

    col1, col2, col3 = st.columns(3)

    col1.metric("Pumps Identified", len(pumps))
    col2.metric("Business Conditions", len(conditions))
    col3.metric("Validation Warnings", len(flags))

    summary = data.get("processing_summary", {})
    metadata = data.get("tender_metadata", {})

    with st.expander("📁 Processing Summary", expanded=True):
        st.json(summary)
        st.write("**Files processed:**")
        st.json(metadata.get("files_processed", []))

    with st.expander("⚙️ Pump Specifications", expanded=True):
        if pumps:
            for pump in pumps:
                st.markdown(f"### {pump.get('pump_name', 'Unnamed Pump')}")
                st.json(pump)
        else:
            st.warning("No pumps were identified.")

    with st.expander("📋 Business Conditions", expanded=True):
        if conditions:
            for condition in conditions:
                st.markdown(
                    f"### {condition.get('title', 'Untitled Condition')}"
                )
                st.write(
                    f"**Importance:** {condition.get('importance', 'Not specified')}"
                )
                st.write(condition.get("effective_statement", "Not specified"))
                st.json(condition)
        else:
            st.warning("No business conditions were identified.")

    with st.expander("⚠️ Validation Warnings"):
        if flags:
            st.dataframe(pd.DataFrame(flags), use_container_width=True)
        else:
            st.success("No validation warnings were generated.")

    with st.expander("🚫 Excluded Non-Pump Equipment"):
        excluded = data.get("non_pump_equipment_excluded", [])
        if excluded:
            st.json(excluded)
        else:
            st.write("No excluded equipment recorded.")

    with st.expander("📝 Corrigendum History"):
        corrigendum_log = data.get("corrigendum_log", [])
        if corrigendum_log:
            st.json(corrigendum_log)
        else:
            st.write("No corrigendum records available.")

    st.divider()
    st.header("⬇️ Download Reports")

    col1, col2 = st.columns(2)

    with col1:
        st.download_button(
            label="Download JSON Report",
            data=st.session_state["tenderiq_json"],
            file_name="tenderiq_report.json",
            mime="application/json",
            use_container_width=True,
        )

    with col2:
        st.download_button(
            label="Download Excel Report",
            data=st.session_state["tenderiq_excel"],
            file_name="tenderiq_report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

st.divider()
st.caption("TenderIQ | AI-assisted tender analysis | Verify extracted values before making decisions.")
