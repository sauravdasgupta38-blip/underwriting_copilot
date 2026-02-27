import os
import asyncio
import streamlit as st
from pathlib import Path
from dotenv import load_dotenv
from typing import Annotated

# Import Azure AI Content Understanding Client
from content_understanding_client import AzureContentUnderstandingClient

# Import Agent Framework components
from azure.identity.aio import DefaultAzureCredential
from agent_framework.azure import AzureAIAgentsProvider
from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient

# 1. Load Environment Variables
load_dotenv()

AZURE_AI_ENDPOINT = os.getenv("AZURE_AI_ENDPOINT")
AZURE_AI_API_KEY = os.getenv("AZURE_AI_API_KEY")
API_VERSION = "2025-11-01"

AZURE_SEARCH_ENDPOINT = os.getenv("AZURE_SEARCH_ENDPOINT")
AZURE_SEARCH_ADMIN_KEY = os.getenv("AZURE_SEARCH_ADMIN_KEY")
PROJECT_CONNECTION_STRING = os.getenv("PROJECT_CONNECTION_STRING")

# 2. System Instructions for the Agent
UNDERWRITING_SYSTEM_INSTRUCTIONS = """
You are an expert Medical Underwriting Assistant. 
You will be provided with the extracted markdown of a patient's medical document.
Your job is to:
1. Extract the patient's biometrics and medical history.
2. Use the search_underwriting_guidelines tool to search for the relevant underwriting guidelines based on the extracted biometrics (e.g. BMI, blood pressure, HbA1c).
3. Generate a comprehensive underwriting report including:
   - Applicant Summary
   - Proposed Risk Class
   - Justification (citing specific rules applied).
"""

# 3. Helper Functions

def process_document(file_path: str) -> str:
    """Uses Azure Content Understanding to convert the document to Markdown."""
    try:
        # Initialize the lightweight Content Understanding client
        client = AzureContentUnderstandingClient(
            endpoint=AZURE_AI_ENDPOINT,
            api_version=API_VERSION,
            subscription_key=AZURE_AI_API_KEY
        )
        
        # Use the correct method from content_understanding_client.py
        result = client.get_prebuilt_document_analyze_result(file_location=str(file_path))
        
        # Traverse the JSON structure to extract the Markdown as shown in the sample notebook
        contents = result.get("result", {}).get("contents", [])
        if contents:
            content = contents[0]
            markdown = content.get("markdown", "")
            return markdown if markdown else "Content extraction succeeded but returned no text."
            
        return "Extraction succeeded, but no contents array was found in the result."
        
    except Exception as e:
        return f"Error during document extraction: {e}"

def search_underwriting_guidelines(
    query: Annotated[str, "The specific medical conditions or biometrics to search for, e.g., 'diabetes HbA1c table' or 'hypertension build rules'"]
) -> str:
    """Use this tool to search the Underwriting Guidelines for rules related to specific medical conditions."""
    
    # Debug print so you can see exactly what the LLM is searching for in your terminal
    print(f"\n[AGENT SEARCH QUERY] -> '{query}'\n")
    
    # Fallback to wildcard if the agent still misbehaves
    if not query or query.strip() == "":
        query = "*"
        
    try:
        search_client = SearchClient(
            endpoint=AZURE_SEARCH_ENDPOINT,
            index_name="rag-underwriting",
            credential=AzureKeyCredential(AZURE_SEARCH_ADMIN_KEY)
        )
        results = search_client.search(search_text=query, top=3)
        content = [result.get("content", "") for result in results]
        return "\n\n".join(content) if content else "No relevant guidelines found."
    except Exception as e:
        return f"Error searching guidelines: {e}"

def run_underwriting_agent(extracted_markdown: str) -> str:
    """Runs the Agent Framework with the RAG tool to produce the underwriting report."""
    
    async def _run_agent_async():
        try:
            # Use Async Credential for the new framework
            async with DefaultAzureCredential() as credential:
                
                # Initialize the Provider to connect to your specific Azure AI Foundry project
                async with AzureAIAgentsProvider(credential=credential) as provider:
                    
                    # Create the Agent and attach the RAG search tool
                    agent = await provider.create_agent(
                        name="UnderwritingCopilot",
                        instructions=UNDERWRITING_SYSTEM_INSTRUCTIONS,
                        tools=[search_underwriting_guidelines]
                    )
                    
                    # The run() method natively handles thread creation and tool execution loops
                    user_message = f"Please analyze the following extracted medical document:\n\n{extracted_markdown}"
                    result = await agent.run(user_message)
                    
                    return result.text
                    
        except Exception as e:
            return f"Error during agent execution: {e}"

    # Execute the async function synchronously for Streamlit
    return asyncio.run(_run_agent_async())

# 4. Streamlit UI
st.set_page_config(page_title="Azure Underwriting Copilot", page_icon="🩺", layout="wide")

st.title("🩺 Azure Underwriting Copilot")
st.markdown("Upload medical documents (APS, Labs) to extract data, query underwriting guidelines via RAG, and generate a risk classification report.")

policy_number = st.text_input("Enter Policy Number", placeholder="e.g., POL-67890")
uploaded_file = st.file_uploader("Upload Medical Document", type=["pdf", "jpg", "png"])

if st.button("Process Document") and policy_number and uploaded_file:
    # Save the file locally
    save_dir = Path(f"./data/{policy_number}")
    save_dir.mkdir(parents=True, exist_ok=True)
    file_path = save_dir / uploaded_file.name
    
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
        
    st.success(f"File saved successfully to `{file_path}`")
    
    with st.status("Processing Document... ⚙️", expanded=True) as status:
        st.write("Extracting content using Azure AI Content Understanding...")
        
        # Run Extraction
        extracted_markdown = process_document(str(file_path))
        
        st.session_state['extracted_markdown'] = extracted_markdown
        
        if extracted_markdown.startswith("Error"):
            st.error(extracted_markdown)
            status.update(label="Extraction Failed", state="error", expanded=True)
        else:
            st.write("Content extracted successfully! Now running Underwriting AI Agent...")
            
            # Run the Agent
            report = run_underwriting_agent(extracted_markdown)
            st.session_state['report'] = report
            
            status.update(label="Processing Complete!", state="complete", expanded=False)

# Display Report and Download Button
if 'report' in st.session_state:
    st.markdown("---")
    st.subheader("📑 Generated Underwriting Report")
    
    st.markdown(st.session_state['report'])
    
    st.download_button(
        label="📥 Download Report",
        data=st.session_state['report'],
        file_name=f"Underwriting_Report_{policy_number}.md",
        mime="text/markdown"
    )