
import streamlit as st
import torch
from PIL import Image
from qdrant_client import QdrantClient
from colpali_engine.models import ColPali, ColPaliProcessor
from google import genai
import os

st.set_page_config(page_title="Financial RAG Analyst", layout="wide")
st.title("📊 Automated Investment Analyst")
st.caption("Ask questions about corporate earnings reports using multimodal RAG (ColPali + Gemini)")

# --- Load secrets ---
GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
QDRANT_URL = st.secrets["QDRANT_URL"]
QDRANT_API_KEY = st.secrets["QDRANT_API_KEY"]

collection_name = "financial_reports"

# --- Cache heavy resources so they load only once ---
@st.cache_resource
def load_models():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_name = "vidore/colpali-v1.2"
    colpali_model = ColPali.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map=device).eval()
    colpali_processor = ColPaliProcessor.from_pretrained(model_name)
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    client_gemini = genai.Client(api_key=GEMINI_API_KEY)
    return colpali_model, colpali_processor, client, client_gemini, device

colpali_model, colpali_processor, client, client_gemini, device = load_models()

# --- Sidebar: document filter ---
st.sidebar.header("Filters")
doc_options = ["All documents", "TSLA-Q1-2026-Update.pdf", "ir-presentation.pdf"]
selected_doc = st.sidebar.selectbox("Search within:", doc_options)

# --- Functions ---
def search_pages(query_text, top_k=3, source_pdf=None):
    from qdrant_client.models import Filter, FieldCondition, MatchValue
    processed_query = colpali_processor.process_queries([query_text]).to(device)
    with torch.no_grad():
        query_embedding = colpali_model(**processed_query)
    query_vector = query_embedding[0].cpu().float().numpy().tolist()

    query_filter = None
    if source_pdf:
        query_filter = Filter(must=[FieldCondition(key="source_pdf", match=MatchValue(value=source_pdf))])

    results = client.query_points(
        collection_name=collection_name, query=query_vector, limit=top_k, query_filter=query_filter
    ).points
    return results

def generate_answer(query_text, retrieved_results, top_k=3):
    images_to_send = []
    page_info = []
    for result in retrieved_results[:top_k]:
        img = Image.open(result.payload['image_path'])
        images_to_send.append(img)
        page_info.append(f"{result.payload['source_pdf']} - Page {result.payload['page_number']}")

    prompt_text = f"""You are a financial analyst. Answer the following question using ONLY 
the information visible in the attached page images (charts, tables, text). 
Carefully examine all charts, graphs, tables, and numbers, including axis labels and data points.
If the answer isn't in these pages, say so clearly.

Question: {query_text}
"""
    contents = [prompt_text] + images_to_send
    response = client_gemini.models.generate_content(model="gemini-3.5-flash", contents=contents)
    return response.text, page_info, images_to_send

# --- Main UI ---
query = st.text_input("Ask a question about the earnings report:", placeholder="e.g. What is Tesla's AI training compute capacity?")

if st.button("Search") and query:
    with st.spinner("Retrieving relevant pages..."):
        source_filter = None if selected_doc == "All documents" else selected_doc
        results = search_pages(query, top_k=3, source_pdf=source_filter)

    with st.spinner("Generating answer..."):
        answer, sources, images = generate_answer(query, results, top_k=3)

    st.subheader("Answer")
    st.write(answer)

    st.subheader("Sources")
    cols = st.columns(3)
    for i, (source, img) in enumerate(zip(sources, images)):
        with cols[i]:
            st.image(img, caption=source, use_container_width=True)
