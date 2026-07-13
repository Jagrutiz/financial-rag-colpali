# Automated Investment Analyst: Multimodal RAG for Financial Documents

This project is my attempt at building a RAG (Retrieval-Augmented Generation) 
system that can actually understand the visual layout of documents — charts, 
tables, infographics — instead of just reading plain extracted text. Most 
RAG tutorials rely on converting PDFs to text first, which breaks down badly 
on financial reports where a lot of the important information lives in 
tables and charts, not paragraphs. This project uses ColPali, a vision-based 
retrieval model, to search PDF pages directly as images.

## What it does
You ask a question in plain English about a corporate earnings report 
(e.g. "What is Tesla's AI training compute capacity?"), and the system:
1. Finds the most visually/semantically relevant pages from the report
2. Sends those actual page images to a vision-language model
3. Returns a grounded answer, along with the exact source pages it used

## Architecture
[User Query]
│
▼
[ColPali Query Encoder] ──> [Qdrant Vector DB: multi-vector page search]
│
▼
[Top K matching page images]
│
▼
[Gemini Vision Model reads pages]
│
▼
[Final answer + cited source pages]

## Dataset
Real investor relations PDFs I collected myself:
- Tesla Q1 2026 Update (investor deck)
- Infosys investor presentation

These weren't chosen for clean, easy-to-parse text — they're the actual 
messy mix of photos, tables, and charts you'd find in any real earnings deck.

## My Approach
1. Converted each PDF page into a high-resolution image (`pdf2image`)
2. Generated multi-vector embeddings for every page using `ColPali` 
   (`vidore/colpali-v1.2`) — unlike standard embeddings, this produces one 
   vector per image patch, preserving fine-grained visual/layout information
3. Stored embeddings in Qdrant Cloud using MaxSim multi-vector comparison, 
   with a payload index so results can be filtered to a specific document
4. Built a retrieval function that converts a text query into the same 
   embedding space and searches Qdrant for the most relevant pages
5. Passed the retrieved page images (not extracted text) directly to 
   Gemini (`gemini-3.5-flash`), instructing it to answer strictly from 
   what's visible — including reading values off charts and tables
6. Wrapped the whole pipeline in a Streamlit app with a document filter 
   and source-page display for transparency

## Example Result
**Query:** "What is Tesla's AI training compute capacity?"

**Answer:** The system correctly pulled numbers from a table (Cortex 1: 
>100k H100e, Cortex 2: >130k H100e) *and* interpreted a line chart to 
extrapolate current vs. projected future GPU capacity — reasoning over a 
visual chart, not just extracting printed text. All three cited source 
pages were the actual correct pages from the document.

When I asked a question the document didn't actually cover (like specific 
vehicle delivery numbers), the system correctly said the information 
wasn't present in the retrieved pages instead of guessing or hallucinating 
an answer — which is exactly the grounded behavior you want from a RAG 
system.

## Tech Stack
Python, PyTorch, ColPali (`colpali-engine`), Qdrant Cloud (vector DB), 
Google Gen AI SDK (Gemini), Streamlit, pdf2image

## How to Run
1. Install dependencies:
2. Create a `.streamlit/secrets.toml` file with your own keys:
3. Add your own PDF files and run the notebook to generate embeddings 
   and populate your Qdrant collection
4. Run the app:

## Challenges I Ran Into
- Free-tier GPU memory limits meant I had to process ColPali embeddings 
  in small batches (batch size of 1) to avoid out-of-memory errors
- Qdrant has a request size limit, so uploads needed to be batched too
- Cross-document retrieval noise — without a payload index and filter, 
  the system sometimes retrieved visually similar but irrelevant pages 
  from a different company's report. Fixed by adding a document filter.
- Kept up with fast-moving Gemini API changes (the SDK and model names 
  changed mid-project) by checking Google's current docs directly

## What I'd Improve Next
- Add more documents to test retrieval accuracy at larger scale
- Experiment with re-ranking retrieved pages before sending to Gemini
- Add a caching layer so repeated queries don't reload the model each time
- Deploy permanently instead of using a temporary tunnel for demos
