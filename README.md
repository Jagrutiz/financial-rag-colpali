# Automated Investment Analyst: Multimodal RAG for Financial Documents

A RAG (Retrieval-Augmented Generation) system that understands the visual layout of financial documents (charts, tables and infographics) instead of reading only extracted text.

Most RAG tutorials convert PDFs to text first. This breaks down on earnings reports, where much of the important information is inside tables and charts. This project uses **ColPali**, a vision-based retrieval model, to search PDF pages directly as images.

## What It Does

Ask a question in plain English about a corporate earnings report, for example *"What is Tesla's AI training compute capacity?"*. The system:

1. Finds the most relevant pages of the report
2. Sends those page images to a vision-language model
3. Returns an answer grounded in the pages, with the exact source pages cited

## Architecture

```
[User Query]
     │
     ▼
[ColPali Query Encoder] ──> [Qdrant Vector DB: multi-vector page search]
                                      │
                                      ▼
                          [Top-K matching page images]
                                      │
                                      ▼
                          [Gemini vision model reads the pages]
                                      │
                                      ▼
                          [Final answer + cited source pages]
```

## Dataset

Real investor-relations PDFs that I collected myself:
- Tesla Q1 2026 Update (investor deck)
- Infosys investor presentation

These are untidy mixes of photos, tables and charts, like any real earnings deck.

## Approach

1. Converted each PDF page into a high-resolution image (`pdf2image`)
2. Generated multi-vector embeddings for every page with `ColPali` (`vidore/colpali-v1.2`). It produces one vector per image patch, which keeps fine visual and layout detail.
3. Stored the embeddings in Qdrant Cloud using MaxSim multi-vector comparison, with a payload index so results can be filtered to one document
4. Built a retrieval function that encodes a text query into the same embedding space and searches Qdrant for the most relevant pages
5. Passed the retrieved page images (not extracted text) to Gemini, with instructions to answer only from what is visible, including values read from charts and tables
6. Wrapped the pipeline in a Streamlit app with a document filter and a source-page display

## Example Result

**Query:** "What is Tesla's AI training compute capacity?"

**Answer:** The system read values from a table (Cortex 1: >100k H100e, Cortex 2: >130k H100e) and interpreted a line chart to compare current and projected GPU capacity. All three cited source pages were the correct pages in the document.

When I asked about something the document does not cover (specific vehicle delivery numbers), the system said the information was not in the retrieved pages instead of guessing. This grounded behaviour is what a RAG system should have.

## Tech Stack

Python · PyTorch · ColPali (`colpali-engine`) · Qdrant Cloud · Google Gen AI SDK (Gemini) · Streamlit · pdf2image

## How to Run

The embeddings are generated in the notebook. The app loads ColPali to encode queries, so a GPU is recommended. I developed this on a free Google Colab GPU.

1. Install the dependencies:
   ```
   pip install -r requirements.txt
   ```
   `pdf2image` also needs [Poppler](https://poppler.freedesktop.org/) installed on your system.

2. Create a file `.streamlit/secrets.toml` with your own keys:
   ```
   QDRANT_URL = "your-qdrant-cluster-url"
   QDRANT_API_KEY = "your-qdrant-api-key"
   GEMINI_API_KEY = "your-gemini-api-key"
   ```

3. Add your own PDF files, then run the notebook. It saves page images to a `pdf_images/` folder, generates the embeddings and fills your Qdrant collection. Keep the `pdf_images/` folder next to `app.py`, because the app loads the source pages from it.

4. Start the app:
   ```
   streamlit run app.py
   ```

## Challenges I Ran Into

- **GPU memory:** free-tier GPU limits meant I had to generate ColPali embeddings in batches of 1 to avoid out-of-memory errors.
- **Upload limits:** Qdrant has a request size limit, so uploads had to be batched too.
- **Cross-document noise:** without a payload index and filter, the system sometimes retrieved visually similar but irrelevant pages from another company's report. I fixed this with a document filter.
- **Fast-moving APIs:** the Gemini SDK and model names changed during the project, so I checked Google's current documentation directly.

## What I'd Improve Next

- Build a small test set of questions with known answer pages and measure retrieval accuracy (for example Hit@3)
- Add more documents to test retrieval at a larger scale
- Experiment with re-ranking retrieved pages before sending them to Gemini
- Add caching so the model is not reloaded for every query
- Deploy permanently instead of using a temporary tunnel for demos

## Author

Jagruti Zunjarrao
[LinkedIn](https://www.linkedin.com/in/jagruti-zunjarrao-b89b90339) · jagrutizunjarrao31@gmail.com
