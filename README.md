# Document-RAG (Gemini RAG Chatbot)

A Retrieval-Augmented Generation (RAG) chatbot that lets you upload PDF documents and ask questions about their contents. Built with **Python**, **Streamlit**, **ChromaDB**, and the **Google Gemini API** (`google-genai`), it retrieves relevant passages from your documents and generates grounded answers with source citations (filename and page number).

## What This Project Does

- **PDF Ingestion (`ingest.py`)**: Extracts text page-by-page from uploaded PDFs using `pypdf`, splits text into overlapping word chunks (500 words with a 50-word overlap), generates vector embeddings with `gemini-embedding-2`, and stores them in a persistent local ChromaDB collection (`chroma_db/`).
- **Retrieval & Answer Generation (`rag.py`)**: Embeds user questions, queries ChromaDB for the top matching document chunks, and prompts `gemini-3.6-flash` to answer strictly from the retrieved context while returning source filenames and page numbers.
- **Interactive Web Interface (`app.py`)**: Provides a Streamlit chat UI with multi-PDF upload in the sidebar, a live count of stored document chunks, expandable source citations, and chat history management.

---

## Why I Built This

I built this project as a hands-on way to learn how modern AI applications work under the hood—specifically document chunking, vector embeddings, semantic search with vector databases, and Retrieval-Augmented Generation (RAG) pipelines.

I am currently learning and building in the AI space and **actively looking for an AI Engineering role**.

---

## Setup & Running Locally

### Prerequisites

- **Python** (3.10 or higher recommended)
- A **Google Gemini API key** (for embeddings and text generation)

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd Document-RAG
```

### 2. Create and activate a virtual environment

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows:**
```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
pip install streamlit
```

*(Note: `streamlit` is required to run `app.py`.)*

### 4. Configure environment variables

Create a `.env` file in the root of the project and add your Gemini API key:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 5. Run the application

Start the Streamlit web app:

```bash
streamlit run app.py
```

Then open the local URL shown in your terminal (typically `http://localhost:8501`), upload one or more PDF files in the sidebar, click **Process Documents**, and start asking questions.

#### Optional: CLI Mode

You can also ingest PDFs placed in the `documents/` folder and chat from the terminal:

```bash
python ingest.py
python rag.py
```

---

## Future Improvements

- **Improved UI/UX**: Enhance the user interface to make document management, chat interactions, and source viewing cleaner and more intuitive.
- **Cloud Deployment**: Deploy the application so others can use it directly in the browser without needing to set it up locally.

---

## Let's Connect

- **Open to Work**: I am actively looking for an **AI Engineering** role where I can contribute, learn, and build production AI systems.
- **Collaborate**: I'm always happy to connect with other developers—whether you want to share feedback, discuss AI engineering, or collaborate on projects together, feel free to reach out!
