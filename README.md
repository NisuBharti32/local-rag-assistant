# Local RAG Assistant

A private Document Question Answering application built using **Retrieval-Augmented Generation (RAG)**. Users can upload large PDF documents and ask questions based on their content.

The application extracts text from PDFs, creates chunks, converts them into embeddings, stores them in FAISS, retrieves relevant unique chunks, and uses the Groq LLM API to generate document-grounded answers.

## Features

- Upload PDF documents
- Tested with a 2000-page PDF
- Page-wise PDF text extraction with page metadata
- Text chunking with overlap
- Batch embedding generation for memory efficiency
- FAISS vector similarity search
- Deep retrieval with expanding candidate search
- Duplicate and near-duplicate chunk filtering
- Retrieves up to 6 unique relevant chunks
- Context-based answer generation using Groq API
- Displays source page numbers
- Reuses saved FAISS indexes for previously processed PDFs
- Streamlit-based user interface
- Secure API key storage using environment variables

## Architecture

```text
Large PDF
   ↓
Text Extraction + Page Metadata
   ↓
Text Chunking
   ↓
Batch Embedding Generation
   ↓
FAISS Vector Database
   ↓
Deep Similarity Search
   ↓
Duplicate Filtering
   ↓
Top Unique Relevant Chunks
   ↓
Groq LLM
   ↓
Final Answer + Source Pages
```

 
## 🛠️ Tech Stack
```
- **Programming Language:Python
- **Frontend / UI: Streamlit
- **PDF Processing:PyPDF
- **Text Chunking: LangChain Text Splitters
- **Embeddings: SentenceTransformers
- **Vector Database: FAISS
- **LLM / Answer Generation:Groq API
- **LLM Model:OpenAI GPT-OSS 20B
- **Environment Management: Python Dotenv
- **Data Processing: NumPy
- **Duplicate Detection: Difflib (SequenceMatcher)
- **Caching: Pickle
 ```

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/local-private-document-rag-assistant.git
cd local-rag-assistant
```
### 2. Create a Virtual Environment
```
python -m venv venv
```
### 3. Activate the Virtual Environment

### Windows:
```
venv\Scripts\activate
```
### 4. Install Dependencies
```
pip install -r requirements.txt
```
### 5. Configure Environment Variables
 
Create a .env file in the project root:
```
GROQ_API_KEY=your_groq_api_key_here
```
### 6. Run the Application
```
python -m streamlit run app.py
```
The application will start locally. Open the Streamlit URL shown in your terminal, usually:
```
http://localhost:8501
```

 ## 🔄 How It Works

### 1. Upload PDF
The user uploads a PDF document through the Streamlit interface.

### 2. Cache Check
The application generates a unique hash for the uploaded PDF and checks whether it has already been processed.

- If a saved index exists, it is reused.
- Otherwise, the PDF is processed from scratch.

### 3. Text Extraction
Text is extracted page by page using PyPDF, and page numbers are preserved as metadata.

### 4. Text Chunking
The extracted text is split into smaller overlapping chunks using `RecursiveCharacterTextSplitter`.

### 5. Embedding Generation
Each chunk is converted into a vector embedding using SentenceTransformers. Embeddings are generated in batches for better memory efficiency.

### 6. FAISS Indexing
The generated embeddings are stored in a FAISS vector database for fast similarity search.

### 7. User Query
When the user asks a question, the query is converted into an embedding using the same embedding model.

### 8. Deep Similarity Search
FAISS searches for a larger pool of relevant chunks to improve retrieval from large documents.

### 9. Duplicate Filtering
Duplicate and near-duplicate chunks are filtered to ensure that the retrieved context contains diverse and useful information.

### 10. Context Selection
The top unique relevant chunks, along with their source page numbers, are selected as context.

### 11. Answer Generation
The retrieved context and user question are sent to the Groq LLM API.

### 12. Final Response
The application displays a document-grounded answer along with relevant source page references.
 ##  Workflow

```text
PDF Upload
    ↓
File Hash Generation
    ↓
Cache Check
    ↓
Existing Index Found?
   ↙              ↘
 Yes               No
  ↓                 ↓
Reuse Index      Text Extraction
   ↓                 ↓
   └────────────→ Text Chunking
                        ↓
              Batch Embedding Generation
                        ↓
                FAISS Vector Index
                        ↓
                  Save Index Cache
                        ↓
                   User Question
                        ↓
                 Query Embedding
                        ↓
              Deep Similarity Search
                        ↓
                Candidate Chunks
                        ↓
               Duplicate Filtering
                        ↓
          Top Unique Relevant Chunks
                        ↓
                    Groq LLM
                        ↓
         Final Answer + Source Pages
 ```
### requirements.txt:

```text
streamlit
pypdf
langchain-text-splitters
sentence-transformers
faiss-cpu
numpy
groq
python-dotenv
```
  ## 🏗️ RAG Architecture

```mermaid
flowchart TD
    User([👤 User])

    User --> PDF[📄 PDF Upload]
    User --> Query[💬 User Question]

    subgraph INGESTION["📄 Document Processing"]
        PDF --> Extract[PyPDF<br/>Text Extraction]
        Extract --> Chunk[LangChain<br/>Text Chunking]
        Chunk --> Embed[SentenceTransformers<br/>all-MiniLM-L6-v2]
        Embed --> FAISS[FAISS<br/>Vector Store]
    end

    subgraph RETRIEVAL["🔎 Retrieval"]
        Query --> QEmbed[SentenceTransformers<br/>Query Embedding]
        QEmbed --> Search[Similarity Search]
        FAISS --> Search
        Search --> Context[Top 6 Relevant Chunks<br/>Retrieved Context]
    end

    subgraph GENERATION["🤖 Generation"]
        Context --> LLM[Groq<br/>GPT-OSS-20B]
        Query --> LLM
        LLM --> Response[💡 AI Response]
    end

    Response --> User

    style LLM fill:#4A90D9,color:#fff
    style FAISS fill:#50B47A,color:#fff
    style Search fill:#E27D60,color:#fff
    style Response fill:#50B47A,color:#fff
```

## 📂 Project Structure

Your project structure goes here...
## 📂 Project Structure

```text
local-rag-assistant/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
├── .env.example
│
└── cache/
    ├── FAISS indexes
    └── processed PDF metadata
```

### 2. 🔒 Security

```markdown
## 🔒 Security

- API keys are stored using environment variables.
- The `.env` file is excluded from Git using `.gitignore`.
- Groq API keys are not hardcoded in the source code.
```
## ⚠️ Limitations

- Currently supports text-based PDF documents.
- Scanned PDFs may require OCR support.
- Answer quality depends on the quality of retrieved chunks.
- Large documents may require additional processing time during the first upload.

## 🚀 Future Improvements

- Support multiple document formats
- Add OCR support for scanned PDFs
- Multi-PDF document search
- Chat history
- Source citations with clickable page references
- Improved hybrid search
