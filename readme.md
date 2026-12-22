# ncpdp-rag-agent

A simple Python RAG (Retrieval-Augmented Generation) assistant that answers questions about the NCPDP using a PDF and audio transcription.

### 1. Clone the repository

```bash
git clone git@github.com:robertomorati/ncpdp-rag-agent.git
cd ncpdp-rag-agent
```

## Setupp

### 2. Create virtual environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install system dependency (Mac)

```bash
brew install ffmpeg
```

### 5. Configure environment variables

Create a `.env` file:

```env
GEMINI_API_KEY=<YOUR_API_KEY>
EMBEDDING_MODEL=all-MiniLM-L6-v2
CHROMA_COLLECTION=ncpdp_guide
CHROMA_PATH=./chroma_db
TOP_K=3
```

### 6. Data used

```bash
data/raw/pdf/
data/raw/ncpdp_audio.mp3
```


## Run

### 1. Extract text from PDF

```bash
python -m app.ingest_pdf
```

### 2. Transcribe audio

```bash
python -m app.transcribe_audio
```

### 3. Build vector database

```bash
python -m app.vectordb
```


### 4. Run the assistant

```bash
python -m app.main
```


### 5. Run the API

Requires Python 3.12, `GEMINI_API_KEY` in `.env`, and the vector database from step 3. The server won't start without the key. If the database is missing, it still starts but finds no answers.

```bash
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

Check that it's running:

```bash
curl http://127.0.0.1:8000/health
# {"status":"ok"}
```

Ask a question (1 to 2,000 characters):

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is field 460-ET?"}'
# {"question":"What is field 460-ET?","answer":"..."}
```

| Status | Meaning |
|---|---|
| 200 | Answered, including "Not found in provided database" |
| 400 | The request body couldn't be read, for example because it isn't UTF-8 |
| 422 | Missing, empty, too long or otherwise invalid question |
| 502 | The Gemini request failed |
| 500 | Any other failure, including a blocked or empty Gemini response |

Questions run one at a time, so use a single server process. The API has no authentication or rate limiting: don't expose it publicly.


## Tests

The tests use a fake agent, so they don't need an API key or the vector database.

```bash
python -m pytest tests
```


## Usage

```
NCPDP RAG Agent
Type your question or 'exit' to quit.

Question: What is field 134-UK?

Answer:
Not found in provided database.

------------------------------------------------------------

Question: What is field 460-ET?

Answer:
Field 460-ET is:
*   **NCPDP Field Name:** QUANTITY PRESCRIBED
*   **Usage:** R/W (Required when)
*   **Source:** C (Submitted Claim or the Processor’s response to the Submitted Claim)
*   **Situation:** Required when received as part of the original claim from the provider or as part of the Processor’s response to the Submitted Claim.

------------------------------------------------------------

Question: What is the difference between 505-F5 and 518-FI?

Answer:
The difference between 505-F5 and 518-FI is as follows:

*   **505-F5** represents the "PATIENT PAY AMOUNT."
*   **518-FI** represents the "AMOUNT OF COPAY."

**Relationship:**
518-FI (AMOUNT OF COPAY) is required if the Patient Pay Amount (505-F5) includes copay as part of the patient's financial responsibility.

------------------------------------------------------------
```

---

## Improvements

* Needs improve chunk quality and retrieval precision
* Add docker/tiltfile
* Add https://streamlit.io/
* Add ELABORATE_QUERY primpt