# YouTube Multilingual RAG Chatbot

A Retrieval-Augmented Generation (RAG) application that allows users to ask questions about YouTube videos using their transcripts in Hindi and English.

## Features

- Extracts Hindi and English transcripts using the YouTube Transcript API.
- Splits transcripts into smaller chunks using Recursive Character Text Splitter.
- Generates multilingual text embeddings using Hugging Face.
- Stores and retrieves relevant transcript chunks using FAISS.
- Uses Groq LLMs to generate context-aware answers.
- Provides an interactive interface using Streamlit.

## Tech Stack

- Python
- LangChain
- Groq
- Hugging Face
- FAISS
- Streamlit
- YouTube Transcript API

## Project Architecture

1. User submits a YouTube video URL.
2. The application extracts the available Hindi or English transcript.
3. The transcript is divided into smaller chunks.
4. Hugging Face generates embeddings for the chunks.
5. FAISS stores the embeddings and retrieves relevant content.
6. Groq LLM generates an answer using the retrieved transcript context.
7. Streamlit displays the response.

## Installation and Setup

Clone the repository:

```bash
git clone (https://github.com/Sparsh110497/youtube-multilingual-rag.git)
cd youtube-multilingual-rag
```

Create and activate a virtual environment:

```bash
python -m venv venv
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```text
GROQ_API_KEY=your_groq_api_key
```

Run the application:

```bash
streamlit run app.py
```

## Future Improvements

- Improve retrieval accuracy.
- Add conversational memory.
- Evaluate RAG response quality.
- Deploy the application.

## Author

Sparsh
