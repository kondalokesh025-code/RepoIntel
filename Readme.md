# RepoIntel

RepoIntel is an AI-powered repository assistant that helps developers understand unfamiliar Python codebases.

Enter a GitHub repository URL, analyze its structure, and ask questions about its implementation, architecture, functions, and relationships between modules.

## Features

- Analyze GitHub repositories and explore their file structure.
- Ask questions about the codebase using natural language.
- Retrieve relevant code using semantic and keyword search.
- Understand relationships between functions and modules using a static code graph.
- Generate answers with source file and line references.
- Support both local Ollama models and Google Gemini.
- Cache processed repositories for faster subsequent analysis.

## How It Works

1. Fetch the repository and analyze its structure.
2. Extract code definitions, references, and relationships.
3. Split and index the source code.
4. Retrieve relevant code and connected implementations based on the user's question.
5. Generate an answer using the retrieved evidence and a configured language model.

## Architecture

```mermaid
flowchart TD
    A[GitHub Repository] --> B[Repository Analysis]
    B --> C[Code Chunking and Indexing]
    B --> D[Static Code Graph]
    E[User Question] --> F[Hybrid Retrieval]
    C --> F
    F --> G[Context Builder]
    D --> G
    G --> H[Ollama or Gemini]
    H --> I[Answer with Sources]
```

## Tech Stack

- Python
- Streamlit
- LangChain
- Tree-sitter
- NetworkX
- Aider
- Sentence Transformers
- ChromaDB
- BM25
- Ollama / Google Gemini

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/kondalokesh025-code/RAG.git
cd RAG
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configuration

Create a `.env` file in the project directory using `.env.example` as a reference.

For local inference with Ollama:

```env
GITHUB_TOKEN=

LLM_PROVIDER=ollama
LLM_MODEL=qwen3:4b-instruct-2507-q4_K_M

LLM_MAX_TOKENS=2048
LLM_TEMPERATURE=0
LLM_CONTEXT_WINDOW=8192
```

Make sure Ollama is installed and the selected model is downloaded. You can use `ollama list` to check your installed models.

For Google Gemini:

```env
GITHUB_TOKEN=

LLM_PROVIDER=gemini
LLM_MODEL=your_gemini_model_id
LLM_MAX_TOKENS=4096

GOOGLE_API_KEY=your_api_key
```

You can obtain a Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).

A GitHub token is optional for public repositories. Keep your API keys and tokens private.

### 5. Run the application

```bash
streamlit run app.py
```

## Usage

1. Enter a GitHub repository URL.
2. Click Analyze.
3. Explore the repository or ask questions about its code.
4. View the generated answers, source references, and retrieved evidence.

### Example Questions

- Where is the core functionality implemented?
- How do the main modules interact?
- What technologies does this repository use?
- How does a particular function work?
- What happens when the application starts?

## Limitations

- Currently focused on Python repositories.
- Static analysis may not capture all runtime relationships.
- Answer quality depends on the retrieved evidence and the selected language model.
- Using Gemini sends retrieved repository context to an external API.

## Project Status

The core implementation is functional and under active development.
