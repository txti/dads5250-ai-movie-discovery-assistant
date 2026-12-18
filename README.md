# DADS5250 AI Movie Discovery Assistant
AI powered movie recommendation assistant

## Layout

```
.
|-- app.py                    entry point, launches the UI
|-- agents/preference_search/ preference extraction
|-- agents/recommender/       LangGraph agent and recommendation step
|-- db/                       catalog loading and Chroma index
|-- docs/                     assignment, proposal, feature notes
|-- eval/                     agent test prompts and results
|-- notebooks/                final walkthrough and data exploration
|-- scripts/                  bootstrap installers
`-- ui/                       Gradio chat app
```

## Architecture

```mermaid
flowchart LR
    User --> UI["ui/gradio_app.py"]
    UI --> Agent["agents/recommender/agent.py"]
    Agent --> Prefs["agents/preference_search"]
    Agent --> Index["db/movie_index.py"]
    Index --> Chroma[("data/chroma")]
    Agent --> LLM["OpenRouter LLM"]
    HF["Hugging Face catalog"] -->|"db/catalog.py, one-time build"| Chroma
```

In each chat turn, Gradio passes the visible history to the agent. The agent pulls structured filters out of everything the user has said, searches Chroma with them, then has the LLM pick and explain movies from the results. If the filters match nothing, it searches again without them and says so.

```mermaid
sequenceDiagram
    actor User
    participant UI as Gradio
    participant Agent as LangGraph agent
    participant Chroma
    participant LLM as OpenRouter
    User->>UI: message
    UI->>Agent: ask(message, history)
    Agent->>LLM: understand, extract preferences (genres, years, runtime, director, cast, similar titles)
    Agent->>Chroma: retrieve, search(user turns, filters, k=10)
    Chroma-->>Agent: top 10 movies (unfiltered retry if none)
    Agent->>LLM: respond, pick up to 5 and explain, as JSON
    Agent->>Agent: drop picks that are not in the search results
    Agent-->>UI: reply
    UI-->>User: reply
```

## Setup

Run every command from the project root.

**Windows users:** use PowerShell (not Command Prompt or Git Bash) and the `.ps1` scripts. The `-ExecutionPolicy Bypass` flag avoids Windows' default "running scripts is disabled" error.

### 1. Configure

Copy the template to `.env` (gitignored, never commit it) and set `OPENAI_API_KEY` to your [OpenRouter key](https://openrouter.ai/keys). The other values have working defaults.

macOS / Linux:

```bash
[ -f .env ] || cp .env.example .env
```

Windows (PowerShell):

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

### 2. Install uv and dependencies

Installs [uv](https://docs.astral.sh/uv/) if missing, then the project dependencies and the Python version pinned in `pyproject.toml`. If uv was just installed, open a new terminal afterwards.

macOS / Linux:

```bash
./scripts/bootstrap.sh
```

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\bootstrap.ps1
```

### 3. Build the movie index

Downloads the movie catalog from Hugging Face, embeds it into `data/chroma`, then runs a few test searches. A clean build took 30 minutes on a laptop CPU in power-saving mode. An interrupted build resumes where it stopped, and later runs skip the build.

```bash
uv run python -m db.movie_index
```

## Run

macOS / Linux:

```bash
./start.sh
```

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1
```

Open the URL printed in the terminal (default http://127.0.0.1:7860). Press Ctrl+C to stop.

## Notebooks

Open them with the project's `.venv` kernel.

- [notebooks/movie-discovery-agent.ipynb](notebooks/movie-discovery-agent.ipynb) walks through the whole system section by section, runs the 13 agent tests in [eval/movie_agent_tests.csv](eval/movie_agent_tests.csv) with an LLM judge, writes [eval/testResults.csv](eval/testResults.csv), and launches the chat app inline. A full run takes about 10 minutes.
- [notebooks/movie-data-eda.ipynb](notebooks/movie-data-eda.ipynb) profiles the datasets behind [docs/movie-features.md](docs/movie-features.md).

## Team

| Member | Built |
| --- | --- |
| Manuel Dominguez | Catalog, Chroma index, retrieval tuning, LangGraph workflow |
| Michael Kenealy | Preference and search agent |
| Larry Tsao | Recommendation and explanation agent |
| Craig Hobel | Test agent and LLM judge |
| Charlotte Sy | Gradio chat app |
