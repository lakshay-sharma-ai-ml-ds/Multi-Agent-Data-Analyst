# Multi-Agent Data Analyst

A multi-agent system for intelligent data analysis and visualization. Upload a CSV/Excel file or connect a SQL database and ask questions in plain English — the system will analyze your data, generate SQL queries, and produce interactive Plotly visualizations automatically.

## Architecture

![System Architecture](architecture.png)

The system uses a layered multi-agent design:

- **Agent Orchestrator** — routes requests to the appropriate specialist agent based on data source and query type
- **Data Visualization Agent** — handles DataFrame-based analysis and generates Plotly charts from natural language instructions with automatic error correction
- **SQL Data Analysis Agent** — translates natural language into SQL queries, executes them, and produces visualizations from the results
- **Visualization Server** — lightweight HTTP server that serves generated HTML charts back into the Gradio UI

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
```

Add your `OPENAI_API_KEY` to `.env`.

### 3. Run

```bash
python main.py
```

Open `http://localhost:8080` in your browser.

## Usage

### Gradio UI (default)

Running `python main.py` with no arguments launches the Gradio web interface. You can:

- Upload a `.csv` or `.xlsx` file and ask questions about it
- Provide a database connection string (e.g. `sqlite:///data/northwind.db`) for SQL analysis
- Use **auto** mode to let the system detect the right analysis path

### CLI mode

```bash
# Analyze a CSV file
python main.py --prompt "Show me sales by category" --file data.csv

# Analyze a SQL database
python main.py --prompt "Top 10 customers by revenue" --db sqlite:///northwind.db

# Stream output
python main.py --prompt "Show trends over time" --file data.csv --stream
```

Available flags:

| Flag | Description |
|---|---|
| `--prompt` / `-p` | Analysis question |
| `--file` / `-f` | Path to `.csv` or `.xlsx` |
| `--db` / `-d` | Database connection string |
| `--mode` / `-m` | `dataframe`, `sql`, or `auto` (default) |
| `--stream` / `-s` | Stream output to stdout |
| `--token-limit` | Max total tokens (default: 4000) |
| `--request-limit` | Max API requests (default: 10) |

## Testing

```bash
# Run tests
python -m pytest

# With coverage report
python -m pytest --cov=app
```

## Tech Stack

- [Pydantic AI](https://ai.pydantic.dev/) — agent framework
- [LangChain](https://python.langchain.com/) — LLM interface
- [Gradio](https://www.gradio.app/) — web UI
- [Plotly](https://plotly.com/python/) — interactive visualizations
- [SQLAlchemy](https://www.sqlalchemy.org/) — database connectivity
- [OpenAI](https://openai.com/) — underlying LLM

