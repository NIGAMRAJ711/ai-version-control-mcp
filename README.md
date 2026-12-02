# AI Version Control (MCP Server)

A local-first **Model Context Protocol (MCP)** server that gives Claude (or any MCP-compatible client) git-like, branching, SHA-256 hash-verified version control, AST semantic diffing, and RAG history search over AI-generated Python code artifacts.

> **Core Guarantee:** `restore_version` **never** calls an LLM. Every version is saved as a complete, standalone file snapshot on disk with a SHA-256 content hash recorded in SQLite and verified on every restore. Reverting always returns the exact, byte-identical code that was originally saved.

---

## Architecture

```text
Claude Desktop / MCP Client
     │  stdio JSON-RPC (7 MCP tools)
     ▼
mcp_server.py                    # Thin orchestration layer & tool registration
     ├── engine/generator.py     # ONLY module allowed to call Anthropic API + 5s smoke test
     ├── engine/version_manager.py  # SQLite metadata + full-snapshot I/O + SHA-256 verification
     ├── engine/chunker.py       # Python AST extraction (functions/classes/blocks) + diffing
     └── engine/memory.py        # Vector embeddings + numpy cosine similarity RAG search
     ▼
storage/
  ├── db.sqlite                  # projects, versions, version_chunks tables
  └── versions/<project_id>/     # Complete standalone snapshot per version (<version_id>.py)
```

---

## Project Structure

```text
ai-version-control-mcp/
├── mcp_server.py                # MCP server entrypoint (7 @mcp.tool() handlers)
├── engine/
│   ├── __init__.py
│   ├── generator.py             # Isolated Anthropic LLM client, fence cleaner, try_run_python()
│   ├── version_manager.py       # SQLite schema, snapshot storage, branching, SHA-256 checks
│   ├── chunker.py               # AST-based chunk extraction & semantic diffing
│   └── memory.py                # Voyage/OpenAI + 128-dim deterministic SHA-256 fallback embeddings
├── tests/
│   └── test_server.py           # 7 pytest unit tests
├── acceptance_test.py           # End-to-end 5-step acceptance suite + tamper & RAG checks
├── interactive_test.py          # 8-step branching workflow test
├── requirements.txt
└── .gitignore
```

---

## Guide to Run

### 1. Prerequisites
- **Python 3.10+** (recommended: Python 3.11, 3.12, or 3.13 — required by the official `mcp` SDK)
- **Node.js / `npx`** (optional, only if you want to use the visual MCP Inspector UI)
- **Anthropic API Key** (optional — the server works 100% offline with built-in deterministic mocks if no key is set)

### 2. Clone & Set Up Virtual Environment

```bash
git clone https://github.com/NIGAMRAJ711/ai-version-control-mcp.git
cd ai-version-control-mcp

# Create a virtual environment with Python 3.10+ (e.g., python3.13 or python3.12)
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

*(On macOS, if `python3` points to Apple's system Python 3.9, use `python3.11 -m venv .venv` or `python3.13 -m venv .venv`.)*

### 3. Configure Environment Variables (Optional)

By default, everything runs locally with **zero API keys required**:
- Without `ANTHROPIC_API_KEY`, `engine/generator.py` uses deterministic mock generation/editing so you can test the entire versioning, hashing, branching, and diffing flow offline.
- Without `VOYAGE_API_KEY` or `OPENAI_API_KEY`, `engine/memory.py` uses a 128-dimensional deterministic SHA-256 token-hash embedding for local RAG search.

To enable live LLM generation and production embeddings:

```bash
export ANTHROPIC_API_KEY="sk-ant-your-key-here"
# Optional: override model (defaults to claude-3-5-sonnet-20241022)
export ANTHROPIC_MODEL="claude-3-5-sonnet-20241022"

# Optional: production code embeddings (Voyage AI takes precedence over OpenAI)
export VOYAGE_API_KEY="your-voyage-key"
# or
export OPENAI_API_KEY="your-openai-key"
```

### 4. Run the Test Suites

Verify every subsystem locally before connecting a client:

```bash
# 1. Run unit tests (7 tests)
pytest -v

# 2. Run the 5-step acceptance test + tamper detection + RAG test
python acceptance_test.py

# 3. Run the 8-step branching workflow test
python interactive_test.py
```

*(Note: `acceptance_test.py` and `interactive_test.py` write sample projects into `storage/`. Delete `storage/` anytime if you want a clean slate.)*

### 5. Run & Inspect Visually with MCP Inspector

Launch the official MCP Inspector web UI to interactively invoke any of the 7 tools and inspect raw JSON-RPC payloads:

```bash
npx @modelcontextprotocol/inspector .venv/bin/python3 mcp_server.py
```

### 6. Connect to Claude Desktop

Add the server to `~/Library/Application Support/Claude/claude_desktop_config.json` (macOS) or `%APPDATA%\Claude\claude_desktop_config.json` (Windows), using **absolute paths**:

```json
{
  "mcpServers": {
    "ai-version-control": {
      "command": "/ABSOLUTE/PATH/TO/ai-version-control-mcp/.venv/bin/python3",
      "args": [
        "/ABSOLUTE/PATH/TO/ai-version-control-mcp/mcp_server.py"
      ],
      "env": {
        "ANTHROPIC_API_KEY": "sk-ant-your-key-here"
      }
    }
  }
}
```

Restart Claude Desktop, then try prompts like:
- *"Generate a python project called `email_validator` to validate email addresses."*
- *"Edit that project to also check domain existence."*
- *"Branch off version `v_...` to add JSON export instead."*
- *"Restore version `v_...`"* (pure disk read + SHA-256 verification)
- *"Compare version `v_...` and `v_...`"*
- *"Search history for domain check"*

---

## Exposed MCP Tools

| Tool | Parameters | Calls LLM? | Description |
| :--- | :--- | :---: | :--- |
| `generate_artifact` | `project_name`, `prompt` | Yes | Creates project (if new), generates code, runs 5s smoke test, saves V1 snapshot, chunks & embeds. |
| `edit_artifact` | `project_id`, `instruction`, `base_version_id?` | Yes | Restores base version (latest if omitted, or older version to branch), edits via LLM, smoke-tests, saves child version. |
| `restore_version` | `version_id` | **Never** | Pure disk read + SHA-256 integrity verification against `storage/db.sqlite`. Raises `ValueError` on tampering. |
| `list_versions` | `project_id` | **Never** | Returns chronological version records including `parent_version_id` to reconstruct the branching tree. |
| `list_projects` | *(none)* | **Never** | Lists all projects with metadata and `version_count` for cross-session discovery. |
| `search_history` | `query`, `top_k=5` | **Never** | Ranks stored AST chunks across all projects by cosine similarity (`numpy`). |
| `compare_versions` | `version_id_a`, `version_id_b` | **Never** | Diffs AST chunks by symbol name into `{added, removed, changed, unchanged}`. |

---

## Database Schema (`storage/db.sqlite`)

- **`projects`**: `project_id`, `name`, `artifact_type`, `file_extension`, `created_at`, `last_modified`
- **`versions`**: `version_id`, `project_id`, `parent_version_id` (`NULL` for V1; enables tree branching), `prompt_text`, `file_path`, `content_hash` (SHA-256), `ran_successfully`, `run_output`, `created_at`
- **`version_chunks`**: `chunk_id`, `version_id`, `chunk_type` (`function` | `class` | `block`), `name`, `line_start`, `line_end`, `content`, `embedding` (JSON float vector)
