# Building Agents for Learning

A Python demo that routes a prompt to one of four specialist agents using
keyword matching and LangGraph. Responses are generated using the OpenAI
Responses API.

## Workflow

```mermaid
flowchart TD
    Start([START]) --> Router
    Router --> Math
    Router --> Code
    Router --> Doctor
    Router --> CA
    Math --> Tools[add / multiply]
    Tools --> Math
    Math --> Finish([END])
    Code --> Finish
    Doctor --> Finish
    CA --> Finish
```

- **Math:** uses the `add` and `multiply` tools when requested by the model.
- **Code:** answers programming questions; it does not execute generated code.
- **Doctor:** provides general medical information, not diagnosis or prescriptions.
- **CA:** provides general accounting/tax information, not professional advice.
  Include your country and tax year for relevant guidance.

Routing is local and does not make an extra model request. The router selects the
agent with the most matching keywords. Ties prefer Doctor, Code, CA, then Math.
Unmatched prompts raise an explicit error. Keyword routing is intentionally
simple and can misclassify ambiguous prompts; no agent is a licensed professional.

## Requirements

- Python 3.11 or newer.
- An OpenAI API key with access to the configured model and available API quota.
- Internet access for live model calls. API usage may incur charges.

## Setup

Run these commands from the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` instead.
If you already use the existing `env` environment, activate it rather than
creating a second one.

The editable install installs only the application's runtime dependencies:
`openai`, `python-dotenv`, and `langgraph`. Keep the checkout in place when using
this installation.

The broader `requirements.txt` also includes Jupyter, Chroma, and LangChain
integrations for experiments, which the current application does not require:

```bash
python -m pip install -r requirements.txt
```

Installing that broader set has failed in the project's Python 3.15 environment
while resolving Chroma dependencies and building an older pandas release. It is
not required to run this demo. For those optional experiments, use a separate
environment and check package support for your Python version.

## Configure keys

```bash
python main.py --configure-keys
```

Choose `1` for OpenAI or `2` for LangChain/LangSmith, enter the key at the hidden
prompt, and choose `0` to exit. This creates or replaces values in the local
`.env` file. Alternatively, copy `.env.example` to `.env` and edit it locally.

| Variable | Purpose |
| --- | --- |
| `OPENAI_API_KEY` | Required for live model calls. |
| `OPENAI_MODEL` | Optional; defaults to `gpt-4o-mini`. |
| `LANGCHAIN_API_KEY` | Optional LangSmith credential; not used by the current workflow. |

Existing environment variables take precedence over `.env`. Merely setting
`LANGCHAIN_API_KEY` does not enable tracing. LangGraph runs locally and does not
require a LangGraph API key. Only the OpenAI key is required for this demo's live
model calls; no real OpenAI or LangSmith keys are included in the repository.

For source/editable installs, `.env` is read beside `config.py` in the checkout.
For a non-editable install, supply configuration through environment variables
instead of placing secrets in the installed package directory.

Never commit `.env` or real keys. The example file must contain placeholders only.
Rotate any key that has appeared in chat, logs, or Git history; deleting it from
the latest version does not revoke it or remove it from history.

## Run

```bash
python main.py "Multiply 6 by 7, then add 8"
python main.py "Write Python code to sort numbers"
python main.py "Explain fever symptoms"
python main.py "How do I file an income tax return in India for FY 2025-26?"
```

The installed command is also available:

```bash
building-agents "Multiply 6 by 7"
```

With no prompt, the application asks for two finite numbers and requests
multiplication through the router:

```bash
python main.py
```

The terminal shows the selected agent, OpenAI response IDs/text, requested math
tools, tool results, and a labeled final answer. Prompts, arguments, and answers
can contain sensitive information; do not share terminal logs without reviewing
them. Math execution is limited to 10 tool-calling rounds.

## Tests

```bash
python -m unittest discover -s . -p "test_*.py" -v
```

Tests use mocked model responses and do not need API keys or make network calls.
They cover routing, specialist instructions, tool execution, chained/parallel
tool requests, input validation, printed output, and execution limits.

## Project files

| File | Responsibility |
| --- | --- |
| `main.py` | CLI, interactive inputs, and final output. |
| `config.py` | Local key configuration and environment loading. |
| `router_agent.py` | Keyword router and four specialist branches. |
| `graph.py` | Math model/tool loop. |
| `tool.py` | Arithmetic functions, schemas, and tool dispatch. |
| `test_graph.py`, `test_router.py` | Offline unit tests. |
| `setup.py`, `pyproject.toml` | Package metadata and build configuration. |

## Before publishing to GitHub

1. Rotate exposed credentials, including any previously placed in example files.
2. Run the tests above.
3. Review `.gitignore` and all staged changes. Do not include environments, `.env`,
   build outputs, or logs. Git ignore rules do not remove already tracked files.
4. Choose and add an appropriate license before offering reuse rights.
5. Initialize Git if needed, then stage explicitly and inspect before committing:

```bash
git init
git add README.md setup.py pyproject.toml requirements.txt .gitignore .env.example
git add main.py config.py graph.py router_agent.py tool.py test_graph.py test_router.py
git diff --cached --stat
git diff --cached
git commit -m "Add LangGraph specialist router demo"
```

Create a GitHub repository, add its URL as the Git remote, then push your branch.
No repository URL, license, or author information is assumed by this project.
