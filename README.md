# Agentic Finance App

This project packages the finance agent into three surfaces:

- [agent.ipynb](/home/skacem/agents/finance/agent.ipynb): end-to-end notebook demo
- [backend/app.py](/home/skacem/agents/finance/backend/app.py): FastAPI service
- [frontend/src/App.jsx](/home/skacem/agents/finance/frontend/src/App.jsx): React dashboard UI

The backend combines live market data, web research, SEC filing retrieval, FAISS-based RAG, quant signals, and a portfolio optimizer.

## Backend

Create or activate the project virtualenv, then install the Python requirements:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r backend/requirements.txt
```

Start the API:

```bash
./venv/bin/uvicorn backend.app:app --reload
```

The main endpoints are:

- `GET /api/health`
- `GET /api/runtime`
- `GET /api/demo`
- `POST /api/analyze`

## Frontend

The frontend is a Vite + React app in [frontend](/home/skacem/agents/finance/frontend).

```bash
cd frontend
npm install
npm run dev
```

Useful notes:

- The frontend is pinned to `vite 6.4.3` so it works with Node `18.19.1`.
- Dev server default URL: `http://127.0.0.1:5173`
- API proxy target in dev: `http://127.0.0.1:8000`

Production build:

```bash
cd frontend
npm run build
```

## Environment Variables

Optional LLM and data-provider environment variables:

- `OPENAI_API_KEY`
- `OPEN_ROUTER_TOKEN`
- `HF_TOKEN`
- `FINANCE_LLM_MODEL`
- `FINANCE_LLM_BASE_URL`
- `ALPHA_VANTAGE_API_KEY`
- `FINNHUB_TOKEN`
- `SEC_USER_AGENT`
- `FINANCE_UI_ORIGINS`
- `VITE_API_BASE_URL`

If no LLM key is present, the app still runs in deterministic fallback mode using the quant, research, and optimizer stack.

## Typical Local Run

Terminal 1:

```bash
source venv/bin/activate
./venv/bin/uvicorn backend.app:app --reload
```

Terminal 2:

```bash
cd frontend
npm install
npm run dev
```

Then open `http://127.0.0.1:5173`.
