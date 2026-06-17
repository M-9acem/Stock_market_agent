from __future__ import annotations

import os
from typing import Any, Literal

import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from backend.env import load_app_env
from backend.finance_agent.engine import (
    build_llm,
    get_runtime_status,
    run_finance_agent,
    to_python,
)

load_app_env()

DEFAULT_USER_REQUEST = (
    "Act as a quantitative strategist and portfolio manager. Analyze the current "
    "market trend, major catalysts, downside risks, and risk-adjusted allocation "
    "for this watchlist. Give actionable trading signals with natural-language "
    "explanations and a 30/90-day plan."
)


def allowed_origins() -> list[str]:
    raw = os.getenv(
        "FINANCE_UI_ORIGINS",
        ",".join(
            [
                "http://localhost:5173",
                "http://127.0.0.1:5173",
                "http://localhost:3000",
                "http://127.0.0.1:3000",
            ]
        ),
    )
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


class HoldingInput(BaseModel):
    symbol: str = Field(..., min_length=1, max_length=12)
    quantity: float = Field(..., gt=0)

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        return value.strip().upper()


class AnalysisRequest(BaseModel):
    user_request: str = Field(default=DEFAULT_USER_REQUEST, min_length=10)
    equity_tickers: list[str] = Field(default_factory=list)
    crypto_symbols: list[str] = Field(default_factory=list)
    portfolio: list[HoldingInput] = Field(default_factory=list)
    risk_profile: Literal["conservative", "moderate", "aggressive"] = "moderate"
    benchmark: str = Field(default="SPY", min_length=1, max_length=12)
    use_llm: bool = True

    @field_validator("equity_tickers", "crypto_symbols")
    @classmethod
    def normalize_symbol_list(cls, values: list[str]) -> list[str]:
        normalized = []
        for value in values:
            cleaned = value.strip().upper()
            if cleaned:
                normalized.append(cleaned)
        return list(dict.fromkeys(normalized))

    @field_validator("benchmark")
    @classmethod
    def normalize_benchmark(cls, value: str) -> str:
        return value.strip().upper()


class AnalysisResponse(BaseModel):
    runtime: dict[str, Any]
    analysis: dict[str, Any]


def portfolio_to_dict(holdings: list[HoldingInput]) -> dict[str, float]:
    merged: dict[str, float] = {}
    for holding in holdings:
        merged[holding.symbol] = round(merged.get(holding.symbol, 0.0) + holding.quantity, 4)
    return merged


app = FastAPI(
    title="Agentic Finance API",
    version="0.1.0",
    summary="Quant-oriented market analysis and portfolio advice API",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "name": "agentic-finance-api",
        "docs": "/docs",
        "health": "/api/health",
        "analyze": "/api/analyze",
    }


@app.get("/api/health")
def healthcheck() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/runtime")
def runtime() -> dict[str, Any]:
    return get_runtime_status()


@app.get("/api/demo")
def demo_payload() -> dict[str, Any]:
    return {
        "user_request": DEFAULT_USER_REQUEST,
        "equity_tickers": ["AAPL", "MSFT", "NVDA", "AMZN"],
        "crypto_symbols": ["BTC", "ETH"],
        "portfolio": [
            {"symbol": "AAPL", "quantity": 50},
            {"symbol": "MSFT", "quantity": 30},
            {"symbol": "NVDA", "quantity": 15},
            {"symbol": "AMZN", "quantity": 10},
        ],
        "risk_profile": "moderate",
        "benchmark": "SPY",
        "use_llm": True,
    }


@app.post("/api/analyze", response_model=AnalysisResponse)
def analyze(request: AnalysisRequest) -> AnalysisResponse:
    llm_model = build_llm() if request.use_llm else None
    try:
        analysis = run_finance_agent(
            user_request=request.user_request,
            equity_tickers=request.equity_tickers,
            crypto_symbols=request.crypto_symbols,
            portfolio=portfolio_to_dict(request.portfolio),
            risk_profile=request.risk_profile,
            benchmark=request.benchmark,
            llm_model=llm_model,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except requests.RequestException as exc:
        raise HTTPException(
            status_code=502,
            detail="Upstream market or research data request failed.",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="The finance agent failed while generating the analysis.",
        ) from exc

    return AnalysisResponse(
        runtime=to_python(get_runtime_status()),
        analysis=to_python(analysis),
    )
