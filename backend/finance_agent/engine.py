from __future__ import annotations

import hashlib
import json
import os
import re
import textwrap
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, TypedDict

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup
from duckduckgo_search import DDGS
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, START, StateGraph
from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError, RateLimitError

from backend.env import load_app_env

load_app_env()

warnings.filterwarnings(
    "ignore",
    message=r".*renamed to `ddgs`.*",
    category=RuntimeWarning,
)


@dataclass
class ModelConfig:
    provider: str
    model: str
    api_key: str
    base_url: str | None = None
    default_headers: dict[str, str] | None = None


class FinanceAgentState(TypedDict, total=False):
    user_request: str
    assets: list[dict[str, str]]
    portfolio: dict[str, float]
    risk_profile: str
    benchmark: str
    market_data: dict[str, dict[str, Any]]
    research: dict[str, dict[str, Any]]
    optimizer: dict[str, Any]
    final_report: str


CRYPTO_SYMBOL_TO_ID = {
    "BTC": "bitcoin",
    "ETH": "ethereum",
    "SOL": "solana",
    "XRP": "ripple",
    "DOGE": "dogecoin",
    "ADA": "cardano",
    "AVAX": "avalanche-2",
}

SESSION = requests.Session()
SESSION.headers.update(
    {
        "User-Agent": os.getenv(
            "SEC_USER_AGENT",
            "agentic-finance-analyst/1.0 research@example.com",
        )
    }
)
SEC_TICKER_CACHE: dict[str, str] | None = None


def detect_model_config() -> ModelConfig | None:
    if os.getenv("OPENAI_API_KEY"):
        return ModelConfig(
            provider="openai",
            model=os.getenv("FINANCE_LLM_MODEL", "gpt-4.1-mini"),
            api_key=os.environ["OPENAI_API_KEY"],
        )

    if os.getenv("OPEN_ROUTER_TOKEN"):
        return ModelConfig(
            provider="openrouter",
            model=os.getenv("FINANCE_LLM_MODEL", "openai/gpt-4.1-mini"),
            api_key=os.environ["OPEN_ROUTER_TOKEN"],
            base_url="https://openrouter.ai/api/v1",
        )

    if os.getenv("HF_TOKEN") and os.getenv("FINANCE_LLM_MODEL"):
        return ModelConfig(
            provider="huggingface-router",
            model=os.environ["FINANCE_LLM_MODEL"],
            api_key=os.environ["HF_TOKEN"],
            base_url=os.getenv(
                "FINANCE_LLM_BASE_URL",
                "https://router.huggingface.co/v1",
            ),
        )

    return None


def build_llm(temperature: float = 0.1) -> ChatOpenAI | None:
    config = detect_model_config()
    if config is None:
        return None

    return ChatOpenAI(
        model=config.model,
        api_key=config.api_key,
        base_url=config.base_url,
        default_headers=config.default_headers,
        temperature=temperature,
        max_completion_tokens=int(os.getenv("FINANCE_LLM_MAX_TOKENS", "2048")),
        max_retries=1,
        timeout=60,
    )


def today_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def get_runtime_status() -> dict[str, Any]:
    config = detect_model_config()
    return {
        "today_utc": today_utc(),
        "llm_loaded": config is not None,
        "provider": config.provider if config else None,
        "model": config.model if config else None,
        "sec_user_agent": SESSION.headers.get("User-Agent"),
    }


def should_fallback_from_llm(exc: Exception) -> bool:
    return isinstance(
        exc,
        (
            APIConnectionError,
            APIError,
            APIStatusError,
            APITimeoutError,
            RateLimitError,
        ),
    )


def to_python(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: to_python(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_python(item) for item in value]
    if isinstance(value, tuple):
        return [to_python(item) for item in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, datetime):
        return value.isoformat()
    return value


def safe_float(value: Any) -> float | None:
    try:
        if value is None or pd.isna(value):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def rolling_return_pct(close: pd.Series, lookback: int) -> float | None:
    if len(close) <= lookback:
        return None

    base = safe_float(close.iloc[-(lookback + 1)])
    latest = safe_float(close.iloc[-1])
    if base in (None, 0) or latest is None:
        return None

    return round((latest / base - 1.0) * 100, 2)


def annualized_return(
    daily_returns: pd.Series,
    trading_days: int = 252,
) -> float | None:
    if daily_returns.empty:
        return None

    compounded = float((1 + daily_returns).prod())
    years = len(daily_returns) / trading_days
    if years <= 0 or compounded <= 0:
        return None

    return round((compounded ** (1 / years) - 1.0) * 100, 2)


def annualized_volatility(
    daily_returns: pd.Series,
    trading_days: int = 252,
) -> float | None:
    if daily_returns.empty:
        return None
    return round(float(daily_returns.std() * np.sqrt(trading_days)) * 100, 2)


def compute_rsi(close: pd.Series, window: int = 14) -> float | None:
    if len(close) < window + 1:
        return None

    delta = close.diff().dropna()
    gains = delta.clip(lower=0).rolling(window).mean()
    losses = (-delta.clip(upper=0)).rolling(window).mean()
    latest_loss = safe_float(losses.iloc[-1])
    latest_gain = safe_float(gains.iloc[-1])

    if latest_loss is None or latest_gain is None:
        return None
    if latest_loss == 0:
        return 100.0

    rs = latest_gain / latest_loss
    return round(100 - (100 / (1 + rs)), 2)


def compute_max_drawdown(close: pd.Series) -> float | None:
    if close.empty:
        return None

    running_max = close.cummax()
    drawdown = close / running_max - 1.0
    return round(abs(float(drawdown.min())) * 100, 2)


def compute_historical_var(
    daily_returns: pd.Series,
    confidence: float = 0.95,
) -> float | None:
    if daily_returns.empty:
        return None
    return round(abs(float(np.quantile(daily_returns, 1 - confidence))) * 100, 2)


def compute_beta(
    asset_returns: pd.Series,
    benchmark_returns: pd.Series,
) -> float | None:
    aligned = pd.concat([asset_returns, benchmark_returns], axis=1).dropna()
    if aligned.shape[0] < 20:
        return None

    covariance = float(np.cov(aligned.iloc[:, 0], aligned.iloc[:, 1])[0, 1])
    benchmark_variance = float(np.var(aligned.iloc[:, 1]))
    if benchmark_variance == 0:
        return None

    return round(covariance / benchmark_variance, 3)


def coingecko_get(path: str, params: dict[str, Any] | None = None) -> Any:
    response = SESSION.get(
        f"https://api.coingecko.com/api/v3{path}",
        params=params,
        timeout=20,
    )
    response.raise_for_status()
    return response.json()


def yahoo_crypto_symbol(symbol: str) -> str:
    return f"{symbol.upper()}-USD"


def should_fallback_from_coingecko(exc: Exception) -> bool:
    if not isinstance(exc, requests.RequestException):
        return False
    status_code = getattr(getattr(exc, "response", None), "status_code", None)
    return status_code in {408, 409, 425, 429, 500, 502, 503, 504} or status_code is None


def get_crypto_price_history_from_yahoo(
    symbol: str,
    period: str = "1y",
) -> pd.Series:
    history = yf.Ticker(yahoo_crypto_symbol(symbol)).history(
        period=period,
        auto_adjust=False,
    )
    if history.empty:
        raise ValueError(f"No Yahoo Finance crypto history found for {symbol}.")

    close = history["Close"].dropna()
    if close.empty:
        raise ValueError(f"No Yahoo Finance close prices found for {symbol}.")

    close.index = pd.to_datetime(close.index, utc=True)
    return close.rename(symbol.upper())


def get_crypto_snapshot_from_yahoo(
    symbol: str,
    history_period: str = "1y",
) -> dict[str, Any]:
    symbol = symbol.upper()
    ticker_obj = yf.Ticker(yahoo_crypto_symbol(symbol))
    history = ticker_obj.history(period=history_period, auto_adjust=False)
    if history.empty:
        raise ValueError(f"No Yahoo Finance crypto snapshot found for {symbol}.")

    close = history["Close"].dropna()
    volume = history["Volume"].dropna() if "Volume" in history else pd.Series(dtype=float)
    if close.empty:
        raise ValueError(f"No Yahoo Finance crypto close prices found for {symbol}.")

    try:
        info = ticker_obj.info or {}
    except Exception:
        info = {}

    try:
        fast_info = dict(ticker_obj.fast_info) if ticker_obj.fast_info else {}
    except Exception:
        fast_info = {}

    return {
        "symbol": symbol,
        "asset_class": "crypto",
        "name": info.get("shortName") or info.get("longName") or yahoo_crypto_symbol(symbol),
        "currency": info.get("currency") or fast_info.get("currency") or "USD",
        "price": round(float(close.iloc[-1]), 2),
        "market_cap": info.get("marketCap") or fast_info.get("market_cap"),
        "volume_24h": safe_float(volume.iloc[-1]) if not volume.empty else None,
        "change_24h_pct": rolling_return_pct(close, 1),
        "change_7d_pct": rolling_return_pct(close, 7),
        "change_30d_pct": rolling_return_pct(close, 30),
        "all_time_high": safe_float(close.max()),
        "all_time_low": safe_float(close.min()),
    }


def resolve_crypto_id(symbol: str) -> str:
    symbol = symbol.upper()
    if symbol in CRYPTO_SYMBOL_TO_ID:
        return CRYPTO_SYMBOL_TO_ID[symbol]

    search_results = coingecko_get("/search", params={"query": symbol})
    for coin in search_results.get("coins", []):
        if coin.get("symbol", "").upper() == symbol:
            return coin["id"]

    raise ValueError(f"Could not resolve CoinGecko id for {symbol}.")


def get_price_history(
    symbol: str,
    asset_class: str = "equity",
    period: str = "1y",
) -> pd.Series:
    if asset_class == "equity":
        history = yf.Ticker(symbol.upper()).history(period=period, auto_adjust=False)
        if history.empty:
            raise ValueError(f"No Yahoo Finance history found for {symbol}.")
        return history["Close"].dropna().rename(symbol.upper())

    if asset_class == "crypto":
        try:
            coin_id = resolve_crypto_id(symbol)
            day_map = {"1mo": 30, "3mo": 90, "6mo": 180, "1y": 365, "2y": 730}
            market_chart = coingecko_get(
                f"/coins/{coin_id}/market_chart",
                params={
                    "vs_currency": "usd",
                    "days": day_map.get(period, 365),
                    "interval": "daily",
                },
            )
            prices = market_chart.get("prices", [])
            if not prices:
                raise ValueError(f"No CoinGecko price history found for {symbol}.")

            frame = pd.DataFrame(prices, columns=["timestamp", "price"])
            frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="ms", utc=True)
            return frame.set_index("timestamp")["price"].rename(symbol.upper())
        except Exception as exc:
            if not should_fallback_from_coingecko(exc):
                raise
            return get_crypto_price_history_from_yahoo(symbol, period=period)

    raise ValueError(f"Unsupported asset class: {asset_class}")


def get_alpha_vantage_overview(ticker: str) -> dict[str, Any]:
    api_key = os.getenv("ALPHA_VANTAGE_API_KEY")
    if not api_key:
        return {}

    response = SESSION.get(
        "https://www.alphavantage.co/query",
        params={
            "function": "OVERVIEW",
            "symbol": ticker.upper(),
            "apikey": api_key,
        },
        timeout=20,
    )
    response.raise_for_status()
    payload = response.json()
    if not payload or "Symbol" not in payload:
        return {}

    return {
        "alpha_vantage_symbol": payload.get("Symbol"),
        "analyst_target_price": safe_float(payload.get("AnalystTargetPrice")),
        "profit_margin": safe_float(payload.get("ProfitMargin")),
        "operating_margin_ttm": safe_float(payload.get("OperatingMarginTTM")),
        "return_on_equity_ttm": safe_float(payload.get("ReturnOnEquityTTM")),
        "peg_ratio": safe_float(payload.get("PEGRatio")),
    }


def get_equity_snapshot(ticker: str, history_period: str = "1y") -> dict[str, Any]:
    ticker = ticker.upper()
    ticker_obj = yf.Ticker(ticker)
    history = ticker_obj.history(period=history_period, auto_adjust=False)
    if history.empty:
        raise ValueError(f"No price history found for {ticker}.")

    close = history["Close"].dropna()
    try:
        info = ticker_obj.info or {}
    except Exception:
        info = {}

    try:
        fast_info = dict(ticker_obj.fast_info) if ticker_obj.fast_info else {}
    except Exception:
        fast_info = {}

    snapshot = {
        "symbol": ticker,
        "asset_class": "equity",
        "name": info.get("longName") or info.get("shortName") or ticker,
        "currency": info.get("currency") or fast_info.get("currency"),
        "price": round(float(close.iloc[-1]), 2),
        "market_cap": info.get("marketCap") or fast_info.get("market_cap"),
        "sector": info.get("sector"),
        "industry": info.get("industry"),
        "beta": safe_float(info.get("beta")),
        "forward_pe": safe_float(info.get("forwardPE")),
        "trailing_pe": safe_float(info.get("trailingPE")),
        "dividend_yield": safe_float(info.get("dividendYield")),
        "fifty_two_week_high": safe_float(info.get("fiftyTwoWeekHigh")),
        "fifty_two_week_low": safe_float(info.get("fiftyTwoWeekLow")),
        "one_month_return_pct": rolling_return_pct(close, 21),
        "three_month_return_pct": rolling_return_pct(close, 63),
        "one_year_return_pct": (
            rolling_return_pct(close, min(252, len(close) - 1))
            if len(close) > 2
            else None
        ),
    }
    snapshot.update(get_alpha_vantage_overview(ticker))
    return snapshot


def get_crypto_snapshot(symbol: str, vs_currency: str = "usd") -> dict[str, Any]:
    symbol = symbol.upper()
    try:
        coin_id = resolve_crypto_id(symbol)
        payload = coingecko_get(
            "/coins/markets",
            params={
                "vs_currency": vs_currency,
                "ids": coin_id,
                "price_change_percentage": "24h,7d,30d",
            },
        )
        if not payload:
            raise ValueError(f"No CoinGecko market snapshot found for {symbol}.")

        coin = payload[0]
        return {
            "symbol": symbol,
            "asset_class": "crypto",
            "name": coin.get("name") or symbol,
            "currency": vs_currency.upper(),
            "price": safe_float(coin.get("current_price")),
            "market_cap": coin.get("market_cap"),
            "volume_24h": coin.get("total_volume"),
            "change_24h_pct": safe_float(coin.get("price_change_percentage_24h")),
            "change_7d_pct": safe_float(
                coin.get("price_change_percentage_7d_in_currency")
            ),
            "change_30d_pct": safe_float(
                coin.get("price_change_percentage_30d_in_currency")
            ),
            "all_time_high": safe_float(coin.get("ath")),
            "all_time_low": safe_float(coin.get("atl")),
        }
    except Exception as exc:
        if not should_fallback_from_coingecko(exc):
            raise
        return get_crypto_snapshot_from_yahoo(symbol)


def compute_quant_signal(
    symbol: str,
    asset_class: str = "equity",
    benchmark: str = "SPY",
    period: str = "1y",
) -> dict[str, Any]:
    close = get_price_history(symbol, asset_class=asset_class, period=period)
    trading_days = 365 if asset_class == "crypto" else 252
    daily_returns = close.pct_change().dropna()

    sma_20 = safe_float(close.rolling(20).mean().iloc[-1]) if len(close) >= 20 else None
    sma_50 = safe_float(close.rolling(50).mean().iloc[-1]) if len(close) >= 50 else None
    sma_200 = (
        safe_float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else None
    )
    latest_price = safe_float(close.iloc[-1])
    rsi_14 = compute_rsi(close)
    momentum_1m = (
        rolling_return_pct(close, min(21, len(close) - 1)) if len(close) > 2 else None
    )
    momentum_3m = (
        rolling_return_pct(close, min(63, len(close) - 1)) if len(close) > 2 else None
    )

    benchmark_returns = (
        get_price_history(benchmark, asset_class="equity", period=period)
        .pct_change()
        .dropna()
    )
    beta = compute_beta(daily_returns, benchmark_returns)
    annual_return_pct = annualized_return(daily_returns, trading_days=trading_days)
    annual_volatility_pct = annualized_volatility(
        daily_returns,
        trading_days=trading_days,
    )
    sharpe_proxy = None
    if annual_return_pct is not None and annual_volatility_pct not in (None, 0):
        sharpe_proxy = round(annual_return_pct / annual_volatility_pct, 3)

    score = 0
    for moving_average in (sma_20, sma_50):
        if latest_price is not None and moving_average is not None:
            score += 1 if latest_price > moving_average else -1
    if sma_50 is not None and sma_200 is not None:
        score += 1 if sma_50 > sma_200 else -1
    if momentum_1m is not None:
        score += 1 if momentum_1m > 0 else -1
    if momentum_3m is not None:
        score += 1 if momentum_3m > 0 else -1
    if rsi_14 is not None:
        if 45 <= rsi_14 <= 70:
            score += 1
        elif rsi_14 >= 80:
            score -= 1

    return {
        "symbol": symbol.upper(),
        "asset_class": asset_class,
        "signal_label": (
            "bullish" if score >= 3 else "bearish" if score <= -3 else "neutral"
        ),
        "signal_score": score,
        "annual_return_pct": annual_return_pct,
        "annual_volatility_pct": annual_volatility_pct,
        "sharpe_proxy": sharpe_proxy,
        "historical_var_95_pct": compute_historical_var(daily_returns),
        "beta_vs_benchmark": beta,
        "max_drawdown_pct": compute_max_drawdown(close),
        "rsi_14": rsi_14,
        "momentum_1m_pct": momentum_1m,
        "momentum_3m_pct": momentum_3m,
        "sma_20": sma_20,
        "sma_50": sma_50,
        "sma_200": sma_200,
        "latest_price": latest_price,
    }


def build_market_dataset(
    equity_tickers: list[str] | None = None,
    crypto_symbols: list[str] | None = None,
    benchmark: str = "SPY",
) -> dict[str, dict[str, Any]]:
    equity_tickers = equity_tickers or []
    crypto_symbols = crypto_symbols or []
    assets = [
        {"symbol": ticker.upper(), "asset_class": "equity"}
        for ticker in equity_tickers
    ] + [
        {"symbol": symbol.upper(), "asset_class": "crypto"}
        for symbol in crypto_symbols
    ]
    if not assets:
        return {}

    def worker(asset: dict[str, str]) -> tuple[str, dict[str, Any]]:
        symbol = asset["symbol"]
        asset_class = asset["asset_class"]
        snapshot = (
            get_equity_snapshot(symbol)
            if asset_class == "equity"
            else get_crypto_snapshot(symbol)
        )
        quant = compute_quant_signal(
            symbol,
            asset_class=asset_class,
            benchmark=benchmark,
        )
        return symbol, {"snapshot": snapshot, "quant": quant}

    results: dict[str, dict[str, Any]] = {}
    max_workers = max(1, min(8, len(assets)))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(worker, asset): asset for asset in assets}
        for future in as_completed(futures):
            symbol, payload = future.result()
            results[symbol] = payload

    return results


def search_web(query: str, max_results: int = 5) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        with DDGS() as ddgs:
            for item in ddgs.text(query, max_results=max_results):
                results.append(
                    {
                        "title": item.get("title"),
                        "url": item.get("href"),
                        "snippet": item.get("body"),
                    }
                )
    return results


def fetch_webpage_text(url: str, max_chars: int = 5000) -> str:
    if not url or url.lower().endswith(".pdf"):
        return ""

    response = SESSION.get(url, timeout=20)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    text = " ".join(soup.get_text(separator=" ").split())
    return text[:max_chars]


def get_finnhub_company_news(
    ticker: str,
    days_back: int = 30,
    limit: int = 10,
) -> list[dict[str, Any]]:
    api_key = os.getenv("FINNHUB_TOKEN")
    if not api_key:
        return []

    import finnhub

    client = finnhub.Client(api_key=api_key)
    end_date = datetime.now(timezone.utc).date()
    start_date = end_date - pd.Timedelta(days=days_back)
    items = client.company_news(ticker.upper(), _from=str(start_date), to=str(end_date))
    return [
        {
            "headline": item.get("headline"),
            "summary": item.get("summary"),
            "url": item.get("url"),
            "source": item.get("source"),
            "datetime": item.get("datetime"),
        }
        for item in items[:limit]
    ]


def clean_html_text(raw_text: str) -> str:
    soup = BeautifulSoup(raw_text, "html.parser")
    for tag in soup(["script", "style", "noscript", "ix:header"]):
        tag.decompose()
    return " ".join(soup.get_text(separator=" ").split())


def get_sec_ticker_map() -> dict[str, str]:
    global SEC_TICKER_CACHE
    if SEC_TICKER_CACHE is not None:
        return SEC_TICKER_CACHE

    data = SESSION.get("https://www.sec.gov/files/company_tickers.json", timeout=20).json()
    SEC_TICKER_CACHE = {
        row["ticker"].upper(): str(row["cik_str"]).zfill(10) for row in data.values()
    }
    return SEC_TICKER_CACHE


def fetch_latest_sec_documents(
    ticker: str,
    form_types: tuple[str, ...] = ("10-K", "10-Q", "8-K"),
    limit: int = 3,
    max_chars: int = 15000,
) -> list[Document]:
    ticker = ticker.upper()
    cik = get_sec_ticker_map().get(ticker)
    if not cik:
        return []

    submissions = SESSION.get(
        f"https://data.sec.gov/submissions/CIK{cik}.json",
        timeout=20,
    ).json()
    recent = submissions.get("filings", {}).get("recent", {})
    documents: list[Document] = []

    for form, accession, primary_document, filing_date in zip(
        recent.get("form", []),
        recent.get("accessionNumber", []),
        recent.get("primaryDocument", []),
        recent.get("filingDate", []),
    ):
        if form not in form_types:
            continue

        accession_nodash = accession.replace("-", "")
        filing_url = (
            f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/"
            f"{accession_nodash}/{primary_document}"
        )
        try:
            filing_response = SESSION.get(filing_url, timeout=20)
            filing_response.raise_for_status()
            filing_text = clean_html_text(filing_response.text)[:max_chars]
        except Exception:
            continue

        documents.append(
            Document(
                page_content=filing_text,
                metadata={
                    "symbol": ticker,
                    "source_type": "sec_filing",
                    "form": form,
                    "filing_date": filing_date,
                    "url": filing_url,
                },
            )
        )
        if len(documents) >= limit:
            break

    return documents


class HashingEmbeddings(Embeddings):
    def __init__(self, dimensions: int = 1024) -> None:
        self.dimensions = dimensions
        self.pattern = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-]{1,}")

    def _stable_hash(self, value: str) -> int:
        return int(hashlib.md5(value.encode("utf-8")).hexdigest(), 16)

    def _embed(self, text: str) -> list[float]:
        vector = np.zeros(self.dimensions, dtype=np.float32)
        tokens = self.pattern.findall(text.lower())
        if not tokens:
            return vector.tolist()

        for token in tokens:
            bucket = self._stable_hash(token) % self.dimensions
            sign = 1.0 if self._stable_hash(f"{token}:sign") % 2 == 0 else -1.0
            vector[bucket] += sign

        norm = float(np.linalg.norm(vector))
        if norm:
            vector /= norm
        return vector.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def build_research_documents(
    symbol: str,
    asset_class: str,
    web_results: list[dict[str, Any]] | None = None,
    include_full_pages: int = 2,
    sec_limit: int = 2,
) -> list[Document]:
    symbol = symbol.upper()
    documents: list[Document] = []
    for rank, result in enumerate(web_results or [], start=1):
        snippet = (result.get("snippet") or "").strip()
        page_text = ""
        if rank <= include_full_pages:
            try:
                page_text = fetch_webpage_text(result.get("url"), max_chars=4000)
            except Exception:
                page_text = ""

        page_content = "\n\n".join([part for part in [snippet, page_text] if part]).strip()
        if not page_content:
            continue

        documents.append(
            Document(
                page_content=page_content,
                metadata={
                    "symbol": symbol,
                    "source_type": "web_research",
                    "title": result.get("title"),
                    "url": result.get("url"),
                    "rank": rank,
                },
            )
        )

    if asset_class == "equity":
        documents.extend(fetch_latest_sec_documents(symbol, limit=sec_limit))

    return documents


def build_research_index(
    documents: list[Document],
    chunk_size: int = 1200,
    chunk_overlap: int = 150,
) -> tuple[FAISS, list[Document]]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(documents)
    vectorstore = FAISS.from_documents(chunks, embedding=HashingEmbeddings())
    return vectorstore, chunks


def answer_research_question(
    vectorstore: FAISS,
    question: str,
    llm_model: ChatOpenAI | None = None,
    k: int = 4,
) -> dict[str, Any]:
    docs = vectorstore.similarity_search(question, k=k)
    sources = []
    for index, doc in enumerate(docs, start=1):
        sources.append(doc.metadata)

    def render_source_digest() -> str:
        fallback_blocks = []
        for index, doc in enumerate(docs, start=1):
            metadata = doc.metadata
            source_label = (
                metadata.get("title")
                or metadata.get("form")
                or metadata.get("source_type")
            )
            snippet = textwrap.shorten(
                doc.page_content.replace("\n", " "),
                width=260,
                placeholder=" ...",
            )
            fallback_blocks.append(f"[{index}] {source_label}: {snippet}")
        return " ".join(fallback_blocks)

    if llm_model is None:
        answer = render_source_digest()
    else:
        context_blocks = [
            f"[{index}] {doc.page_content[:1500]}"
            for index, doc in enumerate(docs, start=1)
        ]
        context = "\n\n".join(context_blocks)
        try:
            response = llm_model.invoke(
                [
                    SystemMessage(
                        content=(
                            "You are a financial research analyst. Use only the supplied "
                            "context. Summarize catalysts, downside risks, trend shifts, "
                            "and what matters for positioning. Cite sources inline like "
                            "[1], [2]."
                        )
                    ),
                    HumanMessage(
                        content=f"Question: {question}\n\nContext:\n{context}",
                    ),
                ]
            )
            answer = response.content
        except Exception as exc:
            if not should_fallback_from_llm(exc):
                raise
            answer = (
                "LLM synthesis is temporarily unavailable, so this section is using "
                "a deterministic source digest instead. "
                f"{render_source_digest()}"
            )

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
    }


def build_research_bundle(
    symbol: str,
    asset_class: str,
    llm_model: ChatOpenAI | None = None,
    max_web_results: int = 6,
) -> dict[str, Any]:
    query = (
        f"{symbol} latest earnings guidance analyst commentary macro risks"
        if asset_class == "equity"
        else f"{symbol} crypto latest market trend regulation macro catalysts"
    )
    web_results = search_web(query, max_results=max_web_results)
    finnhub_news = get_finnhub_company_news(symbol) if asset_class == "equity" else []
    documents = build_research_documents(symbol, asset_class, web_results=web_results)

    for item in finnhub_news:
        page_content = "\n\n".join(
            [part for part in [item.get("headline"), item.get("summary")] if part]
        )
        if not page_content:
            continue
        documents.append(
            Document(
                page_content=page_content,
                metadata={
                    "symbol": symbol,
                    "source_type": "finnhub_news",
                    "title": item.get("headline"),
                    "url": item.get("url"),
                    "source": item.get("source"),
                },
            )
        )

    if not documents:
        return {
            "query": query,
            "web_results": web_results,
            "documents_indexed": 0,
            "rag_analysis": None,
            "finnhub_news": finnhub_news,
        }

    vectorstore, chunks = build_research_index(documents)
    rag_analysis = answer_research_question(
        vectorstore,
        question=(
            f"Summarize the main bullish catalysts, bearish risks, and trend "
            f"inflections for {symbol} as of {today_utc()}."
        ),
        llm_model=llm_model,
    )
    return {
        "query": query,
        "web_results": web_results,
        "documents_indexed": len(chunks),
        "rag_analysis": rag_analysis,
        "finnhub_news": finnhub_news,
    }


def holdings_to_portfolio_snapshot(
    holdings: dict[str, float],
    market_data: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    position_values: dict[str, float] = {}
    for symbol, quantity in holdings.items():
        price = market_data.get(symbol, {}).get("snapshot", {}).get("price")
        if price is None:
            continue
        position_values[symbol] = round(float(quantity) * float(price), 2)

    total_value = round(sum(position_values.values()), 2)
    weights = {
        symbol: round(value / total_value, 4)
        for symbol, value in position_values.items()
        if total_value > 0
    }
    return {
        "position_values": position_values,
        "total_value": total_value,
        "weights": weights,
    }


def build_returns_frame(
    assets: list[dict[str, str]],
    period: str = "1y",
) -> pd.DataFrame:
    series_map: dict[str, pd.Series] = {}
    for asset in assets:
        symbol = asset["symbol"]
        asset_class = asset["asset_class"]
        price_history = get_price_history(symbol, asset_class=asset_class, period=period).copy()
        price_history.index = pd.to_datetime(price_history.index, utc=True)
        series_map[symbol] = price_history

    prices = pd.concat(series_map, axis=1).sort_index().ffill().dropna(how="all")
    prices = prices.dropna(axis=0, how="any")
    returns = prices.pct_change().dropna(how="any")
    if returns.empty:
        raise ValueError("Not enough aligned price history to optimize the portfolio.")
    return returns


def evaluate_weight_vector(
    weights: np.ndarray,
    returns_frame: pd.DataFrame,
    betas: np.ndarray,
) -> dict[str, float]:
    portfolio_returns = returns_frame.values @ weights
    annual_return_pct = float(portfolio_returns.mean() * 252 * 100)
    annual_volatility_pct = float(portfolio_returns.std() * np.sqrt(252) * 100)
    sharpe = annual_return_pct / annual_volatility_pct if annual_volatility_pct else -999.0
    var_95_pct = abs(float(np.quantile(portfolio_returns, 0.05)) * 100)
    beta = float(weights @ np.nan_to_num(betas, nan=1.0))
    return {
        "annual_return_pct": round(annual_return_pct, 2),
        "annual_volatility_pct": round(annual_volatility_pct, 2),
        "sharpe_proxy": round(sharpe, 3),
        "historical_var_95_pct": round(var_95_pct, 2),
        "beta_vs_benchmark": round(beta, 3),
    }


def optimize_portfolio(
    assets: list[dict[str, str]],
    quant_signals: dict[str, dict[str, Any]],
    risk_profile: str = "moderate",
    period: str = "1y",
    simulations: int = 4000,
) -> dict[str, Any]:
    settings = {
        "conservative": {"target_vol": 14.0, "max_weight": 0.25},
        "moderate": {"target_vol": 20.0, "max_weight": 0.35},
        "aggressive": {"target_vol": 30.0, "max_weight": 0.5},
    }
    profile = settings.get(risk_profile, settings["moderate"])
    returns_frame = build_returns_frame(assets, period=period)
    symbols = list(returns_frame.columns)
    betas = np.array(
        [
            safe_float(quant_signals.get(symbol, {}).get("beta_vs_benchmark")) or 1.0
            for symbol in symbols
        ],
        dtype=float,
    )
    signal_bonus = np.array(
        [
            max(0.0, float(quant_signals.get(symbol, {}).get("signal_score", 0)))
            for symbol in symbols
        ],
        dtype=float,
    )

    rng = np.random.default_rng(42)
    best_objective = -float("inf")
    best_weights = None
    best_metrics = None

    for _ in range(simulations):
        weights = rng.dirichlet(np.ones(len(symbols)))
        if float(weights.max()) > profile["max_weight"]:
            continue

        metrics = evaluate_weight_vector(weights, returns_frame, betas)
        objective = (
            metrics["sharpe_proxy"]
            + 0.10 * float(weights @ signal_bonus)
            - 0.06 * float(weights.max())
            - 0.04 * max(0.0, metrics["annual_volatility_pct"] - profile["target_vol"])
            - 0.03 * max(0.0, metrics["beta_vs_benchmark"] - 1.25)
        )
        if objective > best_objective:
            best_objective = objective
            best_weights = weights
            best_metrics = metrics

    if best_weights is None or best_metrics is None:
        raise ValueError("Portfolio optimization did not find a feasible allocation.")

    return {
        "risk_profile": risk_profile,
        "recommended_weights": {
            symbol: round(float(weight), 4)
            for symbol, weight in zip(symbols, best_weights)
        },
        "metrics": best_metrics,
        "simulations": simulations,
        "constraint_summary": profile,
    }


def render_fallback_report(state: dict[str, Any]) -> str:
    lines = [
        f"# Agentic Finance Report ({today_utc()})",
        "",
        f"Request: {state.get('user_request', 'n/a')}",
        f"Risk profile: {state.get('risk_profile', 'moderate')}",
        "",
        "## Asset Views",
    ]

    market_data = state.get("market_data", {})
    research = state.get("research", {})
    for symbol, payload in market_data.items():
        snapshot = payload.get("snapshot", {})
        quant = payload.get("quant", {})
        rag_summary = (
            research.get(symbol, {})
            .get("rag_analysis", {})
            .get("answer", "No research summary available.")
        )
        lines.extend(
            [
                f"### {symbol}",
                (
                    f"- Price: {snapshot.get('price')} | Signal: {quant.get('signal_label')} "
                    f"(score {quant.get('signal_score')}) | RSI: {quant.get('rsi_14')} | "
                    f"Vol: {quant.get('annual_volatility_pct')}% | VaR95: "
                    f"{quant.get('historical_var_95_pct')}%"
                ),
                f"- Trend summary: {rag_summary}",
            ]
        )

    optimizer = state.get("optimizer", {})
    recommended = optimizer.get("recommended", {})
    current_portfolio = optimizer.get("current_portfolio", {})
    lines.extend(
        [
            "",
            "## Portfolio Construction",
            (
                "- Current portfolio snapshot: "
                f"{json.dumps(to_python(current_portfolio), indent=2)}"
                if current_portfolio
                else "- No current portfolio supplied."
            ),
            (
                "- Recommended weights: "
                f"{json.dumps(to_python(recommended.get('recommended_weights', {})), indent=2)}"
            ),
            (
                "- Optimized metrics: "
                f"{json.dumps(to_python(recommended.get('metrics', {})), indent=2)}"
            ),
            "",
            "## Action Plan",
            "- Rebalance only when the live trend signal and research context stay aligned.",
            "- Re-check momentum, volatility, and new filings before adding exposure.",
            "- Validate sizing, liquidity, tax, and execution constraints before trading.",
        ]
    )
    return "\n".join(lines)


def build_committee_payload(state: FinanceAgentState) -> dict[str, Any]:
    market_payload = {}
    research_payload = {}
    for symbol, payload in state.get("market_data", {}).items():
        market_payload[symbol] = payload
        research_item = state.get("research", {}).get(symbol, {})
        research_payload[symbol] = {
            "query": research_item.get("query"),
            "documents_indexed": research_item.get("documents_indexed"),
            "rag_answer": (research_item.get("rag_analysis") or {}).get("answer"),
            "top_sources": (research_item.get("rag_analysis") or {}).get("sources", [])[:4],
            "top_web_results": research_item.get("web_results", [])[:3],
        }

    return {
        "date": today_utc(),
        "user_request": state.get("user_request"),
        "risk_profile": state.get("risk_profile"),
        "market_data": market_payload,
        "research": research_payload,
        "optimizer": state.get("optimizer", {}),
    }


def build_finance_agent(llm_model: ChatOpenAI | None = None):
    def market_data_node(state: FinanceAgentState) -> FinanceAgentState:
        equities = [
            asset["symbol"]
            for asset in state.get("assets", [])
            if asset["asset_class"] == "equity"
        ]
        cryptos = [
            asset["symbol"]
            for asset in state.get("assets", [])
            if asset["asset_class"] == "crypto"
        ]
        dataset = build_market_dataset(
            equity_tickers=equities,
            crypto_symbols=cryptos,
            benchmark=state.get("benchmark", "SPY"),
        )
        return {"market_data": dataset}

    def research_node(state: FinanceAgentState) -> FinanceAgentState:
        bundles = {}
        for asset in state.get("assets", []):
            bundles[asset["symbol"]] = build_research_bundle(
                asset["symbol"],
                asset["asset_class"],
                llm_model=llm_model,
            )
        return {"research": bundles}

    def optimizer_node(state: FinanceAgentState) -> FinanceAgentState:
        quant_signals = {
            symbol: payload.get("quant", {})
            for symbol, payload in state.get("market_data", {}).items()
        }
        recommended = optimize_portfolio(
            assets=state.get("assets", []),
            quant_signals=quant_signals,
            risk_profile=state.get("risk_profile", "moderate"),
        )
        current_portfolio = {}
        if state.get("portfolio"):
            current_portfolio = holdings_to_portfolio_snapshot(
                state["portfolio"],
                state.get("market_data", {}),
            )
        return {
            "optimizer": {
                "recommended": recommended,
                "current_portfolio": current_portfolio,
            }
        }

    def committee_node(state: FinanceAgentState) -> FinanceAgentState:
        if llm_model is None:
            return {"final_report": render_fallback_report(state)}

        payload = json.dumps(to_python(build_committee_payload(state)), indent=2)
        try:
            response = llm_model.invoke(
                [
                    SystemMessage(
                        content=(
                            "You are the investment committee for a systematic multi-asset "
                            "fund. Use only the supplied data. Write like a quant analyst, "
                            "not a generic chatbot. Provide: executive view, asset-by-asset "
                            "trading signals, portfolio changes, 30/90-day action plan, and "
                            "explicit risk and invalidation notes. Cite sources inline."
                        )
                    ),
                    HumanMessage(content=f"Structured research payload:\n{payload}"),
                ]
            )
            return {"final_report": response.content}
        except Exception as exc:
            if not should_fallback_from_llm(exc):
                raise
            fallback = render_fallback_report(state)
            return {
                "final_report": (
                    "LLM synthesis was unavailable for this run, so the report below "
                    "uses the deterministic quant-plus-RAG fallback.\n\n"
                    f"{fallback}"
                )
            }

    workflow = StateGraph(FinanceAgentState)
    workflow.add_node("market_data", market_data_node)
    workflow.add_node("research", research_node)
    workflow.add_node("optimizer", optimizer_node)
    workflow.add_node("committee", committee_node)
    workflow.add_edge(START, "market_data")
    workflow.add_edge("market_data", "research")
    workflow.add_edge("research", "optimizer")
    workflow.add_edge("optimizer", "committee")
    workflow.add_edge("committee", END)
    return workflow.compile()


def build_assets(
    equity_tickers: list[str] | None = None,
    crypto_symbols: list[str] | None = None,
) -> list[dict[str, str]]:
    equity_tickers = equity_tickers or []
    crypto_symbols = crypto_symbols or []
    return [
        *[
            {"symbol": ticker.upper(), "asset_class": "equity"}
            for ticker in equity_tickers
        ],
        *[
            {"symbol": symbol.upper(), "asset_class": "crypto"}
            for symbol in crypto_symbols
        ],
    ]


def run_finance_agent(
    user_request: str,
    equity_tickers: list[str] | None = None,
    crypto_symbols: list[str] | None = None,
    portfolio: dict[str, float] | None = None,
    risk_profile: str = "moderate",
    benchmark: str = "SPY",
    llm_model: ChatOpenAI | None = None,
) -> FinanceAgentState:
    graph = build_finance_agent(llm_model=llm_model)
    result = graph.invoke(
        {
            "user_request": user_request,
            "assets": build_assets(equity_tickers, crypto_symbols),
            "portfolio": portfolio or {},
            "risk_profile": risk_profile,
            "benchmark": benchmark,
        }
    )
    return to_python(result)
