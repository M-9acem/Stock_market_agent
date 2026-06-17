import React, {
  startTransition,
  useDeferredValue,
  useEffect,
  useState
} from "react";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "";
const BOOTSTRAP_TIMEOUT_MS = 6000;

const EMPTY_FORM = {
  userRequest:
    "Act as a quantitative strategist and portfolio manager. Analyze the current market trend, major catalysts, downside risks, and risk-adjusted allocation for this watchlist. Give actionable trading signals with natural-language explanations and a 30/90-day plan.",
  equityTickers: "AAPL, MSFT, NVDA, AMZN",
  cryptoSymbols: "BTC, ETH",
  benchmark: "SPY",
  riskProfile: "moderate",
  useLlm: true,
  portfolio: [
    { symbol: "AAPL", quantity: "50" },
    { symbol: "MSFT", quantity: "30" },
    { symbol: "NVDA", quantity: "15" },
    { symbol: "AMZN", quantity: "10" }
  ]
};

function parseSymbols(rawValue) {
  return rawValue
    .split(",")
    .map((value) => value.trim().toUpperCase())
    .filter(Boolean);
}

function normalizePortfolio(rows) {
  return rows
    .map((row) => ({
      symbol: row.symbol.trim().toUpperCase(),
      quantity: Number(row.quantity)
    }))
    .filter((row) => row.symbol && Number.isFinite(row.quantity) && row.quantity > 0);
}

function formatPercent(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "n/a";
  }
  return `${Number(value).toFixed(2)}%`;
}

function formatMoney(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "n/a";
  }
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 2
  }).format(Number(value));
}

function signalTone(signal) {
  if (signal === "bullish") {
    return "bullish";
  }
  if (signal === "bearish") {
    return "bearish";
  }
  return "neutral";
}

async function fetchJson(path, timeoutMs = BOOTSTRAP_TIMEOUT_MS) {
  const controller = new AbortController();
  const timeoutId = window.setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetch(`${API_BASE_URL}${path}`, {
      signal: controller.signal
    });

    if (!response.ok) {
      throw new Error(`Request failed for ${path}.`);
    }

    return await response.json();
  } catch (error) {
    if (error.name === "AbortError") {
      throw new Error(
        "The backend is taking too long to respond. Start the FastAPI server and try again."
      );
    }
    throw error;
  } finally {
    window.clearTimeout(timeoutId);
  }
}

function App() {
  const [form, setForm] = useState(EMPTY_FORM);
  const [runtime, setRuntime] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const deferredReport = useDeferredValue(result?.analysis?.final_report ?? "");

  useEffect(() => {
    let ignore = false;

    async function bootstrap() {
      try {
        const [runtimePayload, demoPayload] = await Promise.all([
          fetchJson("/api/runtime"),
          fetchJson("/api/demo")
        ]);

        if (ignore) {
          return;
        }

        setRuntime(runtimePayload);
        setForm({
          userRequest: demoPayload.user_request,
          equityTickers: demoPayload.equity_tickers.join(", "),
          cryptoSymbols: demoPayload.crypto_symbols.join(", "),
          benchmark: demoPayload.benchmark,
          riskProfile: demoPayload.risk_profile,
          useLlm: demoPayload.use_llm,
          portfolio: demoPayload.portfolio.map((holding) => ({
            symbol: holding.symbol,
            quantity: String(holding.quantity)
          }))
        });
      } catch (loadError) {
        if (!ignore) {
          setError(
            loadError?.message ||
              "The frontend could not reach the backend bootstrap endpoints."
          );
        }
      }
    }

    bootstrap();

    return () => {
      ignore = true;
    };
  }, []);

  function updateField(field, value) {
    setForm((current) => ({
      ...current,
      [field]: value
    }));
  }

  function updateHolding(index, field, value) {
    setForm((current) => ({
      ...current,
      portfolio: current.portfolio.map((holding, holdingIndex) =>
        holdingIndex === index ? { ...holding, [field]: value } : holding
      )
    }));
  }

  function addHoldingRow() {
    setForm((current) => ({
      ...current,
      portfolio: [...current.portfolio, { symbol: "", quantity: "" }]
    }));
  }

  function removeHoldingRow(index) {
    setForm((current) => ({
      ...current,
      portfolio: current.portfolio.filter((_, holdingIndex) => holdingIndex !== index)
    }));
  }

  async function runAnalysis(event) {
    event.preventDefault();
    setLoading(true);
    setError("");

    const payload = {
      user_request: form.userRequest,
      equity_tickers: parseSymbols(form.equityTickers),
      crypto_symbols: parseSymbols(form.cryptoSymbols),
      portfolio: normalizePortfolio(form.portfolio),
      risk_profile: form.riskProfile,
      benchmark: form.benchmark.trim().toUpperCase(),
      use_llm: form.useLlm
    };

    try {
      const response = await fetch(`${API_BASE_URL}/api/analyze`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify(payload)
      });

      const responseBody = await response.json();
      if (!response.ok) {
        throw new Error(responseBody.detail || "The backend analysis request failed.");
      }

      startTransition(() => {
        setRuntime(responseBody.runtime);
        setResult(responseBody);
      });
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setLoading(false);
    }
  }

  const assets = Object.entries(result?.analysis?.market_data ?? {});
  const recommendedWeights =
    result?.analysis?.optimizer?.recommended?.recommended_weights ?? {};
  const optimizedMetrics = result?.analysis?.optimizer?.recommended?.metrics ?? {};
  const currentPortfolio =
    result?.analysis?.optimizer?.current_portfolio?.weights ?? {};

  return (
    <div className="app-shell">
      <div className="bg-orb bg-orb-left" />
      <div className="bg-orb bg-orb-right" />

      <header className="hero">
        <div className="hero-copy">
          <p className="eyebrow">Agentic Finance Desk</p>
          <h1>Quant-grade market narratives with a live portfolio cockpit.</h1>
          <p className="hero-text">
            This UI fronts the FastAPI finance agent so we can blend trend
            signals, filing retrieval, web research, and allocation logic in one
            place.
          </p>
        </div>

        <div className="hero-runtime panel">
          <p className="panel-label">Runtime</p>
          <div className="runtime-grid">
            <Stat label="Date" value={runtime?.today_utc ?? "loading"} />
            <Stat label="LLM" value={runtime?.llm_loaded ? "enabled" : "fallback"} />
            <Stat label="Provider" value={runtime?.provider ?? "none"} />
            <Stat label="Model" value={runtime?.model ?? "deterministic mode"} />
          </div>
        </div>
      </header>

      <main className="layout">
        <section className="panel control-panel">
          <div className="panel-heading">
            <div>
              <p className="panel-label">Mission Control</p>
              <h2>Configure the analysis brief</h2>
            </div>
            <button
              type="button"
              className="ghost-button"
              onClick={() => {
                setForm(EMPTY_FORM);
                setError("");
              }}
            >
              Reset
            </button>
          </div>

          <form className="analysis-form" onSubmit={runAnalysis}>
            <label className="field field-wide">
              <span>Investment brief</span>
              <textarea
                value={form.userRequest}
                onChange={(event) => updateField("userRequest", event.target.value)}
                rows={5}
              />
            </label>

            <label className="field">
              <span>Equity watchlist</span>
              <input
                value={form.equityTickers}
                onChange={(event) => updateField("equityTickers", event.target.value)}
                placeholder="AAPL, MSFT, NVDA"
              />
            </label>

            <label className="field">
              <span>Crypto watchlist</span>
              <input
                value={form.cryptoSymbols}
                onChange={(event) => updateField("cryptoSymbols", event.target.value)}
                placeholder="BTC, ETH"
              />
            </label>

            <label className="field">
              <span>Benchmark</span>
              <input
                value={form.benchmark}
                onChange={(event) => updateField("benchmark", event.target.value)}
              />
            </label>

            <label className="field">
              <span>Risk profile</span>
              <select
                value={form.riskProfile}
                onChange={(event) => updateField("riskProfile", event.target.value)}
              >
                <option value="conservative">Conservative</option>
                <option value="moderate">Moderate</option>
                <option value="aggressive">Aggressive</option>
              </select>
            </label>

            <label className="field toggle-field">
              <span>Use LLM synthesis if configured</span>
              <button
                type="button"
                className={`toggle ${form.useLlm ? "toggle-on" : ""}`}
                onClick={() => updateField("useLlm", !form.useLlm)}
              >
                <span />
              </button>
            </label>

            <div className="field-wide">
              <div className="portfolio-header">
                <span>Current holdings</span>
                <button type="button" className="ghost-button" onClick={addHoldingRow}>
                  Add row
                </button>
              </div>

              <div className="portfolio-table">
                {form.portfolio.map((holding, index) => (
                  <div className="portfolio-row" key={`${holding.symbol}-${index}`}>
                    <input
                      value={holding.symbol}
                      onChange={(event) =>
                        updateHolding(index, "symbol", event.target.value)
                      }
                      placeholder="Ticker"
                    />
                    <input
                      value={holding.quantity}
                      onChange={(event) =>
                        updateHolding(index, "quantity", event.target.value)
                      }
                      placeholder="Shares"
                      inputMode="decimal"
                    />
                    <button
                      type="button"
                      className="ghost-button compact"
                      onClick={() => removeHoldingRow(index)}
                    >
                      Remove
                    </button>
                  </div>
                ))}
              </div>
            </div>

            <div className="form-actions">
              <button type="submit" className="primary-button" disabled={loading}>
                {loading ? "Running analysis..." : "Run live analysis"}
              </button>
              <p className="helper-text">
                The backend calls live market, web, and SEC sources. If no LLM key
                is loaded, you still get the deterministic quant-plus-RAG report.
              </p>
            </div>
          </form>
        </section>

        <section className="results-column">
          {error ? (
            <div className="panel error-panel">
              <p className="panel-label">Backend error</p>
              <p>{error}</p>
            </div>
          ) : null}

          <div className="panel">
            <div className="panel-heading">
              <div>
                <p className="panel-label">Signal Board</p>
                <h2>Asset-by-asset readout</h2>
              </div>
              <span className="muted">
                {assets.length ? `${assets.length} assets analyzed` : "No live analysis yet"}
              </span>
            </div>

            <div className="asset-grid">
              {assets.length ? (
                assets.map(([symbol, payload]) => (
                  <article className="asset-card" key={symbol}>
                    <div className="asset-header">
                      <div>
                        <h3>{symbol}</h3>
                        <p>{payload.snapshot?.name ?? payload.snapshot?.asset_class}</p>
                      </div>
                      <span className={`signal-pill ${signalTone(payload.quant?.signal_label)}`}>
                        {payload.quant?.signal_label ?? "n/a"}
                      </span>
                    </div>

                    <div className="metric-list">
                      <MetricRow label="Price" value={formatMoney(payload.snapshot?.price)} />
                      <MetricRow
                        label="1M momentum"
                        value={formatPercent(payload.quant?.momentum_1m_pct)}
                      />
                      <MetricRow
                        label="Volatility"
                        value={formatPercent(payload.quant?.annual_volatility_pct)}
                      />
                      <MetricRow
                        label="VaR 95"
                        value={formatPercent(payload.quant?.historical_var_95_pct)}
                      />
                      <MetricRow label="RSI 14" value={payload.quant?.rsi_14 ?? "n/a"} />
                      <MetricRow label="Beta" value={payload.quant?.beta_vs_benchmark ?? "n/a"} />
                    </div>
                  </article>
                ))
              ) : (
                <div className="empty-state">
                  <p>Run the analysis to populate market signals, risk metrics, and pricing.</p>
                </div>
              )}
            </div>
          </div>

          <div className="panel allocation-panel">
            <div className="panel-heading">
              <div>
                <p className="panel-label">Allocator</p>
                <h2>Current vs recommended weights</h2>
              </div>
            </div>

            <div className="allocation-grid">
              <article className="allocation-card">
                <h3>Current book</h3>
                <WeightList weights={currentPortfolio} />
              </article>
              <article className="allocation-card">
                <h3>Recommended book</h3>
                <WeightList weights={recommendedWeights} />
              </article>
              <article className="allocation-card metrics-card">
                <h3>Optimized risk metrics</h3>
                <MetricRow
                  label="Annual return"
                  value={formatPercent(optimizedMetrics.annual_return_pct)}
                />
                <MetricRow
                  label="Annual vol"
                  value={formatPercent(optimizedMetrics.annual_volatility_pct)}
                />
                <MetricRow
                  label="Sharpe proxy"
                  value={optimizedMetrics.sharpe_proxy ?? "n/a"}
                />
                <MetricRow
                  label="Beta"
                  value={optimizedMetrics.beta_vs_benchmark ?? "n/a"}
                />
                <MetricRow
                  label="VaR 95"
                  value={formatPercent(optimizedMetrics.historical_var_95_pct)}
                />
              </article>
            </div>
          </div>

          <div className="panel report-panel">
            <div className="panel-heading">
              <div>
                <p className="panel-label">Investment Committee</p>
                <h2>Detailed analysis output</h2>
              </div>
            </div>

            <pre className="report-body">
              {deferredReport ||
                "The report will appear here after you submit a backend analysis run."}
            </pre>
          </div>
        </section>
      </main>
    </div>
  );
}

function Stat({ label, value }) {
  return (
    <div className="stat-card">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function MetricRow({ label, value }) {
  return (
    <div className="metric-row">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function WeightList({ weights }) {
  const entries = Object.entries(weights || {});
  if (!entries.length) {
    return <p className="muted">No weights yet.</p>;
  }

  return (
    <div className="weight-list">
      {entries.map(([symbol, weight]) => (
        <div className="weight-row" key={symbol}>
          <span>{symbol}</span>
          <div>
            <div className="weight-bar">
              <span style={{ width: `${Number(weight) * 100}%` }} />
            </div>
            <strong>{formatPercent(Number(weight) * 100)}</strong>
          </div>
        </div>
      ))}
    </div>
  );
}

export default App;
