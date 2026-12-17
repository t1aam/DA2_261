CREATE SCHEMA IF NOT EXISTS market;
CREATE SCHEMA IF NOT EXISTS model;
CREATE SCHEMA IF NOT EXISTS dss;

CREATE TABLE market.tickers (
    ticker      VARCHAR PRIMARY KEY,
    name        VARCHAR,
    exchange    VARCHAR,
    icb_sector  VARCHAR
);

CREATE TABLE market.vn30_membership (
    ticker      VARCHAR NOT NULL,
    valid_from  DATE    NOT NULL,
    valid_to    DATE,
    PRIMARY KEY (ticker, valid_from)
);

CREATE TABLE market.prices_daily (
    ticker        VARCHAR NOT NULL,
    date          DATE    NOT NULL,
    open          DOUBLE,
    high          DOUBLE,
    low           DOUBLE,
    close         DOUBLE,
    adj_close     DOUBLE,
    volume        BIGINT,
    quality_flag  VARCHAR DEFAULT 'OK',
    source        VARCHAR DEFAULT 'VCI',
    ingested_at   TIMESTAMP DEFAULT current_timestamp,
    PRIMARY KEY (ticker, date)
);

CREATE TABLE market.index_daily (
    index_code  VARCHAR NOT NULL CHECK (index_code IN ('VNINDEX', 'VN30')),
    date        DATE    NOT NULL,
    close       DOUBLE,
    volume      BIGINT,
    PRIMARY KEY (index_code, date)
);

CREATE TABLE market.market_cap (
    ticker      VARCHAR NOT NULL,
    date        DATE    NOT NULL,
    market_cap  DOUBLE,
    free_float  DOUBLE,
    PRIMARY KEY (ticker, date)
);

CREATE TABLE market.ingestion_log (
    run_id       VARCHAR NOT NULL,
    mode         VARCHAR CHECK (mode IN ('full', 'incremental')),
    ticker       VARCHAR,
    rows         BIGINT,
    status       VARCHAR,
    error        VARCHAR,
    started_at   TIMESTAMP,
    finished_at  TIMESTAMP
);

CREATE VIEW model.returns_daily AS
SELECT ticker, date,
       LN(adj_close / LAG(adj_close) OVER (PARTITION BY ticker ORDER BY date)) AS ret
FROM market.prices_daily;

CREATE TABLE model.features (
    ticker               VARCHAR NOT NULL,
    date                 DATE    NOT NULL,
    feature_set_version  VARCHAR NOT NULL,
    features             JSON,
    PRIMARY KEY (ticker, date, feature_set_version)
);

CREATE TABLE model.views (
    run_id          VARCHAR NOT NULL,
    rebalance_date  DATE    NOT NULL,
    ticker          VARCHAR NOT NULL,
    q               DOUBLE,
    omega           DOUBLE,
    skill           DOUBLE,
    kept            BOOLEAN,
    model           VARCHAR CHECK (model IN ('B3', 'B4')),
    PRIMARY KEY (run_id, rebalance_date, ticker, model)
);

CREATE TABLE model.bl_posterior (
    run_id          VARCHAR NOT NULL,
    rebalance_date  DATE    NOT NULL,
    tickers         VARCHAR[],
    mu_bl           DOUBLE[],
    sigma_path      VARCHAR,
    PRIMARY KEY (run_id, rebalance_date)
);

CREATE TABLE model.candidates (
    run_id             VARCHAR NOT NULL,
    rebalance_date     DATE    NOT NULL,
    name               VARCHAR NOT NULL,
    weights            DOUBLE[],
    metrics            JSON,
    passed_hard_rules  BOOLEAN,
    PRIMARY KEY (run_id, rebalance_date, name)
);

CREATE TABLE model.model_registry (
    model_id       VARCHAR PRIMARY KEY,
    type           VARCHAR,
    train_end      DATE,
    params         JSON,
    artifact_path  VARCHAR,
    metrics        JSON
);

CREATE TABLE dss.runs (
    run_id      VARCHAR PRIMARY KEY,
    created_at  TIMESTAMP DEFAULT current_timestamp,
    mode        VARCHAR CHECK (mode IN ('backtest', 'live')),
    config      JSON,
    git_commit  VARCHAR
);

CREATE TABLE dss.settings (
    user_id  VARCHAR PRIMARY KEY,
    profile  VARCHAR,
    risk_lambda  DOUBLE,
    w_max    DOUBLE,
    g_max    DOUBLE,
    capital  DOUBLE
);

CREATE TABLE dss.holdings (
    user_id   VARCHAR NOT NULL,
    date      DATE    NOT NULL,
    ticker    VARCHAR NOT NULL,
    shares    BIGINT,
    avg_cost  DOUBLE,
    PRIMARY KEY (user_id, date, ticker)
);

CREATE TABLE dss.rule_events (
    run_id     VARCHAR NOT NULL,
    date       DATE    NOT NULL,
    rule_id    VARCHAR NOT NULL,
    severity   VARCHAR,
    candidate  VARCHAR,
    message    VARCHAR
);

CREATE TABLE dss.jev_calls (
    call_id            VARCHAR PRIMARY KEY,
    run_id             VARCHAR,
    date               DATE,
    model_version      VARCHAR,
    questions_version  VARCHAR,
    state_hash         VARCHAR,
    state              JSON,
    answers            JSON,
    latency_ms         DOUBLE,
    input_tokens       BIGINT,
    output_tokens      BIGINT,
    usd                DOUBLE,
    status             VARCHAR,
    cache_hit          BOOLEAN
);
CREATE INDEX jev_calls_state_hash ON dss.jev_calls (state_hash);

CREATE TABLE dss.decisions (
    run_id         VARCHAR NOT NULL,
    date           DATE    NOT NULL,
    judge_status   VARCHAR,
    action         VARCHAR,
    portfolio      VARCHAR,
    source         VARCHAR CHECK (source IN ('JEV', 'RULES', 'BLOCKED')),
    final_weights  DOUBLE[],
    PRIMARY KEY (run_id, date)
);

CREATE TABLE dss.orders (
    run_id     VARCHAR NOT NULL,
    date       DATE    NOT NULL,
    ticker     VARCHAR NOT NULL,
    side       VARCHAR CHECK (side IN ('BUY', 'SELL')),
    shares     BIGINT,
    est_value  DOUBLE
);

CREATE TABLE dss.approvals (
    run_id       VARCHAR NOT NULL,
    user_id      VARCHAR,
    decision     VARCHAR,
    approved_at  TIMESTAMP DEFAULT current_timestamp,
    note         VARCHAR
);

CREATE TABLE dss.narrations (
    run_id      VARCHAR NOT NULL,
    text        VARCHAR,
    model       VARCHAR,
    created_at  TIMESTAMP DEFAULT current_timestamp
);

CREATE TABLE dss.backtest_results (
    run_id    VARCHAR NOT NULL,
    strategy  VARCHAR NOT NULL,
    date      DATE    NOT NULL,
    nav       DOUBLE,
    turnover  DOUBLE,
    cost      DOUBLE,
    PRIMARY KEY (run_id, strategy, date)
);

CREATE TABLE dss.backtest_metrics (
    run_id    VARCHAR NOT NULL,
    strategy  VARCHAR NOT NULL,
    metrics   JSON,
    PRIMARY KEY (run_id, strategy)
);
