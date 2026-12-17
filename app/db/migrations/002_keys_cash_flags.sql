SELECT CASE WHEN (SELECT COUNT(*) FROM dss.rule_events) + (SELECT COUNT(*) FROM dss.orders)
                 + (SELECT COUNT(*) FROM dss.approvals) + (SELECT COUNT(*) FROM dss.narrations)
                 + (SELECT COUNT(*) FROM market.ingestion_log) > 0
            THEN error('002 dừng: bảng cần dựng lại đang có dữ liệu, hãy sao lưu/di chuyển thủ công rồi chạy lại')
            ELSE 1 END;

DROP TABLE dss.rule_events;
CREATE TABLE dss.rule_events (
    run_id     VARCHAR NOT NULL,
    date       DATE    NOT NULL,
    seq        INTEGER NOT NULL,
    rule_id    VARCHAR NOT NULL,
    severity   VARCHAR,
    candidate  VARCHAR,
    message    VARCHAR,
    PRIMARY KEY (run_id, date, seq)
);

DROP TABLE dss.orders;
CREATE TABLE dss.orders (
    run_id     VARCHAR NOT NULL,
    date       DATE    NOT NULL,
    ticker     VARCHAR NOT NULL,
    side       VARCHAR CHECK (side IN ('BUY', 'SELL')),
    shares     BIGINT,
    est_value  DOUBLE,
    PRIMARY KEY (run_id, date, ticker)
);

DROP TABLE dss.approvals;
CREATE TABLE dss.approvals (
    run_id       VARCHAR NOT NULL,
    user_id      VARCHAR NOT NULL,
    decision     VARCHAR,
    approved_at  TIMESTAMP DEFAULT current_timestamp,
    note         VARCHAR,
    PRIMARY KEY (run_id, user_id)
);

DROP TABLE dss.narrations;
CREATE TABLE dss.narrations (
    run_id      VARCHAR NOT NULL,
    text        VARCHAR,
    model       VARCHAR NOT NULL,
    created_at  TIMESTAMP DEFAULT current_timestamp,
    PRIMARY KEY (run_id, model)
);

DROP TABLE market.ingestion_log;
CREATE TABLE market.ingestion_log (
    run_id       VARCHAR NOT NULL,
    mode         VARCHAR CHECK (mode IN ('full', 'incremental')),
    ticker       VARCHAR NOT NULL DEFAULT '*',
    rows         BIGINT,
    status       VARCHAR,
    error        VARCHAR,
    started_at   TIMESTAMP,
    finished_at  TIMESTAMP,
    PRIMARY KEY (run_id, ticker)
);

CREATE TABLE dss.cash (
    user_id  VARCHAR NOT NULL,
    date     DATE    NOT NULL,
    cash     DOUBLE,
    PRIMARY KEY (user_id, date)
);
ALTER TABLE dss.holdings ADD COLUMN unsettled BIGINT DEFAULT 0;

ALTER TABLE dss.decisions ADD COLUMN needs_review BOOLEAN DEFAULT FALSE;
ALTER TABLE dss.decisions ADD COLUMN alert BOOLEAN DEFAULT FALSE;
ALTER TABLE dss.decisions ADD COLUMN reasons JSON;
