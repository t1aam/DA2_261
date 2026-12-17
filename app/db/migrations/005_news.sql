CREATE TABLE IF NOT EXISTS market.news_cafef (
    ticker        VARCHAR   NOT NULL,
    url           VARCHAR   NOT NULL,
    published_at  TIMESTAMP NOT NULL,
    title         VARCHAR   NOT NULL,
    PRIMARY KEY (ticker, url)
);

CREATE TABLE IF NOT EXISTS market.events_vci (
    ticker       VARCHAR NOT NULL,
    id           VARCHAR NOT NULL,
    event_code   VARCHAR,
    public_date  DATE,
    action       VARCHAR,
    title        VARCHAR,
    PRIMARY KEY (ticker, id)
);

CREATE TABLE IF NOT EXISTS dss.news_labels (
    ticker         VARCHAR NOT NULL,
    url            VARCHAR NOT NULL,
    choice         VARCHAR NOT NULL,
    p_good         DOUBLE,
    p_bad          DOUBLE,
    model_version  VARCHAR,
    run_id         VARCHAR,
    labeled_at     TIMESTAMP DEFAULT current_timestamp,
    PRIMARY KEY (ticker, url)
);
