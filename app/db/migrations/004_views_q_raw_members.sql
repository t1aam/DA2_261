ALTER TABLE model.views ADD COLUMN q_raw DOUBLE;

CREATE TABLE model.views_members (
    run_id          VARCHAR NOT NULL,
    rebalance_date  DATE    NOT NULL,
    ticker          VARCHAR NOT NULL,
    model           VARCHAR CHECK (model IN ('B3', 'B4')),
    seed            INTEGER NOT NULL,
    q_raw           DOUBLE,
    PRIMARY KEY (run_id, rebalance_date, ticker, model, seed)
);
