-- MNQ Probability Engine — PostgreSQL schema (v1)
-- Loaded automatically by docker-compose on first start of an empty volume.
-- All timestamps are UTC (timestamptz). Money in USD numeric(14,2). Prices numeric(12,2).

BEGIN;

CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- ---------------------------------------------------------------- reference
CREATE TABLE instruments (
    id              serial PRIMARY KEY,
    root            text        NOT NULL,              -- 'MNQ'
    symbol          text        NOT NULL UNIQUE,       -- 'MNQZ6'
    tick_size       numeric(8,4) NOT NULL,             -- 0.25
    tick_value      numeric(8,4) NOT NULL,             -- 0.50
    point_value     numeric(8,4) NOT NULL,             -- 2.00
    expiry          date,
    is_front        boolean     NOT NULL DEFAULT false,
    created_at      timestamptz NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------- market data
CREATE TABLE ticks (
    instrument_id   int         NOT NULL REFERENCES instruments(id),
    ts              timestamptz NOT NULL,              -- exchange time
    recv_ts         timestamptz NOT NULL,              -- local receive time
    price           numeric(12,2) NOT NULL,
    size            int         NOT NULL CHECK (size >= 0),
    aggressor       smallint,                          -- 1 buy, -1 sell, NULL unknown
    seq             bigint,
    PRIMARY KEY (instrument_id, ts, seq)
) PARTITION BY RANGE (ts);

CREATE TABLE quotes (
    instrument_id   int         NOT NULL REFERENCES instruments(id),
    ts              timestamptz NOT NULL,
    recv_ts         timestamptz NOT NULL,
    bid             numeric(12,2),
    bid_size        int,
    ask             numeric(12,2),
    ask_size        int,
    CHECK (bid IS NULL OR ask IS NULL OR bid <= ask),
    PRIMARY KEY (instrument_id, ts)
) PARTITION BY RANGE (ts);

CREATE TABLE bars_1m (
    instrument_id   int         NOT NULL REFERENCES instruments(id),
    ts              timestamptz NOT NULL,              -- bar open time
    open            numeric(12,2) NOT NULL,
    high            numeric(12,2) NOT NULL,
    low             numeric(12,2) NOT NULL,
    close           numeric(12,2) NOT NULL,
    volume          bigint      NOT NULL CHECK (volume >= 0),
    source          text        NOT NULL,              -- 'tradovate' | 'import:<vendor>'
    CHECK (high >= low AND high >= open AND high >= close AND low <= open AND low <= close),
    PRIMARY KEY (instrument_id, ts)
) PARTITION BY RANGE (ts);

-- Default partitions so inserts never fail; monthly partitions are created by the storage layer.
CREATE TABLE ticks_default   PARTITION OF ticks   DEFAULT;
CREATE TABLE quotes_default  PARTITION OF quotes  DEFAULT;
CREATE TABLE bars_1m_default PARTITION OF bars_1m DEFAULT;

CREATE TABLE dom_snapshots (
    instrument_id   int         NOT NULL REFERENCES instruments(id),
    ts              timestamptz NOT NULL,
    bids            jsonb       NOT NULL,              -- [[price,size],...]
    asks            jsonb       NOT NULL,
    PRIMARY KEY (instrument_id, ts)
);

CREATE TABLE data_gaps (
    id              bigserial PRIMARY KEY,
    instrument_id   int         NOT NULL REFERENCES instruments(id),
    stream          text        NOT NULL,              -- 'bars_1m' | 'ticks' | 'quotes'
    gap_start       timestamptz NOT NULL,
    gap_end         timestamptz NOT NULL,
    backfilled      boolean     NOT NULL DEFAULT false,
    detected_at     timestamptz NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------- models & features
CREATE TABLE model_versions (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name            text        NOT NULL,              -- 'beta_baseline' | 'xgb_v3' ...
    model_type      text        NOT NULL,
    params          jsonb       NOT NULL,
    params_hash     text        NOT NULL,
    train_start     timestamptz,
    train_end       timestamptz,
    oos_metrics     jsonb,                             -- log-loss, brier, EV_lo, ...
    status          text        NOT NULL DEFAULT 'candidate'
                    CHECK (status IN ('candidate','approved','deployed','retired','rejected')),
    created_at      timestamptz NOT NULL DEFAULT now(),
    UNIQUE (name, params_hash)
);

CREATE TABLE feature_snapshots (
    id              bigserial PRIMARY KEY,
    instrument_id   int         NOT NULL REFERENCES instruments(id),
    ts              timestamptz NOT NULL,
    features        jsonb       NOT NULL,              -- atr, ewma_vol, vr_z, er, trend_t, ...
    regime          text        NOT NULL,
    vol_bucket      text        NOT NULL,
    is_stale        boolean     NOT NULL DEFAULT false
);
CREATE INDEX ON feature_snapshots (instrument_id, ts);

CREATE TABLE setup_stats (
    id              bigserial PRIMARY KEY,
    model_version_id uuid       NOT NULL REFERENCES model_versions(id),
    setup_key       text        NOT NULL,
    alpha           double precision NOT NULL,
    beta            double precision NOT NULL,
    n_obs           int         NOT NULL,
    p_mean          double precision NOT NULL,
    p_lo            double precision NOT NULL,
    ev_mean         numeric(14,2) NOT NULL,
    ev_lo           numeric(14,2) NOT NULL,
    updated_at      timestamptz NOT NULL DEFAULT now(),
    UNIQUE (model_version_id, setup_key)
);

-- ---------------------------------------------------------------- decisions & execution
CREATE TABLE decisions (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    ts              timestamptz NOT NULL,
    mode            text        NOT NULL CHECK (mode IN ('backtest','paper','live')),
    instrument_id   int         NOT NULL REFERENCES instruments(id),
    action          text        NOT NULL CHECK (action IN ('LONG','SHORT','NO_TRADE','CLOSE_POSITION')),
    setup_key       text,
    model_version_id uuid       REFERENCES model_versions(id),
    feature_snapshot_id bigint  REFERENCES feature_snapshots(id),
    p_long          double precision,
    p_short         double precision,
    ev              numeric(14,2),
    ev_lo           numeric(14,2),
    contracts       int,
    risk_verdict    jsonb,
    explanation     jsonb       NOT NULL,              -- reasons[] + all metrics
    backtest_run_id uuid
);
CREATE INDEX ON decisions (ts);

CREATE TABLE orders (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    decision_id     uuid        REFERENCES decisions(id),
    cl_ord_id       text        NOT NULL UNIQUE,       -- idempotency key
    broker_order_id text        UNIQUE,
    parent_order_id uuid        REFERENCES orders(id), -- bracket children
    role            text        NOT NULL CHECK (role IN ('entry','stop','target','flatten')),
    side            text        NOT NULL CHECK (side IN ('BUY','SELL')),
    order_type      text        NOT NULL CHECK (order_type IN ('MARKET','LIMIT','STOP','STOP_LIMIT')),
    qty             int         NOT NULL CHECK (qty > 0),
    limit_price     numeric(12,2),
    stop_price      numeric(12,2),
    status          text        NOT NULL,              -- PENDING_SUBMIT, WORKING, PARTIAL, FILLED, CANCELLED, REJECTED, UNKNOWN
    filled_qty      int         NOT NULL DEFAULT 0,
    mode            text        NOT NULL CHECK (mode IN ('backtest','paper','live')),
    created_at      timestamptz NOT NULL DEFAULT now(),
    updated_at      timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE order_events (
    id              bigserial PRIMARY KEY,
    order_id        uuid        NOT NULL REFERENCES orders(id),
    ts              timestamptz NOT NULL,
    event           text        NOT NULL,
    payload         jsonb       NOT NULL               -- raw broker message
);

CREATE TABLE fills (
    id              bigserial PRIMARY KEY,
    order_id        uuid        NOT NULL REFERENCES orders(id),
    broker_fill_id  text        UNIQUE,
    ts              timestamptz NOT NULL,
    qty             int         NOT NULL CHECK (qty > 0),
    price           numeric(12,2) NOT NULL,
    commission      numeric(14,2) NOT NULL DEFAULT 0
);

CREATE TABLE positions (
    id              bigserial PRIMARY KEY,
    ts              timestamptz NOT NULL,
    instrument_id   int         NOT NULL REFERENCES instruments(id),
    net_qty         int         NOT NULL,
    avg_price       numeric(12,2),
    source          text        NOT NULL CHECK (source IN ('broker','internal')),
    mode            text        NOT NULL
);

CREATE TABLE trades (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    decision_id     uuid        REFERENCES decisions(id),
    entry_order_id  uuid        REFERENCES orders(id),
    exit_order_id   uuid        REFERENCES orders(id),
    side            text        NOT NULL CHECK (side IN ('LONG','SHORT')),
    qty             int         NOT NULL,
    entry_ts        timestamptz NOT NULL,
    entry_price     numeric(12,2) NOT NULL,
    exit_ts         timestamptz,
    exit_price      numeric(12,2),
    exit_reason     text,                              -- TP, SL, TIMEOUT, FLATTEN, KILL
    pnl_gross       numeric(14,2),
    costs           numeric(14,2),
    pnl_net         numeric(14,2),
    mae_points      numeric(12,2),
    mfe_points      numeric(12,2),
    mode            text        NOT NULL,
    backtest_run_id uuid
);

-- ---------------------------------------------------------------- risk & audit
CREATE TABLE risk_snapshots (
    id              bigserial PRIMARY KEY,
    ts              timestamptz NOT NULL,
    equity          numeric(14,2) NOT NULL,
    peak_equity     numeric(14,2) NOT NULL,
    daily_pnl       numeric(14,2) NOT NULL,
    remaining_daily numeric(14,2) NOT NULL,
    drawdown        numeric(14,2) NOT NULL,
    consecutive_losses int      NOT NULL,
    open_contracts  int         NOT NULL,
    kill_switch     boolean     NOT NULL,
    execution_uncertain boolean NOT NULL,
    details         jsonb
);

CREATE TABLE system_events (
    id              bigserial PRIMARY KEY,
    ts              timestamptz NOT NULL DEFAULT now(),
    level           text        NOT NULL CHECK (level IN ('DEBUG','INFO','WARN','ERROR','CRITICAL')),
    category        text        NOT NULL,              -- mode_change, kill_switch, reconnect, reconcile_diff, ...
    message         text        NOT NULL,
    payload         jsonb
);
CREATE INDEX ON system_events (ts);

-- ---------------------------------------------------------------- research
CREATE TABLE backtest_runs (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    created_at      timestamptz NOT NULL DEFAULT now(),
    config          jsonb       NOT NULL,
    data_start      timestamptz NOT NULL,
    data_end        timestamptz NOT NULL,
    is_walk_forward boolean     NOT NULL,
    n_configs_tried int         NOT NULL DEFAULT 1,    -- for deflated significance
    metrics         jsonb,
    git_commit      text
);

CREATE TABLE monte_carlo_runs (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    backtest_run_id uuid        REFERENCES backtest_runs(id),
    created_at      timestamptz NOT NULL DEFAULT now(),
    config          jsonb       NOT NULL,
    results         jsonb       NOT NULL
);

-- Append-only audit protection: forbid UPDATE/DELETE on audit tables.
CREATE OR REPLACE FUNCTION forbid_mutation() RETURNS trigger AS $$
BEGIN
    RAISE EXCEPTION 'table % is append-only', TG_TABLE_NAME;
END; $$ LANGUAGE plpgsql;

CREATE TRIGGER system_events_append_only BEFORE UPDATE OR DELETE ON system_events
    FOR EACH ROW EXECUTE FUNCTION forbid_mutation();
CREATE TRIGGER order_events_append_only BEFORE UPDATE OR DELETE ON order_events
    FOR EACH ROW EXECUTE FUNCTION forbid_mutation();
CREATE TRIGGER decisions_append_only BEFORE UPDATE OR DELETE ON decisions
    FOR EACH ROW EXECUTE FUNCTION forbid_mutation();

INSERT INTO instruments (root, symbol, tick_size, tick_value, point_value, is_front)
VALUES ('MNQ', 'MNQZ6', 0.25, 0.50, 2.00, true);

COMMIT;
