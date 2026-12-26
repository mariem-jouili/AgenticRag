PRAGMA foreign_keys = ON;

-- ==============================
-- Datasets table
-- ==============================

CREATE TABLE IF NOT EXISTS datasets (

    dataset_id INTEGER PRIMARY KEY,

    name TEXT NOT NULL UNIQUE,

    domain TEXT NOT NULL,

    num_samples INTEGER NOT NULL
        CHECK (num_samples > 0)

);


-- ==============================
-- Models table
-- ==============================

CREATE TABLE IF NOT EXISTS models (

    model_id INTEGER PRIMARY KEY,

    name TEXT NOT NULL UNIQUE,

    family TEXT NOT NULL

);


-- ==============================
-- Experiments table
-- ==============================

CREATE TABLE IF NOT EXISTS experiments (

    experiment_id INTEGER PRIMARY KEY,

    dataset_id INTEGER NOT NULL,

    model_id INTEGER NOT NULL,

    accuracy REAL NOT NULL
        CHECK (accuracy BETWEEN 0 AND 1),

    f1_score REAL NOT NULL
        CHECK (f1_score BETWEEN 0 AND 1),

    training_time_seconds REAL NOT NULL
        CHECK (training_time_seconds >= 0),

    data_origin TEXT NOT NULL
        DEFAULT 'simulated'
        CHECK (data_origin IN ('simulated', 'measured')),

    FOREIGN KEY (dataset_id)
        REFERENCES datasets(dataset_id),

    FOREIGN KEY (model_id)
        REFERENCES models(model_id)

);