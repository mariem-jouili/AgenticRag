PRAGMA foreign_keys = ON;

BEGIN TRANSACTION;

-- ==============================
-- Insert datasets
-- ==============================

INSERT INTO datasets (
    dataset_id, name, domain, num_samples
)
VALUES
    (1, 'Customer Churn Demo', 'Marketing', 5000),
    (2, 'Predictive Maintenance Demo', 'Industry', 10000),
    (3, 'Spam Detection Demo', 'NLP', 3000),
    (4, 'IT Ticket Classification Demo', 'NLP', 4000)
ON CONFLICT(dataset_id) DO NOTHING;


-- ==============================
-- Insert models
-- ==============================

INSERT INTO models (
    model_id, name, family
)
VALUES
    (1, 'Logistic Regression', 'Linear Models'),
    (2, 'Random Forest', 'Ensemble Learning'),
    (3, 'SVM', 'Support Vector Methods'),
    (4, 'Decision Tree', 'Tree Models')
ON CONFLICT(model_id) DO NOTHING;


-- ==============================
-- Insert simulated experiments
-- Accuracy and macro-F1: 0 to 1
-- Training time: seconds
-- ==============================

INSERT INTO experiments (
    experiment_id,
    dataset_id,
    model_id,
    accuracy,
    f1_score,
    training_time_seconds,
    data_origin
)
VALUES

    -- Customer Churn
    (1, 1, 1, 0.82, 0.80, 1.2, 'simulated'),
    (2, 1, 2, 0.91, 0.90, 8.5, 'simulated'),
    (3, 1, 3, 0.88, 0.86, 6.2, 'simulated'),
    (4, 1, 4, 0.79, 0.77, 0.8, 'simulated'),

    -- Predictive Maintenance
    (5, 2, 1, 0.87, 0.85, 2.1, 'simulated'),
    (6, 2, 2, 0.97, 0.96, 12.4, 'simulated'),
    (7, 2, 3, 0.92, 0.91, 15.3, 'simulated'),
    (8, 2, 4, 0.89, 0.87, 1.6, 'simulated'),

    -- Spam Detection
    (9, 3, 1, 0.91, 0.90, 1.8, 'simulated'),
    (10, 3, 2, 0.95, 0.94, 7.2, 'simulated'),
    (11, 3, 3, 0.97, 0.96, 5.4, 'simulated'),
    (12, 3, 4, 0.86, 0.84, 1.1, 'simulated'),

    -- IT Ticket Classification
    (13, 4, 1, 0.85, 0.83, 2.4, 'simulated'),
    (14, 4, 2, 0.89, 0.87, 9.5, 'simulated'),
    (15, 4, 3, 0.94, 0.93, 7.8, 'simulated'),
    (16, 4, 4, 0.78, 0.76, 1.3, 'simulated')

ON CONFLICT(experiment_id) DO NOTHING;

COMMIT;