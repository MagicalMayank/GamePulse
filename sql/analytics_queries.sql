-- GamePulse SQL Analytics Collection
-- All queries operate against the SQLite tables: players, game_sessions, player_transactions.
-- Synthetic data disclaimer: All figures represent simulated fictional players.

-- 1. Daily Active Players (DAU) & Session Volume
-- name: daily_active_players
SELECT
    DATE(session_date) AS activity_date,
    COUNT(DISTINCT player_id) AS dau,
    COUNT(*) AS total_sessions,
    ROUND(AVG(session_duration), 2) AS avg_session_duration
FROM game_sessions
GROUP BY DATE(session_date)
ORDER BY activity_date;

-- 2. Weekly Active Players (WAU)
-- name: weekly_active_players
SELECT
    STRFTIME('%Y-W%W', session_date) AS activity_week,
    MIN(DATE(session_date)) AS week_start_date,
    COUNT(DISTINCT player_id) AS wau,
    COUNT(*) AS total_sessions,
    ROUND(AVG(session_duration), 2) AS avg_session_duration
FROM game_sessions
GROUP BY STRFTIME('%Y-W%W', session_date)
ORDER BY activity_week;

-- 3. Per-Player Session and Engagement Summary
-- name: player_session_summary
SELECT
    p.player_id,
    p.device_type,
    p.acquisition_channel,
    p.player_region,
    COUNT(s.session_id) AS total_sessions,
    ROUND(COALESCE(SUM(s.session_duration), 0.0), 2) AS total_duration_min,
    ROUND(COALESCE(AVG(s.session_duration), 0.0), 2) AS avg_duration_min,
    COALESCE(SUM(s.levels_completed), 0) AS total_levels_completed,
    COALESCE(SUM(s.wins), 0) AS total_wins,
    COALESCE(SUM(s.losses), 0) AS total_losses,
    CASE
        WHEN COALESCE(SUM(s.wins) + SUM(s.losses), 0) > 0
        THEN ROUND(1.0 * SUM(s.wins) / (SUM(s.wins) + SUM(s.losses)), 4)
        ELSE NULL
    END AS win_rate
FROM players p
LEFT JOIN game_sessions s ON p.player_id = s.player_id
GROUP BY p.player_id, p.device_type, p.acquisition_channel, p.player_region
ORDER BY total_sessions DESC, p.player_id;

-- 4. Seven-Day Cohort Retention (by Registration Week for In-Window Cohorts)
-- name: seven_day_cohort_retention
WITH cohort_players AS (
    SELECT
        player_id,
        DATE(registration_date) AS reg_date,
        STRFTIME('%Y-W%W', registration_date) AS cohort_week,
        DATE(registration_date, 'weekday 0', '-6 days') AS cohort_week_start
    FROM players
    WHERE DATE(registration_date) >= '2025-09-01'
      AND DATE(registration_date) <= '2025-11-30'
),
player_activity_days AS (
    SELECT DISTINCT
        c.player_id,
        c.cohort_week,
        CAST(JULIANDAY(DATE(s.session_date)) - JULIANDAY(c.reg_date) AS INTEGER) AS days_since_reg
    FROM cohort_players c
    LEFT JOIN game_sessions s ON c.player_id = s.player_id
),
cohort_sizes AS (
    SELECT
        cohort_week,
        MIN(reg_date) AS cohort_start_date,
        COUNT(DISTINCT player_id) AS cohort_size
    FROM cohort_players
    GROUP BY cohort_week
)
SELECT
    cs.cohort_week,
    cs.cohort_start_date,
    cs.cohort_size,
    ROUND(100.0 * COUNT(DISTINCT CASE WHEN pad.days_since_reg = 0 THEN pad.player_id END) / cs.cohort_size, 2) AS day0_pct,
    ROUND(100.0 * COUNT(DISTINCT CASE WHEN pad.days_since_reg BETWEEN 1 AND 7 THEN pad.player_id END) / cs.cohort_size, 2) AS w1_retention_pct,
    ROUND(100.0 * COUNT(DISTINCT CASE WHEN pad.days_since_reg BETWEEN 8 AND 14 THEN pad.player_id END) / cs.cohort_size, 2) AS w2_retention_pct,
    ROUND(100.0 * COUNT(DISTINCT CASE WHEN pad.days_since_reg BETWEEN 15 AND 21 THEN pad.player_id END) / cs.cohort_size, 2) AS w3_retention_pct,
    ROUND(100.0 * COUNT(DISTINCT CASE WHEN pad.days_since_reg BETWEEN 22 AND 28 THEN pad.player_id END) / cs.cohort_size, 2) AS w4_retention_pct
FROM cohort_sizes cs
LEFT JOIN player_activity_days pad ON cs.cohort_week = pad.cohort_week
GROUP BY cs.cohort_week, cs.cohort_start_date, cs.cohort_size
ORDER BY cs.cohort_week;

-- 5. Purchase Frequency and Spending Summaries by Category
-- name: purchase_spending_summary
SELECT
    purchase_category,
    COUNT(*) AS transaction_count,
    COUNT(DISTINCT player_id) AS unique_buyers,
    ROUND(1.0 * COUNT(*) / COUNT(DISTINCT player_id), 2) AS avg_purchases_per_buyer,
    ROUND(AVG(purchase_amount), 2) AS avg_order_value,
    ROUND(SUM(purchase_amount), 2) AS total_simulated_spend
FROM player_transactions
GROUP BY purchase_category
ORDER BY total_simulated_spend DESC;

-- 6. Churn Rates by Device Type and Acquisition Channel (Parameterised on Snapshot Date :snapshot_date)
-- Uses 14-day observation window [t-13, t] (active players) and 7-day prediction window [t+1, t+7].
-- name: churn_by_device_and_channel
WITH obs_active AS (
    SELECT DISTINCT
        p.player_id,
        p.device_type,
        p.acquisition_channel
    FROM players p
    JOIN game_sessions s ON p.player_id = s.player_id
    WHERE DATE(p.registration_date) <= DATE(:snapshot_date, '-13 days')
      AND DATE(s.session_date) BETWEEN DATE(:snapshot_date, '-13 days') AND DATE(:snapshot_date)
),
future_active AS (
    SELECT DISTINCT player_id
    FROM game_sessions
    WHERE DATE(session_date) BETWEEN DATE(:snapshot_date, '+1 day') AND DATE(:snapshot_date, '+7 days')
),
labeled AS (
    SELECT
        o.player_id,
        o.device_type,
        o.acquisition_channel,
        CASE WHEN f.player_id IS NULL THEN 1 ELSE 0 END AS churn
    FROM obs_active o
    LEFT JOIN future_active f ON o.player_id = f.player_id
)
SELECT
    device_type,
    acquisition_channel,
    COUNT(*) AS eligible_players,
    SUM(churn) AS churned_players,
    ROUND(100.0 * AVG(churn), 2) AS churn_rate_pct
FROM labeled
GROUP BY device_type, acquisition_channel
ORDER BY churn_rate_pct DESC, device_type, acquisition_channel;

-- 7. Top Engaged and Declining-Engagement Player Groups (Parameterised on :snapshot_date)
-- name: top_and_declining_engagement
WITH window_stats AS (
    SELECT
        p.player_id,
        p.device_type,
        p.acquisition_channel,
        SUM(CASE WHEN DATE(s.session_date) BETWEEN DATE(:snapshot_date, '-13 days') AND DATE(:snapshot_date, '-7 days') THEN 1 ELSE 0 END) AS prior_7d_sessions,
        SUM(CASE WHEN DATE(s.session_date) BETWEEN DATE(:snapshot_date, '-6 days') AND DATE(:snapshot_date) THEN 1 ELSE 0 END) AS recent_7d_sessions,
        COUNT(*) AS sessions_14d,
        ROUND(AVG(s.session_duration), 2) AS avg_duration_14d
    FROM players p
    JOIN game_sessions s ON p.player_id = s.player_id
    WHERE DATE(p.registration_date) <= DATE(:snapshot_date, '-13 days')
      AND DATE(s.session_date) BETWEEN DATE(:snapshot_date, '-13 days') AND DATE(:snapshot_date)
    GROUP BY p.player_id, p.device_type, p.acquisition_channel
)
SELECT
    player_id,
    device_type,
    acquisition_channel,
    prior_7d_sessions,
    recent_7d_sessions,
    (recent_7d_sessions - prior_7d_sessions) AS session_delta,
    sessions_14d,
    avg_duration_14d,
    CASE
        WHEN sessions_14d >= 10 AND recent_7d_sessions >= prior_7d_sessions THEN 'Top Engaged'
        WHEN prior_7d_sessions >= 3 AND recent_7d_sessions <= CAST(prior_7d_sessions * 0.5 AS INTEGER) THEN 'Declining Engagement'
        ELSE 'Other Active'
    END AS engagement_group
FROM window_stats
ORDER BY sessions_14d DESC, session_delta ASC;
