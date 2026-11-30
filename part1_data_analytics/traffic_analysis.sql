-- =====================================================================
-- Smart City Traffic Capstone - Part 1: SQL Analysis (SQLite)
-- Dataset: Metro Interstate Traffic Volume (I-94 westbound, 2012-2018)
-- Table:   Metro_Interstate_Traffic_Volume
--
-- How to run: in DB Browser > Execute SQL, click inside ONE query
-- (or highlight it) and press Shift+F5 / Ctrl+Enter to run just that query.
-- =====================================================================


-- =====================================================================
-- TASK 1.1  Load and verify the dataset
-- =====================================================================

-- 1.1a  All verification checks in one table (Check | Result | Expected)
SELECT 'Total rows' AS check_name, COUNT(*) AS result, '48204' AS expected
FROM Metro_Interstate_Traffic_Volume
UNION ALL
SELECT 'Total columns', COUNT(*), '9'
FROM pragma_table_info('Metro_Interstate_Traffic_Volume')
UNION ALL
SELECT 'Column types', GROUP_CONCAT(name || '=' || type, ', '), 'numbers = REAL/INTEGER'
FROM pragma_table_info('Metro_Interstate_Traffic_Volume')
UNION ALL
SELECT 'First record', MIN(date_time), '2012-10-02 09:00:00'
FROM Metro_Interstate_Traffic_Volume
UNION ALL
SELECT 'Last record', MAX(date_time), '2018-09-30 23:00:00'
FROM Metro_Interstate_Traffic_Volume
UNION ALL
SELECT 'Missing traffic_volume', SUM(traffic_volume IS NULL), '0'
FROM Metro_Interstate_Traffic_Volume
UNION ALL
SELECT 'Missing temp', SUM(temp IS NULL), '0'
FROM Metro_Interstate_Traffic_Volume
UNION ALL
SELECT 'Missing date_time', SUM(date_time IS NULL OR date_time = ''), '0'
FROM Metro_Interstate_Traffic_Volume
UNION ALL
SELECT 'Missing weather_main', SUM(weather_main IS NULL OR weather_main = ''), '0'
FROM Metro_Interstate_Traffic_Volume
UNION ALL
SELECT 'Min traffic_volume', MIN(traffic_volume), '0'
FROM Metro_Interstate_Traffic_Volume
UNION ALL
SELECT 'Max traffic_volume', MAX(traffic_volume), '7280'
FROM Metro_Interstate_Traffic_Volume
UNION ALL
SELECT 'Min temp (K)', MIN(temp), '0 (sensor error)'
FROM Metro_Interstate_Traffic_Volume
UNION ALL
SELECT 'Max temp (K)', MAX(temp), '310.07'
FROM Metro_Interstate_Traffic_Volume
UNION ALL
SELECT 'Rows with temp = 0 K', SUM(temp = 0), '10'
FROM Metro_Interstate_Traffic_Volume
UNION ALL
SELECT 'Duplicate timestamps', COUNT(*) - COUNT(DISTINCT date_time), '7629'
FROM Metro_Interstate_Traffic_Volume;

-- 1.1b  Preview the first 5 rows
SELECT * FROM Metro_Interstate_Traffic_Volume LIMIT 5;


-- =====================================================================
-- TASK 1.2  Annual traffic trends 2012-2017
-- =====================================================================

-- 1.2a  Yearly totals, year-on-year change and average per hour
WITH yearly AS (
  SELECT strftime('%Y', date_time) AS yr,
         SUM(traffic_volume)       AS total_volume,
         COUNT(*)                  AS records
  FROM Metro_Interstate_Traffic_Volume
  WHERE strftime('%Y', date_time) BETWEEN '2012' AND '2017'
  GROUP BY yr
)
SELECT yr,
       total_volume,
       records,
       total_volume - LAG(total_volume) OVER (ORDER BY yr) AS change_vs_prev,
       ROUND(100.0 * (total_volume - LAG(total_volume) OVER (ORDER BY yr))
             / LAG(total_volume) OVER (ORDER BY yr), 2)   AS pct_change,
       CASE WHEN total_volume > LAG(total_volume) OVER (ORDER BY yr) THEN 'Increase'
            WHEN total_volume < LAG(total_volume) OVER (ORDER BY yr) THEN 'Decrease'
       END AS direction,
       ROUND(1.0 * total_volume / records, 0)             AS avg_per_hour
FROM yearly;

-- 1.2b  Monthly coverage 2014-2015 (shows the Aug 2014 - Jun 2015 data gap)
SELECT strftime('%Y-%m', date_time)    AS month,
       COUNT(*)                        AS records,
       COUNT(DISTINCT date(date_time)) AS days_with_data,
       MIN(date_time)                  AS first_record,
       MAX(date_time)                  AS last_record
FROM Metro_Interstate_Traffic_Volume
WHERE strftime('%Y', date_time) IN ('2014', '2015')
GROUP BY month
ORDER BY month;


-- =====================================================================
-- TASK 1.3  Temperature on New Year's Day and Labor Day (2015-2017)
-- Note: the holiday column only tags the midnight row, so we filter
-- by calendar date. Labor Day: 2015-09-07, 2016-09-05, 2017-09-04.
-- New Year's Day 2015 is missing (falls inside the data gap).
-- =====================================================================
SELECT CASE WHEN strftime('%m', date_time) = '01' THEN 'New Year''s Day'
            ELSE 'Labor Day' END        AS holiday_name,
       strftime('%Y', date_time)        AS yr,
       COUNT(*)                         AS hourly_records,
       ROUND(AVG(temp) - 273.15, 2)     AS avg_temp_c,
       ROUND(MIN(temp) - 273.15, 2)     AS min_temp_c,
       ROUND(MAX(temp) - 273.15, 2)     AS max_temp_c,
       ROUND(AVG(traffic_volume), 0)    AS avg_traffic
FROM Metro_Interstate_Traffic_Volume
WHERE date(date_time) IN ('2015-01-01','2016-01-01','2017-01-01',
                          '2015-09-07','2016-09-05','2017-09-04')
GROUP BY holiday_name, yr
ORDER BY holiday_name, yr;


-- =====================================================================
-- TASK 2.1  Descriptive statistics for traffic volume
-- (sample variance / standard deviation, i.e. divide by n - 1)
-- If SQRT gives "no such function", remove the std_dev line and take
-- the square root of the variance with a calculator.
-- =====================================================================
SELECT
  ROUND(AVG(t.traffic_volume), 2) AS mean,
  (SELECT AVG(traffic_volume) FROM
     (SELECT traffic_volume FROM Metro_Interstate_Traffic_Volume
      ORDER BY traffic_volume
      LIMIT 2 - (SELECT COUNT(*) FROM Metro_Interstate_Traffic_Volume) % 2
      OFFSET ((SELECT COUNT(*) FROM Metro_Interstate_Traffic_Volume) - 1) / 2)
  ) AS median,
  ROUND(SUM((t.traffic_volume - m.mean) * (t.traffic_volume - m.mean))
        / (COUNT(*) - 1), 2) AS variance,
  ROUND(SQRT(SUM((t.traffic_volume - m.mean) * (t.traffic_volume - m.mean))
        / (COUNT(*) - 1)), 2) AS std_dev,
  MIN(t.traffic_volume) AS min_volume,
  MAX(t.traffic_volume) AS max_volume,
  MAX(t.traffic_volume) - MIN(t.traffic_volume) AS range_volume
FROM Metro_Interstate_Traffic_Volume t,
     (SELECT AVG(traffic_volume) AS mean FROM Metro_Interstate_Traffic_Volume) m;


-- =====================================================================
-- TASK 2.2  Correlation between temperature and traffic volume
-- (to be added next)
-- =====================================================================
-- TASK 2.2  Correlation between temperature and traffic volume
-- Pearson r = sum((x-mean_x)(y-mean_y)) / sqrt(sum((x-mean_x)^2) * sum((y-mean_y)^2))
-- =====================================================================

-- 2.2a  Pearson correlation: temperature vs traffic volume (all rows)
SELECT COUNT(*) AS n,
       ROUND(SUM((t.temp - m.mx) * (t.traffic_volume - m.my))
             / SQRT(SUM((t.temp - m.mx) * (t.temp - m.mx))
                  * SUM((t.traffic_volume - m.my) * (t.traffic_volume - m.my))), 4)
       AS correlation_r
FROM Metro_Interstate_Traffic_Volume t,
     (SELECT AVG(temp) AS mx, AVG(traffic_volume) AS my
      FROM Metro_Interstate_Traffic_Volume) m;
	  
-- 2.2b  Same correlation with the 10 invalid 0 K rows removed
SELECT COUNT(*) AS n,
       ROUND(SUM((t.temp - m.mx) * (t.traffic_volume - m.my))
             / SQRT(SUM((t.temp - m.mx) * (t.temp - m.mx))
                  * SUM((t.traffic_volume - m.my) * (t.traffic_volume - m.my))), 4)
       AS correlation_r
FROM Metro_Interstate_Traffic_Volume t,
     (SELECT AVG(temp) AS mx, AVG(traffic_volume) AS my
      FROM Metro_Interstate_Traffic_Volume WHERE temp > 0) m
WHERE t.temp > 0;
-- =====================================================================
-- TASK 3  Probability and congestion analysis

-- =====================================================================
SELECT COUNT(*)                                                      AS total_hours,
       SUM(CASE WHEN traffic_volume > 5500 THEN 1 ELSE 0 END)        AS congested_hours,
       SUM(CASE WHEN weather_main = 'Clear' THEN 1 ELSE 0 END)       AS clear_hours,
       SUM(CASE WHEN traffic_volume > 5500
                 AND weather_main = 'Clear' THEN 1 ELSE 0 END)       AS congested_and_clear,
       ROUND(1.0 * SUM(CASE WHEN traffic_volume > 5500 THEN 1 ELSE 0 END)
             / COUNT(*), 4)                                          AS p_congestion,
       ROUND(1.0 * SUM(CASE WHEN weather_main = 'Clear' THEN 1 ELSE 0 END)
             / COUNT(*), 4)                                          AS p_clear,
       ROUND(1.0 * SUM(CASE WHEN traffic_volume > 5500
                             AND weather_main = 'Clear' THEN 1 ELSE 0 END)
             / COUNT(*), 4)                                          AS p_congestion_and_clear
FROM Metro_Interstate_Traffic_Volume;

-- 3.2a  Conditional probabilities and independence test
-- P(A|B) = P(A and B) / P(B) ; independent if P(A and B) = P(A) x P(B)
WITH c AS (
  SELECT COUNT(*) AS n,
         SUM(CASE WHEN traffic_volume > 5500 THEN 1 ELSE 0 END)                   AS cong,
         SUM(CASE WHEN weather_main = 'Clear' THEN 1 ELSE 0 END)                  AS clear,
         SUM(CASE WHEN temp > 292 THEN 1 ELSE 0 END)                              AS hot,
         SUM(CASE WHEN traffic_volume > 5500 AND weather_main = 'Clear' THEN 1 ELSE 0 END) AS cong_clear,
         SUM(CASE WHEN traffic_volume > 5500 AND temp > 292 THEN 1 ELSE 0 END)    AS cong_hot
  FROM Metro_Interstate_Traffic_Volume
)
SELECT ROUND(1.0 * cong_clear / cong, 4)                       AS p_clear_given_congestion,
       ROUND(1.0 * cong_hot / cong, 4)                         AS p_hightemp_given_congestion,
       ROUND(1.0 * hot / n, 4)                                 AS p_hightemp_overall,
       ROUND(1.0 * cong_clear / n, 4)                          AS p_congestion_and_clear,
       ROUND((1.0 * cong / n) * (1.0 * clear / n), 4)          AS p_congestion_x_p_clear,
       CASE WHEN ROUND(1.0 * cong_clear / n, 4) = ROUND((1.0 * cong / n) * (1.0 * clear / n), 4)
            THEN 'Independent' ELSE 'Not exactly independent' END AS independence_check
FROM c;

-- 3.2b  Odds ratio of congestion: Clear vs Clouds
-- odds = p / (1 - p) ; odds ratio = odds(clear) / odds(clouds)
WITH w AS (
  SELECT weather_main,
         COUNT(*) AS hours,
         SUM(CASE WHEN traffic_volume > 5500 THEN 1 ELSE 0 END) AS congested,
         1.0 * SUM(CASE WHEN traffic_volume > 5500 THEN 1 ELSE 0 END) / COUNT(*) AS p_cong
  FROM Metro_Interstate_Traffic_Volume
  WHERE weather_main IN ('Clear', 'Clouds')
  GROUP BY weather_main
)
SELECT clr.hours  AS clear_hours,  clr.congested AS clear_congested,
       ROUND(clr.p_cong, 4)                              AS p_cong_given_clear,
       ROUND(clr.p_cong / (1 - clr.p_cong), 4)           AS odds_clear,
       cld.hours  AS clouds_hours, cld.congested AS clouds_congested,
       ROUND(cld.p_cong, 4)                              AS p_cong_given_clouds,
       ROUND(cld.p_cong / (1 - cld.p_cong), 4)           AS odds_clouds,
       ROUND((clr.p_cong / (1 - clr.p_cong))
           / (cld.p_cong / (1 - cld.p_cong)), 4)         AS odds_ratio
FROM w clr, w cld
WHERE clr.weather_main = 'Clear' AND cld.weather_main = 'Clouds';
