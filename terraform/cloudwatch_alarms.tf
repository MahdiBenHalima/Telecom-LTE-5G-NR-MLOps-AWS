
# ============================================================
# RADIO MLOPS - CLOUDWATCH ALARMS
# ============================================================

# ------------------------------------------------------------
# 1. LTE - HIGH MAE
# ------------------------------------------------------------

resource "aws_cloudwatch_metric_alarm" "lte_high_mae" {
  alarm_name        = "RadioMLOps-LTE-High-MAE"
  alarm_description = "LTE MAE exceeds the monitoring threshold"

  namespace   = "RadioMLOps"
  metric_name = "MAE"
  statistic   = "Average"

  period              = 900
  evaluation_periods  = 2
  threshold           = 5
  comparison_operator = "GreaterThanThreshold"

  dimensions = {
    Technology = "LTE"
  }

  treat_missing_data = "missing"
}

# ------------------------------------------------------------
# 2. NR - HIGH MAE
# ------------------------------------------------------------

resource "aws_cloudwatch_metric_alarm" "nr_high_mae" {
  alarm_name        = "RadioMLOps-NR-High-MAE"
  alarm_description = "NR MAE exceeds the monitoring threshold"

  namespace   = "RadioMLOps"
  metric_name = "MAE"
  statistic   = "Average"

  period              = 900
  evaluation_periods  = 2
  threshold           = 3
  comparison_operator = "GreaterThanThreshold"

  dimensions = {
    Technology = "NR"
  }

  treat_missing_data = "missing"
}

# ------------------------------------------------------------
# 3. LTE - LOW SAMPLE COUNT
# ------------------------------------------------------------

resource "aws_cloudwatch_metric_alarm" "lte_low_sample_count" {
  alarm_name        = "RadioMLOps-LTE-Low-Sample-Count"
  alarm_description = "Fewer than 20 evaluated LTE predictions"

  namespace   = "RadioMLOps"
  metric_name = "EvaluatedPredictions"
  statistic   = "Average"

  period              = 900
  evaluation_periods  = 1
  threshold           = 20
  comparison_operator = "LessThanThreshold"

  dimensions = {
    Technology = "LTE"
  }

  treat_missing_data = "breaching"
}

# ------------------------------------------------------------
# 4. NR - LOW SAMPLE COUNT
# ------------------------------------------------------------

resource "aws_cloudwatch_metric_alarm" "nr_low_sample_count" {
  alarm_name        = "RadioMLOps-NR-Low-Sample-Count"
  alarm_description = "Fewer than 20 evaluated NR predictions"

  namespace   = "RadioMLOps"
  metric_name = "EvaluatedPredictions"
  statistic   = "Average"

  period              = 900
  evaluation_periods  = 1
  threshold           = 20
  comparison_operator = "LessThanThreshold"

  dimensions = {
    Technology = "NR"
  }

  treat_missing_data = "breaching"
}

# ------------------------------------------------------------
# 5. LTE - COMPOSITE MODEL DEGRADATION
# ------------------------------------------------------------

resource "aws_cloudwatch_composite_alarm" "lte_model_degradation" {
  alarm_name        = "RadioMLOps-LTE-Model-Degradation"
  alarm_description = "LTE MAE is high with sufficient evaluated predictions"

  alarm_rule = "ALARM(${aws_cloudwatch_metric_alarm.lte_high_mae.alarm_name}) AND OK(${aws_cloudwatch_metric_alarm.lte_low_sample_count.alarm_name})"

  actions_enabled = false
}

# ------------------------------------------------------------
# 6. NR - COMPOSITE MODEL DEGRADATION
# ------------------------------------------------------------

resource "aws_cloudwatch_composite_alarm" "nr_model_degradation" {
  alarm_name        = "RadioMLOps-NR-Model-Degradation"
  alarm_description = "NR MAE is high with sufficient evaluated predictions"

  alarm_rule = "ALARM(${aws_cloudwatch_metric_alarm.nr_high_mae.alarm_name}) AND OK(${aws_cloudwatch_metric_alarm.nr_low_sample_count.alarm_name})"

  actions_enabled = false
}
