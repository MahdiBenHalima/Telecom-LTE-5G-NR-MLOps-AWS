terraform {
  required_version = ">= 1.5.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
}

provider "aws" {
  region = "us-east-1"
  default_tags {
    tags = {
      Project     = "Radio-MLOps"
      Environment = "simulation"
      ManagedBy   = "Terraform"
    }
  }
}

data "aws_caller_identity" "current" {}

locals {
  name       = "radio-mlops-${var.environment}"
  pipeline   = "arn:aws:sagemaker:us-east-1:${data.aws_caller_identity.current.account_id}:pipeline/RadioLTEAndNRSimulationPipeline"
  prefix     = "model-registry"
  bundle_key = "deployment/${filesha256(var.lambda_bundle)}.zip"
  common_env = { MODEL_BUCKET = aws_s3_bucket.test.id }
  inference_env = {
    SIMULATION_REGISTRY_BUCKET = aws_s3_bucket.test.id
    CHAMPION_CHECK_INTERVAL    = "1"
    MONITORING_DB_PATH         = "/tmp/radio-monitoring.db"
    KPI_DB_PATH                = "/tmp/radio-kpi.db"
    OMP_NUM_THREADS            = "2"
    OPENBLAS_NUM_THREADS       = "2"
  }
  functions = {
    launch = {
      handler = "lambda_function.lambda_handler"
      timeout = 300
      memory  = 2048
      env = {
        AWS_MAX_ATTEMPTS            = "3"
        DDB_TABLE                   = aws_dynamodb_table.test.name
        DRY_RUN                     = "false"
        SIMULATION_DATA_BUCKET      = aws_s3_bucket.test.id
        SIMULATION_PIPELINE_VERSION = tostring(var.pipeline_version)
      }
    }
    comparison = {
      handler = "comparison_handler.lambda_handler"
      timeout = 180
      memory  = 3072
      env = merge(local.common_env, local.inference_env, {
        CHAMPION_EXECUTION_ID  = var.champion_execution_id
        DDB_TABLE              = aws_dynamodb_table.test.name
        SIMULATION_DATA_BUCKET = aws_s3_bucket.test.id
      })
    }
    promotion = {
      handler = "promotion_handler.lambda_handler"
      timeout = 120
      memory  = 3072
      env     = merge(local.common_env, local.inference_env, { DDB_TABLE = aws_dynamodb_table.test.name })
    }
    api = {
      handler = "preprod_http.lambda_handler"
      timeout = 60
      memory  = 2048
      env     = merge(local.common_env, local.inference_env)
    }
  }
  targets = {
    manifest_launch     = { event = "manifest", function = "launch" }
    terminal_launch     = { event = "terminal", function = "launch" }
    terminal_comparison = { event = "terminal", function = "comparison" }
    recorded_promotion  = { event = "recorded", function = "promotion" }
  }
}

resource "aws_s3_bucket" "test" {
  bucket        = var.bucket_name
  force_destroy = false
}

resource "aws_s3_bucket_public_access_block" "test" {
  bucket                  = aws_s3_bucket.test.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_notification" "events" {
  bucket      = aws_s3_bucket.test.id
  eventbridge = true
}

resource "aws_s3_object" "bundle" {
  bucket      = aws_s3_bucket.test.id
  key         = local.bundle_key
  source      = var.lambda_bundle
  source_hash = filesha256(var.lambda_bundle)
}

resource "aws_s3_object" "holdout" {
  bucket      = aws_s3_bucket.test.id
  key         = "evaluation/zenodo/Dataset_01.zip"
  source      = var.holdout_archive
  source_hash = filesha256(var.holdout_archive)
  lifecycle {
    precondition {
      condition     = filemd5(var.holdout_archive) == "cba4e8c2887c0d9382c6a63736fe5ad5"
      error_message = "The holdout must match the published Zenodo Dataset_01 ZIP."
    }
  }
}

resource "aws_s3_object" "champion_archive" {
  for_each    = var.champions
  bucket      = aws_s3_bucket.test.id
  key         = "${local.prefix}/${each.key}/versions/v1/model.tar.gz"
  source      = each.value.archive
  source_hash = filesha256(each.value.archive)
}

resource "aws_s3_object" "champion_metadata" {
  for_each     = var.champions
  bucket       = aws_s3_bucket.test.id
  key          = "${local.prefix}/${each.key}/versions/v1/metadata.json"
  content_type = "application/json"
  content = jsonencode({
    technology            = upper(each.key)
    version               = "v1"
    status                = "candidate"
    operational_scope     = "isolated_test"
    sha256                = filesha256(each.value.archive)
    pipeline_execution_id = var.champion_execution_id
  })
  lifecycle {
    precondition {
      condition     = filesha256(each.value.archive) == each.value.sha256
      error_message = "The champion archive must match the audited SHA-256."
    }
  }
}

resource "aws_s3_object" "champion_pointer" {
  for_each     = var.champions
  bucket       = aws_s3_bucket.test.id
  key          = "${local.prefix}/${each.key}/champion.json"
  content_type = "application/json"
  content = jsonencode({
    technology        = upper(each.key)
    version           = "v1"
    previous_version  = null
    operational_scope = "isolated_test"
    model_s3_uri      = "s3://${aws_s3_bucket.test.id}/${aws_s3_object.champion_archive[each.key].key}"
    metadata_s3_uri   = "s3://${aws_s3_bucket.test.id}/${aws_s3_object.champion_metadata[each.key].key}"
  })
  lifecycle {
    ignore_changes = [content]
  }
}

resource "aws_dynamodb_table" "test" {
  name             = "${local.name}-batches"
  billing_mode     = "PAY_PER_REQUEST"
  hash_key         = "batch_id"
  stream_enabled   = true
  stream_view_type = "KEYS_ONLY"

  attribute {
    name = "batch_id"
    type = "S"
  }
}

resource "aws_cloudwatch_log_group" "functions" {
  for_each          = local.functions
  name              = "/aws/lambda/${local.name}-${each.key}"
  retention_in_days = 14
}

resource "aws_lambda_function" "functions" {
  for_each         = local.functions
  function_name    = "${local.name}-${each.key}"
  role             = var.lambda_role_arns[each.key]
  handler          = each.value.handler
  runtime          = "python3.12"
  architectures    = ["x86_64"]
  memory_size      = each.value.memory
  timeout          = each.value.timeout
  s3_bucket        = aws_s3_object.bundle.bucket
  s3_key           = aws_s3_object.bundle.key
  source_code_hash = filebase64sha256(var.lambda_bundle)

  ephemeral_storage {
    size = each.key == "launch" ? 1024 : 512
  }

  environment {
    variables = each.value.env
  }
  depends_on = [aws_cloudwatch_log_group.functions]
}

resource "aws_cloudwatch_event_rule" "rules" {
  for_each = {
    manifest = {
      source        = ["aws.s3"]
      "detail-type" = ["Object Created"]
      detail = {
        bucket = { name = [aws_s3_bucket.test.id] }
        object = { key = [{ wildcard = "datasets/incoming/batch-*/manifest.json" }] }
      }
    }
    terminal = {
      source        = ["aws.sagemaker"]
      "detail-type" = ["SageMaker Model Building Pipeline Execution Status Change"]
      detail = {
        pipelineArn                    = [local.pipeline]
        currentPipelineExecutionStatus = ["Succeeded", "Failed", "Stopped", "CompletedWithFailures"]
      }
    }
    recorded = {
      source        = ["radio-mlops.comparison-test"]
      "detail-type" = ["Simulation Comparison Recorded"]
      detail        = { table = [aws_dynamodb_table.test.name] }
    }
  }
  name          = "${local.name}-${each.key}"
  state         = each.key == "manifest" && !var.enable_training ? "DISABLED" : "ENABLED"
  event_pattern = jsonencode(each.value)
}

resource "aws_lambda_permission" "events" {
  for_each      = local.targets
  statement_id  = "EventBridge-${each.key}"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.functions[each.value.function].function_name
  principal     = "events.amazonaws.com"
  source_arn    = aws_cloudwatch_event_rule.rules[each.value.event].arn
}

resource "aws_cloudwatch_event_target" "targets" {
  for_each   = local.targets
  rule       = aws_cloudwatch_event_rule.rules[each.value.event].name
  target_id  = each.key
  arn        = aws_lambda_function.functions[each.value.function].arn
  depends_on = [aws_lambda_permission.events]
}

resource "aws_lambda_event_source_mapping" "comparison" {
  event_source_arn  = aws_dynamodb_table.test.stream_arn
  function_name     = aws_lambda_function.functions["promotion"].arn
  starting_position = "TRIM_HORIZON"
  batch_size        = 10
  filter_criteria {
    filter {
      pattern = jsonencode({
        dynamodb = { Keys = { batch_id = { S = [{ prefix = "simulation-holdout#" }] } } }
      })
    }
  }
  depends_on = [aws_cloudwatch_event_target.targets]
}

resource "aws_lambda_function_url" "api" {
  function_name      = aws_lambda_function.functions["api"].function_name
  authorization_type = "AWS_IAM"
}

output "api_url" {
  value = aws_lambda_function_url.api.function_url
}

output "simulation_bucket" {
  value = aws_s3_bucket.test.id
}

output "state_table" {
  value = aws_dynamodb_table.test.name
}
