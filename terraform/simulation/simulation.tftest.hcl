mock_provider "aws" {
  mock_data "aws_caller_identity" {
    defaults = {
      account_id = "000000000000"
    }
  }
}

run "safe_simulation_plan" {
  command = plan

  assert {
    condition     = aws_cloudwatch_event_rule.rules["manifest"].state == "DISABLED"
    error_message = "An ordinary plan must not enable SageMaker training."
  }

  assert {
    condition     = aws_lambda_function_url.api.authorization_type == "AWS_IAM"
    error_message = "Preproduction must require IAM authentication."
  }

  assert {
    condition     = length(aws_cloudwatch_event_target.targets) == 4 && aws_dynamodb_table.test.stream_enabled
    error_message = "The simulation, comparison and promotion routes must exist."
  }

  assert {
    condition     = !aws_s3_bucket.test.force_destroy
    error_message = "The test bucket must retain Terraform's nonempty bucket deletion protection."
  }
}
