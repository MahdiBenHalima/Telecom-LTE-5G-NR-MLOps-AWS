
$ErrorActionPreference = "Stop"

$Region = "us-east-1"
Set-Location $PSScriptRoot

$InstanceId = terraform output -raw ec2_instance_id

if ($LASTEXITCODE -ne 0 -or !$InstanceId) {
    throw "EC2 instance ID unavailable"
}

$Commands = @(
    "set -e",
    "echo '=== FastAPI health ==='",
    "curl -fsS http://127.0.0.1:8000/health",
    "echo",
    "echo '=== Monitoring ==='",
    "curl -fsS http://127.0.0.1:8000/monitoring",
    "echo",
    "echo '=== Docker container ==='",
    "docker ps --filter name=radio-mlops-api",
    "echo '=== Container logs ==='",
    "docker logs --tail 20 radio-mlops-api"
)

$Parameters = @{ commands = $Commands } |
    ConvertTo-Json -Compress -Depth 5

$ParametersFile = Join-Path $env:TEMP "radio-mlops-test-parameters.json"

[System.IO.File]::WriteAllText(
    $ParametersFile,
    $Parameters,
    [System.Text.UTF8Encoding]::new($false)
)

$CommandId = aws ssm send-command `
    --instance-ids $InstanceId `
    --document-name "AWS-RunShellScript" `
    --parameters "file://$ParametersFile" `
    --region $Region `
    --query "Command.CommandId" `
    --output text

if ($LASTEXITCODE -ne 0 -or !$CommandId) {
    throw "Failed to submit API tests"
}

Write-Host "SSM command: $CommandId"

aws ssm wait command-executed `
    --command-id $CommandId `
    --instance-id $InstanceId `
    --region $Region

aws ssm get-command-invocation `
    --command-id $CommandId `
    --instance-id $InstanceId `
    --region $Region `
    --query "{Status:Status,Output:StandardOutputContent,Errors:StandardErrorContent}" `
    --output json
