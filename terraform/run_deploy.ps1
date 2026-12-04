
$ErrorActionPreference = "Stop"

$Region = "us-east-1"
$Tag = if ($env:IMAGE_TAG) {
    $env:IMAGE_TAG
} else {
    "latest"
}

if ($Tag -notmatch '^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$') {
    throw "Invalid Docker image tag: $Tag"
}

Write-Host "Docker version to deploy: $Tag"

Set-Location $PSScriptRoot

# Get EC2 instance ID from Terraform
$InstanceId = terraform output -raw ec2_instance_id

if ($LASTEXITCODE -ne 0 -or !$InstanceId) {
    throw "EC2 instance ID unavailable."
}

# Read deployment script
$Script = Get-Content ".\deploy.sh" -Raw

# Encode script to preserve special characters
$Encoded = [Convert]::ToBase64String(
    [Text.Encoding]::UTF8.GetBytes($Script)
)

# Prepare SSM command
$Commands = @(
    "echo '$Encoded' | base64 -d > /tmp/radio-mlops-deploy.sh",
    "chmod +x /tmp/radio-mlops-deploy.sh",
    "sudo bash /tmp/radio-mlops-deploy.sh '$Tag'"
)

$Parameters = @{
    commands = $Commands
} | ConvertTo-Json -Compress -Depth 5

$ParametersFile = Join-Path $env:TEMP "radio-mlops-ssm-parameters.json"
[System.IO.File]::WriteAllText(
    $ParametersFile,
    $Parameters,
    [System.Text.UTF8Encoding]::new($false)
)

# Send deployment command
$CommandId = aws ssm send-command `
    --instance-ids $InstanceId `
    --document-name "AWS-RunShellScript" `
    --parameters "file://$ParametersFile" `
    --region $Region `
    --query "Command.CommandId" `
    --output text

if ($LASTEXITCODE -ne 0 -or !$CommandId) {
    throw "Failed to send SSM command."
}

Write-Host "SSM command submitted: $CommandId"

# Wait for completion
aws ssm wait command-executed `
    --command-id $CommandId `
    --instance-id $InstanceId `
    --region $Region

# Display command result
aws ssm get-command-invocation `
    --command-id $CommandId `
    --instance-id $InstanceId `
    --region $Region `
    --query "{Status:Status,Output:StandardOutputContent,Errors:StandardErrorContent}" `
    --output json

if ($LASTEXITCODE -ne 0) {
    throw "Unable to retrieve SSM command result."
}
