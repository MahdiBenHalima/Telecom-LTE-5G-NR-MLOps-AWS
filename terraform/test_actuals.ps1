$ErrorActionPreference = "Stop"
$Region = "us-east-1"

Set-Location $PSScriptRoot

$InstanceId = terraform output -raw ec2_instance_id

if ($LASTEXITCODE -ne 0 -or !$InstanceId) {
    throw "EC2 instance ID unavailable"
}

$Commands = @(
    "set -e",
    "python3 - <<'PY'",
    "import json, urllib.request",
    "base = 'http://127.0.0.1:8000'",
    "for technology, actual in [('LTE', 50.0), ('NR', 50.0)]:",
    "    payload = {",
    "        'technology': technology,",
    "        'base_station': 'BS_SMOKE_TEST',",
    "        'sector': 'S1',",
    "        'timestamp': '2000-01-01T10:15:00+00:00',",
    "        'rb_utilization': actual",
    "    }",
    "    req = urllib.request.Request(base + '/actuals', data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'}, method='POST')",
    "    with urllib.request.urlopen(req, timeout=30) as response:",
    "        print('===', technology, 'ACTUAL ===')",
    "        print('HTTP:', response.status)",
    "        print(response.read().decode())",
    "print('=== MONITORING ===')",
    "with urllib.request.urlopen(base + '/monitoring', timeout=30) as response:",
    "    print('HTTP:', response.status)",
    "    print(response.read().decode())",
    "PY"
)
$Parameters = @{ commands = $Commands } |
    ConvertTo-Json -Compress -Depth 5

$File = Join-Path $env:TEMP "radio-mlops-actuals-test.json"

[System.IO.File]::WriteAllText(
    $File,
    $Parameters,
    [System.Text.UTF8Encoding]::new($false)
)

$CommandId = aws ssm send-command `
    --instance-ids $InstanceId `
    --document-name "AWS-RunShellScript" `
    --parameters "file://$File" `
    --region $Region `
    --query "Command.CommandId" `
    --output text

if ($LASTEXITCODE -ne 0 -or !$CommandId) {
    throw "Failed to submit prediction tests"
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

