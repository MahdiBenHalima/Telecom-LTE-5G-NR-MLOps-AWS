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
    "import json, urllib.request, urllib.error",
    "base = 'http://127.0.0.1:8000'",
    "tests = [",
    "  {",
    "    'technology': 'LTE',",
    "    'base_station': 'BS_SMOKE_TEST',",
    "    'sector': 'S1',",
    "    'timestamp': '2000-01-01T10:00:00+00:00',",
    "    'features': {",
    "      'rb_utilization': 50.0,",
    "      'rb_vs_mean_4': 0.0,",
    "      'hour': 10,",
    "      'rrc_users': 50.0,",
    "      'rb_rolling_mean_12': 50.0,",
    "      'rb_lag_96': 50.0,",
    "      'rb_rolling_mean_4': 50.0,",
    "      'day_of_week': 2,",
    "      'hour_sin': 0.5,",
    "      'rb_lag_48': 50.0",
    "    }",
    "  },",
    "  {",
    "    'technology': 'NR',",
    "    'base_station': 'BS_SMOKE_TEST',",
    "    'sector': 'S1',",
    "    'timestamp': '2000-01-01T10:00:00+00:00',",
    "    'features': {",
    "      'rb_utilization': 50.0,",
    "      'rb_lag_672': 50.0,",
    "      'rb_rolling_mean_4': 50.0,",
    "      'hour': 10,",
    "      'rb_rolling_mean_12': 50.0,",
    "      'rb_lag_96': 50.0,",
    "      'rb_lag_1': 50.0",
    "    }",
    "  }",
    "]",
    "for payload in tests:",
    "    print('===', payload['technology'], '===')",
    "    req = urllib.request.Request(base + '/predict', data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'}, method='POST')",
    "    try:",
    "        with urllib.request.urlopen(req, timeout=60) as response:",
    "            print('HTTP:', response.status)",
    "            print(response.read().decode())",
    "    except urllib.error.HTTPError as exc:",
    "        print('HTTP:', exc.code)",
    "        print(exc.read().decode())",
    "        raise",
    "print('=== MONITORING ===')",
    "with urllib.request.urlopen(base + '/monitoring', timeout=30) as response:",
    "    print('HTTP:', response.status)",
    "    print(response.read().decode())",
    "PY"
)

$Parameters = @{ commands = $Commands } |
    ConvertTo-Json -Compress -Depth 5

$File = Join-Path $env:TEMP "radio-mlops-prediction-test.json"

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
