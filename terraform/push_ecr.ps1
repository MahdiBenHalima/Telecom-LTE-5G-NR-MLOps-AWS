
param(
    [string]$Tag = "latest",
    [string]$Region = "us-east-1",
    [string]$Repository = "radio-mlops-api"
)

$ErrorActionPreference = "Stop"

# Get AWS account ID
$AccountId = aws sts get-caller-identity --query Account --output text

if ($LASTEXITCODE -ne 0) {
    throw "AWS authentication failed"
}

$Registry = "${AccountId}.dkr.ecr.${Region}.amazonaws.com"
$Image = "${Registry}/${Repository}:${Tag}"

Write-Host "=========================================="
Write-Host "RADIO MLOPS - DOCKER TO AMAZON ECR"
Write-Host "=========================================="
Write-Host "Region: $Region"
Write-Host "Repository: $Repository"
Write-Host "Tag: $Tag"
Write-Host "Image: $Image"

# Authenticate Docker to ECR
cmd /c "aws ecr get-login-password --region $Region | docker login --username AWS --password-stdin $Registry"

if ($LASTEXITCODE -ne 0) {
    throw "Docker login to ECR failed"
}

# Build from project root
Push-Location (Join-Path $PSScriptRoot "..")

try {
    docker build --platform linux/amd64 -t "${Repository}:${Tag}" .

    if ($LASTEXITCODE -ne 0) {
        throw "Docker build failed"
    }

    # Tag for ECR
    docker tag "${Repository}:${Tag}" $Image

    if ($LASTEXITCODE -ne 0) {
        throw "Docker tag failed"
    }

    # Push to ECR
    docker push $Image

    if ($LASTEXITCODE -ne 0) {
        throw "Docker push failed"
    }
}
finally {
    Pop-Location
}

Write-Host ""
Write-Host "Image successfully pushed to ECR:"
Write-Host $Image
