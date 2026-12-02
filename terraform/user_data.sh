#!/bin/bash
set -euxo pipefail

# Update packages
dnf update -y

# Install Docker and AWS CLI

# Install Docker
dnf install -y docker

# Install AWS CLI v2 if not already available
if ! command -v aws >/dev/null 2>&1; then
    dnf install -y unzip curl

    curl -fsSL \
      "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" \
      -o /tmp/awscliv2.zip

    unzip -q /tmp/awscliv2.zip -d /tmp

    /tmp/aws/install
fi


# Start SSM Agent if installed
if systemctl list-unit-files amazon-ssm-agent.service \
  --no-legend | grep -q amazon-ssm-agent; then
    systemctl enable --now amazon-ssm-agent
else
    echo "WARNING: SSM Agent not installed"
fi


# Start Docker automatically
systemctl enable --now docker

# Allow ec2-user to use Docker
usermod -aG docker ec2-user

# Create application directories
mkdir -p /opt/radio-mlops/models/final_candidates
mkdir -p /opt/radio-mlops/data

# Verify installations
docker --version
aws --version
