
variable "aws_region" {
  description = "AWS region for the MLOps infrastructure"
  type        = string
  default     = "us-east-1"
}

variable "project_name" {
  description = "Project name used for AWS resource naming"
  type        = string
  default     = "radio-mlops"
}

variable "instance_type" {
  description = "EC2 instance type for FastAPI and Docker"
  type        = string
  default     = "t2.small"
}

variable "ami_id" {
  description = "Amazon Linux 2023 AMI in us-east-1"
  type        = string

}

variable "models_bucket" {
  description = "Existing S3 bucket containing XGBoost models"
  type        = string

}

variable "iam_instance_profile" {
  description = "Authorized EC2 instance profile name"
  type = string
}

variable "subnet_id" {
  description = "Subnet in the default VPC"
  type = string
}
