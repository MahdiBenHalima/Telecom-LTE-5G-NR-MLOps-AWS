
output "ec2_instance_id" {
  description = "EC2 instance ID"
  value       = aws_instance.radio_api.id
}

output "ec2_public_ip" {
  description = "Public IP of the FastAPI server"
  value       = aws_instance.radio_api.public_ip
}

output "ecr_repository_url" {
  description = "ECR repository URL for Docker images"
  value       = aws_ecr_repository.radio_api.repository_url
}

output "security_group_id" {
  description = "Security group ID"
  value       = aws_security_group.radio_api.id
}

output "aws_region" {
  description = "AWS deployment region"
  value       = var.aws_region
}
