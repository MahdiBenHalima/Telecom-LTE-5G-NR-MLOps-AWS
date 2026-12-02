
data "aws_vpc" "default" {
  default = true
}

resource "aws_security_group" "radio_api" {
  name_prefix = "${var.project_name}-api-"
  description = "Security group for Radio MLOps FastAPI"
  vpc_id      = data.aws_vpc.default.id

  tags = {
    Name = "${var.project_name}-api-sg"
  }
}

resource "aws_vpc_security_group_egress_rule" "allow_outbound" {
  security_group_id = aws_security_group.radio_api.id

  ip_protocol = "-1"
  cidr_ipv4   = "0.0.0.0/0"

  description = "Allow outbound traffic"
}

resource "aws_instance" "radio_api" {
  ami                    = var.ami_id
  instance_type          = var.instance_type
  iam_instance_profile   = var.iam_instance_profile
  subnet_id              = var.subnet_id
  user_data              = file("${path.module}/user_data.sh")
  vpc_security_group_ids = [aws_security_group.radio_api.id]

  associate_public_ip_address = true

  root_block_device {
    volume_size = 12
    volume_type = "gp3"
    encrypted   = true
  }


  metadata_options {
    http_endpoint               = "enabled"
    http_tokens                 = "required"
    http_put_response_hop_limit = 2
  }


  tags = {
    Name = "${var.project_name}-api"
  }
}

resource "aws_ecr_repository" "radio_api" {
  name                 = "${var.project_name}-api"
  image_tag_mutability = "MUTABLE"

  image_scanning_configuration {
    scan_on_push = true
  }

  encryption_configuration {
    encryption_type = "AES256"
  }

  tags = {
    Name = "${var.project_name}-api-ecr"
  }
}

