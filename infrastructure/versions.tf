terraform {
  required_version = ">= 1.8"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = ">= 6.56, < 7"
    }
  }
}

provider "aws" {
  region = var.aws_region
}
