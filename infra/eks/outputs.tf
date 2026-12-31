# What the Makefile reads.

output "aws_profile" {
  value = var.aws_profile
}

output "region" {
  value = var.region
}

output "cluster" {
  description = "The name of the cluster."
  value       = aws_eks_cluster.tests.name
}

output "repository" {
  description = "Where the nautilus image is pushed, without a tag."
  value       = aws_ecr_repository.nautilus.repository_url
}

output "platform" {
  description = "What the image is built for: the architecture of the nodes, as Docker names it."
  value       = var.architecture == "arm64" ? "linux/arm64" : "linux/amd64"
}

output "bucket" {
  description = "The bucket of the tests' inputs."
  value       = aws_s3_bucket.tests.bucket
}
