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

output "baselines_repository" {
  description = "Where the baseline comparison image (Dask/Xarray/DuckDB/Polars/Rasterio) is pushed."
  value       = aws_ecr_repository.baselines.repository_url
}

output "bucket" {
  description = "The bucket of the benchmarks."
  value       = aws_s3_bucket.tests.bucket
}
