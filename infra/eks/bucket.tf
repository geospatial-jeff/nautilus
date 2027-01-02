data "aws_caller_identity" "current" {}

# The inputs and the expected results of the benchmarks. It stays when the nodes go, so they are made once.
resource "aws_s3_bucket" "tests" {
  # With the account, because the name of a bucket must be the only one of all accounts.
  bucket = "${var.project}-${data.aws_caller_identity.current.account_id}"
  # `terraform destroy` removes it with what is in it, all of which `make expected` and `make test` make again.
  force_destroy = true
}

resource "aws_s3_bucket_public_access_block" "tests" {
  bucket                  = aws_s3_bucket.tests.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# A copy that is cut short leaves parts that no listing shows and that are billed until they are removed.
resource "aws_s3_bucket_lifecycle_configuration" "tests" {
  bucket = aws_s3_bucket.tests.id
  rule {
    id     = "abort-unfinished-uploads"
    status = "Enabled"
    filter {}
    abort_incomplete_multipart_upload {
      days_after_initiation = 1
    }
  }
}

data "aws_iam_policy_document" "pods_assume" {
  statement {
    actions = ["sts:AssumeRole", "sts:TagSession"]
    principals {
      type        = "Service"
      identifiers = ["pods.eks.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "tests" {
  name               = "${var.project}-tests"
  assume_role_policy = data.aws_iam_policy_document.pods_assume.json
}

data "aws_iam_policy_document" "tests" {
  statement {
    actions   = ["s3:ListBucket"]
    resources = [aws_s3_bucket.tests.arn]
  }
  statement {
    actions   = ["s3:GetObject", "s3:PutObject", "s3:DeleteObject", "s3:AbortMultipartUpload"]
    resources = ["${aws_s3_bucket.tests.arn}/*"]
  }
}

resource "aws_iam_role_policy" "tests" {
  name   = "bucket"
  role   = aws_iam_role.tests.id
  policy = data.aws_iam_policy_document.tests.json
}

# Every pod of the namespace that `run.py` uses gets the role, without a key in a manifest or a secret: the pods
# name no service account, so they have the one called `default`.
resource "aws_eks_pod_identity_association" "tests" {
  cluster_name    = aws_eks_cluster.tests.name
  namespace       = "nautilus-tests"
  service_account = "default"
  role_arn        = aws_iam_role.tests.arn
}

# Same S3 role for the baseline comparison namespace (Dask + Xarray + single-node baselines).
resource "aws_eks_pod_identity_association" "baselines" {
  cluster_name    = aws_eks_cluster.tests.name
  namespace       = "dask-tests"
  service_account = "default"
  role_arn        = aws_iam_role.tests.arn
}
