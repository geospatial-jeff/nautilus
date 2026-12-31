provider "aws" {
  region  = var.region
  profile = var.aws_profile

  # Every resource of this stack has these tags, by which it is found in the account if the state is lost.
  default_tags {
    tags = {
      Project   = var.project
      ManagedBy = "terraform"
    }
  }
}

# Installs the charts of monitoring.tf. It asks the AWS CLI for a token on every call, as kubectl does, so no
# credential of the cluster is in the state.
provider "helm" {
  kubernetes = {
    host                   = aws_eks_cluster.tests.endpoint
    cluster_ca_certificate = base64decode(aws_eks_cluster.tests.certificate_authority[0].data)
    exec = {
      api_version = "client.authentication.k8s.io/v1beta1"
      command     = "aws"
      args = [
        "eks", "get-token", "--cluster-name", aws_eks_cluster.tests.name,
        "--region", var.region, "--profile", var.aws_profile,
      ]
    }
  }
}
