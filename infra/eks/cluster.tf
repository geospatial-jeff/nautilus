data "aws_iam_policy_document" "cluster_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["eks.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "cluster" {
  name               = "${var.project}-cluster"
  assume_role_policy = data.aws_iam_policy_document.cluster_assume.json
}

resource "aws_iam_role_policy_attachment" "cluster" {
  role       = aws_iam_role.cluster.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonEKSClusterPolicy"
}

resource "aws_eks_cluster" "tests" {
  name     = var.project
  role_arn = aws_iam_role.cluster.arn
  version  = var.kubernetes_version

  # The API server is reached from the internet, by whoever AWS lets in: a developer's kubectl has no other way to
  # a cluster in a network of its own.
  vpc_config {
    subnet_ids = aws_subnet.public[*].id
  }

  # Who may use the cluster is decided in AWS and not in a ConfigMap of the cluster. The identity that creates the
  # cluster is its administrator; `aws_eks_access_entry` admits another.
  access_config {
    authentication_mode                         = "API"
    bootstrap_cluster_creator_admin_permissions = true
  }

  depends_on = [aws_iam_role_policy_attachment.cluster]
}

# Gives a pod the credentials of the role that `aws_eks_pod_identity_association` names for its service account.
# After the nodes, because it runs on each of them and is not ready without one.
resource "aws_eks_addon" "pod_identity" {
  cluster_name = aws_eks_cluster.tests.name
  addon_name   = "eks-pod-identity-agent"
  depends_on   = [aws_eks_node_group.nodes]
}
