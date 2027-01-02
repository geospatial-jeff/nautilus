data "aws_iam_policy_document" "node_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ec2.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "node" {
  name               = "${var.project}-node"
  assume_role_policy = data.aws_iam_policy_document.node_assume.json
}

# What a node needs to join the cluster, give its pods addresses and pull images. A node may not read the bucket: the
# pods of the tests get that from a role of their own.
resource "aws_iam_role_policy_attachment" "node" {
  for_each = toset([
    "AmazonEKSWorkerNodePolicy",
    "AmazonEKS_CNI_Policy",
    "AmazonEC2ContainerRegistryReadOnly",
  ])
  role       = aws_iam_role.node.name
  policy_arn = "arn:aws:iam::aws:policy/${each.value}"
}

resource "aws_eks_node_group" "nodes" {
  cluster_name    = aws_eks_cluster.tests.name
  node_group_name = var.project
  node_role_arn   = aws_iam_role.node.arn
  # One zone: the tests time what pods send each other, and between zones that is slower and is billed.
  subnet_ids = [aws_subnet.public[0].id]
  ami_type   = "AL2023_x86_64_STANDARD"
  # 2 vCPUs and 4 GiB: a pod of the benchmarks has one CPU and 2 GiB, and Kubernetes takes some of every node. The
  # cheapest such type that an AWS account on the free plan may launch.
  instance_types = ["c7i-flex.large"]
  # Not spot: a node that is taken away fails a run, and the tests compare times of the same machines.
  capacity_type = "ON_DEMAND"
  # For the image, and for the 3.5 GB of temperatures that the calling pod writes before it copies them to the bucket.
  disk_size = 30

  scaling_config {
    desired_size = var.nodes
    min_size     = 0
    max_size     = max(var.nodes, 1)
  }

  depends_on = [aws_iam_role_policy_attachment.node]
}
