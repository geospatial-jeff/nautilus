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

# What a node needs to join the cluster, give its pods addresses and pull images, and Session Manager for a shell
# on it without SSH. A node may not read the bucket: the pods of the tests get that from a role of their own.
resource "aws_iam_role_policy_attachment" "node" {
  for_each = toset([
    "AmazonEKSWorkerNodePolicy",
    "AmazonEKS_CNI_Policy",
    "AmazonEC2ContainerRegistryReadOnly",
    "AmazonSSMManagedInstanceCore",
  ])
  role       = aws_iam_role.node.name
  policy_arn = "arn:aws:iam::aws:policy/${each.value}"
}

resource "aws_eks_node_group" "nodes" {
  cluster_name = aws_eks_cluster.tests.name
  # Named after the type, so that nodes of another type have another name and can start before these go: see
  # `lifecycle` below.
  node_group_name = "${var.project}-${replace(var.instance_type, ".", "-")}"
  node_role_arn   = aws_iam_role.node.arn
  # One zone: the tests time what pods send each other, and between zones that is slower and is billed.
  subnet_ids     = [aws_subnet.public[0].id]
  ami_type       = var.architecture == "arm64" ? "AL2023_ARM_64_STANDARD" : "AL2023_x86_64_STANDARD"
  instance_types = [var.instance_type]
  # Not spot: a node that is taken away fails a run, and the tests compare times of the same machines.
  capacity_type = "ON_DEMAND"
  # The image is 0.4 GB, and a store that the tests make keeps 5.8 GB of trip records on its node.
  disk_size = 30

  scaling_config {
    desired_size = var.nodes
    min_size     = 0
    max_size     = max(var.nodes, 1)
  }

  # AWS takes many minutes to remove a node group, and longer when its machines never started. The cluster has
  # the new nodes in the meantime.
  lifecycle {
    create_before_destroy = true
  }

  depends_on = [aws_iam_role_policy_attachment.node]
}

# The node of Prometheus. A test times a pod that has one of the two CPUs of its node, so Prometheus must not run
# beside it: the taint keeps every pod away that does not ask for this node, and monitoring/prometheus.yaml has
# Prometheus, its operator and kube-state-metrics ask for it.
resource "aws_eks_node_group" "monitoring" {
  cluster_name    = aws_eks_cluster.tests.name
  node_group_name = "${var.project}-monitoring-${replace(var.monitoring_instance_type, ".", "-")}"
  node_role_arn   = aws_iam_role.node.arn
  # The zone of the other nodes, so that what they send here is not billed.
  subnet_ids = [aws_subnet.public[0].id]
  # Not `architecture`: the images of the chart are built for both, and the nautilus image never runs here.
  ami_type       = "AL2023_x86_64_STANDARD"
  instance_types = [var.monitoring_instance_type]
  capacity_type  = "ON_DEMAND"
  # Prometheus keeps what it records on this disk: monitoring/prometheus.yaml says how much.
  disk_size = 30

  labels = {
    role = "monitoring"
  }

  taint {
    key    = "role"
    value  = "monitoring"
    effect = "NO_SCHEDULE"
  }

  # Runs while the other nodes do, so `make down` stops paying for it too.
  scaling_config {
    desired_size = var.nodes > 0 ? 1 : 0
    min_size     = 0
    max_size     = 1
  }

  lifecycle {
    create_before_destroy = true
  }

  depends_on = [aws_iam_role_policy_attachment.node]
}
