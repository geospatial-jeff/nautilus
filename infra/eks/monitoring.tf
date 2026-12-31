# Prometheus, which records the counters that no process of a run can read itself: those of the name server of the
# cluster, and those of each node's network. README.md, "What the cluster records", says how they are asked for.
#
# A public Helm chart at a fixed version. monitoring/prometheus.yaml has the settings that differ from the chart's
# defaults, each with its reason.

resource "helm_release" "prometheus" {
  name             = "kube-prometheus-stack"
  namespace        = "monitoring"
  create_namespace = true
  repository       = "https://prometheus-community.github.io/helm-charts"
  chart            = "kube-prometheus-stack"
  version          = "96.14.0"
  values           = [file("${path.module}/monitoring/prometheus.yaml")]
  timeout          = 600

  # The chart waits until its pods run, so the nodes come first. In the other direction the chart goes first,
  # while there are still nodes for what takes it away.
  depends_on = [aws_eks_node_group.monitoring, aws_eks_node_group.nodes]
}
