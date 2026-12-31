variable "aws_profile" {
  description = <<-EOT
    The AWS profile of the account. It has no default, so that nothing committed names an account: set it in a
    local terraform.tfvars, which git ignores.
  EOT
  type        = string
}

variable "region" {
  description = <<-EOT
    The region of everything here. The image repository and the bucket are in it too, so nothing that a pod pulls
    or reads crosses regions.
  EOT
  type        = string
  default     = "us-east-2"
}

variable "project" {
  description = "The name of the cluster and of the image repository, and the start of every other name."
  type        = string
  default     = "nautilus-eks"
}

variable "kubernetes_version" {
  description = "Of the cluster and its nodes."
  type        = string
  default     = "1.37"
}

variable "instance_type" {
  description = <<-EOT
    Of the nodes. It needs 2 vCPUs and 4 GiB: a pod of the tests has one CPU and 2 GiB, and Kubernetes takes some
    of every node. c7i-flex.large is the cheapest such type that an AWS account on the free plan may launch.
  EOT
  type        = string
  default     = "c7i-flex.large"
}

variable "architecture" {
  description = <<-EOT
    Of `instance_type`: x86_64 or arm64. `make ship` builds the image for it.
  EOT
  type        = string
  default     = "x86_64"
  validation {
    condition     = contains(["x86_64", "arm64"], var.architecture)
    error_message = "architecture is x86_64 or arm64."
  }
}

variable "nodes" {
  description = <<-EOT
    How many nodes run. 6 gives each pod of the cluster tests a node of its own: the pod that calls, three daemons,
    the server of the satellite images, and the store when the tests make one. 0 keeps the cluster and stops paying
    for machines; `make down` sets it.
  EOT
  type        = number
  default     = 6
}

variable "monitoring_instance_type" {
  description = <<-EOT
    Of the one node that Prometheus runs on: x86_64, with 8 GiB. m7i-flex.large is the cheapest such type that an
    AWS account on the free plan may launch.
  EOT
  type        = string
  default     = "m7i-flex.large"
}

variable "tests_namespace" {
  description = <<-EOT
    The namespace whose pods may read and write the bucket. `benchmarks/cluster/run.py` makes its pods in
    `nautilus-tests`.
  EOT
  type        = string
  default     = "nautilus-tests"
}

variable "vpc_cidr" {
  description = "Of the network of the cluster. Any private range, because nothing is peered with it."
  type        = string
  default     = "10.43.0.0/16"
}
