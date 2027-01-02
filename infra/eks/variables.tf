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

variable "nodes" {
  description = <<-EOT
    How many nodes run. 4 gives each pod of the benchmarks a node of its own. 0 keeps the cluster and stops paying
    for machines; `make down` sets it.
  EOT
  type        = number
  default     = 4
}
