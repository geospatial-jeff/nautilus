# A network of its own, which shares nothing with the rest of the account.
resource "aws_vpc" "cluster" {
  cidr_block           = var.vpc_cidr
  enable_dns_support   = true
  enable_dns_hostnames = true
  tags                 = { Name = var.project }
}

resource "aws_internet_gateway" "cluster" {
  vpc_id = aws_vpc.cluster.id
  tags   = { Name = var.project }
}

data "aws_availability_zones" "available" {
  state = "available"
}

# Public subnets and no NAT gateway, which would cost more than a node: a node has a public address and reaches the
# image repository, the bucket and the internet through the gateway above. Nothing reaches a node from outside,
# because the security group that EKS gives the nodes admits only the cluster itself. Two subnets, because EKS
# wants its control plane in two zones.
resource "aws_subnet" "public" {
  count                   = 2
  vpc_id                  = aws_vpc.cluster.id
  availability_zone       = data.aws_availability_zones.available.names[count.index]
  cidr_block              = cidrsubnet(var.vpc_cidr, 4, count.index)
  map_public_ip_on_launch = true
  tags                    = { Name = "${var.project}-${count.index}" }
}

resource "aws_route_table" "public" {
  vpc_id = aws_vpc.cluster.id
  route {
    cidr_block = "0.0.0.0/0"
    gateway_id = aws_internet_gateway.cluster.id
  }
  tags = { Name = var.project }
}

resource "aws_route_table_association" "public" {
  count          = 2
  subnet_id      = aws_subnet.public[count.index].id
  route_table_id = aws_route_table.public.id
}
