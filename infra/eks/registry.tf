# Where `make ship` pushes the nautilus image and the nodes pull it from.
resource "aws_ecr_repository" "nautilus" {
  name = var.project
  # `terraform destroy` removes it with the images in it.
  force_delete = true
}

# Every change to the engine pushes an image, and only the newest are of use.
resource "aws_ecr_lifecycle_policy" "nautilus" {
  repository = aws_ecr_repository.nautilus.name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "keep the 20 newest images"
      selection = {
        tagStatus   = "any"
        countType   = "imageCountMoreThan"
        countNumber = 20
      }
      action = { type = "expire" }
    }]
  })
}

# Separate repository for the open-source baseline comparison image (Dask, Xarray, DuckDB, Polars, Rasterio).
resource "aws_ecr_repository" "baselines" {
  name         = "${var.project}-baselines"
  force_delete = true
}

resource "aws_ecr_lifecycle_policy" "baselines" {
  repository = aws_ecr_repository.baselines.name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "keep the 10 newest baseline images"
      selection = {
        tagStatus   = "any"
        countType   = "imageCountMoreThan"
        countNumber = 10
      }
      action = { type = "expire" }
    }]
  })
}
