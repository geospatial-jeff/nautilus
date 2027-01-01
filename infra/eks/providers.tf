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
