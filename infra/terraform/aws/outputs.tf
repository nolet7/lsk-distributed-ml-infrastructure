output "cluster_name" {
  value = aws_eks_cluster.this.name
}

output "artifact_bucket" {
  value = aws_s3_bucket.artifacts.bucket
}

output "ecr_repository" {
  value = aws_ecr_repository.platform.repository_url
}

output "db_endpoint" {
  value = aws_db_instance.postgres.address
}

output "kubeconfig_command" {
  value = "aws eks update-kubeconfig --name ${aws_eks_cluster.this.name} --region ${var.region}"
}
