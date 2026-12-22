output "cluster_name" {
  value = google_container_cluster.gke.name
}

output "cluster_location" {
  value = google_container_cluster.gke.location
}

output "artifact_registry" {
  value = google_artifact_registry_repository.images.name
}

output "artifact_bucket" {
  value = google_storage_bucket.artifacts.name
}

output "cloud_sql_connection" {
  value = google_sql_database_instance.postgres.connection_name
}

output "workload_service_account" {
  value = google_service_account.workload.email
}

output "gpu_pool_enabled" {
  value = var.enable_gpu_pool
}

output "get_credentials_command" {
  value = "gcloud container clusters get-credentials ${google_container_cluster.gke.name} --region ${var.region} --project ${var.project_id}"
}
