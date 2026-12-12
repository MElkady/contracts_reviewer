output "playbook_table_name" {
  description = "Copy into DDB_PLAYBOOK_TABLE."
  value       = aws_dynamodb_table.playbook.name
}

output "audit_feedback_table_name" {
  description = "Copy into DDB_AUDIT_FEEDBACK_TABLE."
  value       = aws_dynamodb_table.audit_feedback.name
}

output "agentcore_memory_id" {
  description = "Copy into AGENTCORE_MEMORY_ID."
  value       = aws_bedrockagentcore_memory.checkpoints.id
}
