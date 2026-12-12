variable "aws_region" {
  description = "AWS region for every resource."
  type        = string
  default     = "eu-west-1"
}

variable "playbook_table_name" {
  description = "DynamoDB table holding the legal playbook."
  type        = string
  default     = "LegalPlaybookTable"
}

variable "audit_feedback_table_name" {
  description = "DynamoDB table holding audit packets."
  type        = string
  default     = "ContractAuditAndFeedbackTable"
}

variable "memory_name" {
  description = "AgentCore memory used by the LangGraph checkpointer."
  type        = string
  default     = "vendor_contract_review_checkpoints"
}

variable "memory_event_expiry_days" {
  description = "Retention for checkpointer events in AgentCore memory."
  type        = number
  default     = 7

  validation {
    condition     = var.memory_event_expiry_days >= 7 && var.memory_event_expiry_days <= 365
    error_message = "AgentCore memory event expiry must be between 7 and 365 days."
  }
}
