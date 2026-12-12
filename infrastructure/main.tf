resource "aws_dynamodb_table" "playbook" {
  name         = var.playbook_table_name
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "pk"
  range_key    = "sk"

  attribute {
    name = "pk"
    type = "S"
  }

  attribute {
    name = "sk"
    type = "S"
  }
}

resource "aws_dynamodb_table" "audit_feedback" {
  name         = var.audit_feedback_table_name
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "pk"
  range_key    = "sk"

  attribute {
    name = "pk"
    type = "S"
  }

  attribute {
    name = "sk"
    type = "S"
  }
}

resource "aws_bedrockagentcore_memory" "checkpoints" {
  name                  = var.memory_name
  event_expiry_duration = var.memory_event_expiry_days
}
