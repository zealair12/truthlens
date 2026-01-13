#!/bin/bash
# Demo script for TruthLens API

API_URL="http://localhost:8000"

echo "=== TruthLens API Demo ==="
echo ""

# Health check
echo "1. Health check:"
curl -s "$API_URL/health" | jq .
echo ""

# Analyze video from URL (example)
echo "2. Analyze video from URL:"
TASK_ID=$(curl -s -X POST "$API_URL/analyze/video" \
  -H "Content-Type: application/json" \
  -d '{"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"}' | jq -r '.task_id')

echo "Task ID: $TASK_ID"
echo ""

# Poll for result
echo "3. Polling for result (max 10 attempts):"
for i in {1..10}; do
  RESULT=$(curl -s "$API_URL/tasks/$TASK_ID")
  STATUS=$(echo "$RESULT" | jq -r '.status')
  
  if [ "$STATUS" != "processing" ]; then
    echo "$RESULT" | jq .
    break
  fi
  
  echo "Attempt $i: Still processing..."
  sleep 5
done

echo ""
echo "=== Demo Complete ==="

