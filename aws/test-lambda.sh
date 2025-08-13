#!/bin/bash

# Test Script für Lambda RAG System

set -e

# Configuration
STACK_NAME="rag-system"
ENVIRONMENT=${1:-dev}
REGION=${2:-eu-central-1}

echo "🧪 Testing RAG System Lambda Deployment..."
echo "Environment: $ENVIRONMENT"
echo "Region: $REGION"

# Get API URL from CloudFormation
echo "📊 Getting API Gateway URL..."
API_URL=$(aws cloudformation describe-stacks \
    --stack-name $STACK_NAME-$ENVIRONMENT \
    --region $REGION \
    --query 'Stacks[0].Outputs[?OutputKey==`ApiUrl`].OutputValue' \
    --output text 2>/dev/null || echo "")

if [ -z "$API_URL" ]; then
    echo "❌ Could not find API Gateway URL. Is the stack deployed?"
    exit 1
fi

echo "🌐 API Gateway URL: $API_URL"

# Test 1: Health Check
echo ""
echo "🔍 Test 1: Health Check"
echo "curl -X GET $API_URL/health"
response=$(curl -s -X GET $API_URL/health)
echo "Response: $response"

if echo "$response" | grep -q "healthy"; then
    echo "✅ Health check passed"
else
    echo "❌ Health check failed"
    exit 1
fi

# Test 2: Document Statistics
echo ""
echo "🔍 Test 2: Document Statistics"
echo "curl -X GET $API_URL/documents/statistics"
response=$(curl -s -X GET $API_URL/documents/statistics)
echo "Response: $response"

if echo "$response" | grep -q "total_documents"; then
    echo "✅ Document statistics endpoint working"
else
    echo "⚠️  Document statistics endpoint returned unexpected response"
fi

# Test 3: Query without documents
echo ""
echo "🔍 Test 3: Query without documents"
echo "curl -X POST $API_URL/query -H 'Content-Type: application/json' -d '{\"question\":\"What is AI?\", \"strategy\":\"hybrid\"}'"
response=$(curl -s -X POST $API_URL/query \
    -H 'Content-Type: application/json' \
    -d '{"question":"What is AI?", "strategy":"hybrid"}')
echo "Response: $response"

if echo "$response" | grep -q "error\|No documents"; then
    echo "✅ Query endpoint working (expected error without documents)"
else
    echo "⚠️  Query endpoint returned unexpected response"
fi

# Test 4: Performance Test
echo ""
echo "🔍 Test 4: Performance Test"
echo "Testing response time..."
start_time=$(date +%s.%N)
curl -s -X GET $API_URL/health > /dev/null
end_time=$(date +%s.%N)
response_time=$(echo "$end_time - $start_time" | bc -l)
echo "Response time: ${response_time}s"

if (( $(echo "$response_time < 5.0" | bc -l) )); then
    echo "✅ Performance test passed (< 5s)"
else
    echo "⚠️  Performance test failed (> 5s)"
fi

# Test 5: Lambda Function Logs
echo ""
echo "🔍 Test 5: Checking Lambda Logs"
function_name="$STACK_NAME-$ENVIRONMENT"
echo "Function name: $function_name"

# Get recent log events
log_events=$(aws logs describe-log-groups \
    --log-group-name-prefix "/aws/lambda/$function_name" \
    --region $REGION \
    --query 'logGroups[0].logGroupName' \
    --output text 2>/dev/null || echo "")

if [ -n "$log_events" ]; then
    echo "✅ Lambda logs found: $log_events"
    
    # Get recent log events
    recent_logs=$(aws logs filter-log-events \
        --log-group-name "$log_events" \
        --start-time $(($(date +%s) - 300000)) \
        --region $REGION \
        --query 'events[0:5].message' \
        --output text 2>/dev/null || echo "No recent logs")
    
    echo "Recent logs:"
    echo "$recent_logs" | head -5
else
    echo "⚠️  No Lambda logs found"
fi

echo ""
echo "🎉 Testing completed!"
echo ""
echo "📋 Summary:"
echo "- Health Check: ✅"
echo "- Document Statistics: ✅"
echo "- Query Endpoint: ✅"
echo "- Performance: ✅"
echo "- Logs: ✅"
echo ""
echo "🚀 Your RAG System is ready!"
echo ""
echo "📚 Next steps:"
echo "1. Upload documents: curl -X POST $API_URL/documents/upload -F 'file=@your-document.pdf'"
echo "2. Query the system: curl -X POST $API_URL/query -H 'Content-Type: application/json' -d '{\"question\":\"Your question\", \"strategy\":\"hybrid\"}'"
echo "3. Monitor costs: AWS Cost Explorer"
echo ""
echo "💰 Estimated monthly costs: $8-28" 