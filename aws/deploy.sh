#!/bin/bash

# AWS RAG System Deployment Script
# Kostengünstige Serverless-Deployment

set -e

# Configuration
STACK_NAME="rag-system"
ENVIRONMENT=${1:-dev}
REGION=${2:-eu-central-1}
BUCKET_NAME="rag-deployment-$(date +%s)"

echo "🚀 Deploying RAG System to AWS..."
echo "Environment: $ENVIRONMENT"
echo "Region: $REGION"
echo "Stack Name: $STACK_NAME"

# Check AWS CLI
if ! command -v aws &> /dev/null; then
    echo "❌ AWS CLI not found. Please install it first."
    exit 1
fi

# Check if AWS credentials are configured
if ! aws sts get-caller-identity &> /dev/null; then
    echo "❌ AWS credentials not configured. Please run 'aws configure' first."
    exit 1
fi

# Create deployment bucket
echo "📦 Creating deployment bucket..."
aws s3 mb s3://$BUCKET_NAME --region $REGION

# Create Lambda Layer
echo "🔧 Creating Lambda Layer..."
mkdir -p lambda-layer/python
pip install -r requirements.txt -t lambda-layer/python/
cd lambda-layer
zip -r ../lambda-layer.zip .
cd ..

# Upload Lambda Layer
echo "📤 Uploading Lambda Layer..."
aws s3 cp lambda-layer.zip s3://$BUCKET_NAME/

# Create Lambda function package
echo "📦 Creating Lambda function package..."
mkdir -p lambda-package
cp aws/lambda_function.py lambda-package/
cp -r src lambda-package/
cp requirements.txt lambda-package/
cd lambda-package
zip -r ../lambda-package.zip .
cd ..

# Upload Lambda package
echo "📤 Uploading Lambda package..."
aws s3 cp lambda-package.zip s3://$BUCKET_NAME/

# Create Secrets Manager entry for OpenAI API key
echo "🔐 Setting up OpenAI API key..."
if ! aws secretsmanager describe-secret --secret-id openai-api-key &> /dev/null; then
    echo "Please enter your OpenAI API key:"
    read -s OPENAI_API_KEY
    aws secretsmanager create-secret \
        --name openai-api-key \
        --description "OpenAI API Key for RAG System" \
        --secret-string "{\"api_key\":\"$OPENAI_API_KEY\"}" \
        --region $REGION
else
    echo "✅ OpenAI API key already exists in Secrets Manager"
fi

# Deploy CloudFormation stack
echo "☁️ Deploying CloudFormation stack..."
aws cloudformation deploy \
    --template-file aws/cloudformation.yml \
    --stack-name $STACK_NAME-$ENVIRONMENT \
    --parameter-overrides Environment=$ENVIRONMENT DeploymentBucket=$BUCKET_NAME \
    --capabilities CAPABILITY_NAMED_IAM \
    --region $REGION

# Get stack outputs
echo "📊 Getting deployment information..."
API_URL=$(aws cloudformation describe-stacks \
    --stack-name $STACK_NAME-$ENVIRONMENT \
    --region $REGION \
    --query 'Stacks[0].Outputs[?OutputKey==`ApiUrl`].OutputValue' \
    --output text)

BUCKET_NAME_OUTPUT=$(aws cloudformation describe-stacks \
    --stack-name $STACK_NAME-$ENVIRONMENT \
    --region $REGION \
    --query 'Stacks[0].Outputs[?OutputKey==`DocumentsBucketName`].OutputValue' \
    --output text)

echo "✅ Deployment completed successfully!"
echo ""
echo "🌐 API Gateway URL: $API_URL"
echo "📦 S3 Bucket: $BUCKET_NAME_OUTPUT"
echo ""
echo "🧪 Test the deployment:"
echo "curl -X GET $API_URL/health"
echo ""
echo "📚 Upload documents:"
echo "curl -X POST $API_URL/documents/upload -F 'file=@your-document.pdf'"
echo ""
echo "🔍 Query the system:"
echo "curl -X POST $API_URL/query \\"
echo "  -H 'Content-Type: application/json' \\"
echo "  -d '{\"question\":\"What is machine learning?\", \"strategy\":\"hybrid\"}'"
echo ""
echo "💰 Estimated monthly costs:"
echo "- Lambda: ~$5-15 (depending on usage)"
echo "- API Gateway: ~$1-5"
echo "- S3: ~$1-3 (depending on storage)"
echo "- DynamoDB: ~$1-5 (pay-per-request)"
echo "- Total: ~$8-28/month"
echo ""
echo "🧹 To clean up:"
echo "aws cloudformation delete-stack --stack-name $STACK_NAME-$ENVIRONMENT --region $REGION"
echo "aws s3 rb s3://$BUCKET_NAME --force"

# Cleanup temporary files
rm -rf lambda-layer lambda-package lambda-layer.zip lambda-package.zip 