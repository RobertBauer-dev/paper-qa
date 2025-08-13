# AWS RAG System Deployment Makefile

.PHONY: help deploy test clean build-layer

# Configuration
STACK_NAME = rag-system
ENVIRONMENT ?= dev
REGION ?= eu-central-1

help:
	@echo "🚀 AWS RAG System Deployment Commands"
	@echo ""
	@echo "📦 Build & Deploy:"
	@echo "  build-layer     Build Lambda layer with dependencies"
	@echo "  deploy          Deploy RAG system to AWS Lambda"
	@echo "  deploy-prod     Deploy to production environment"
	@echo ""
	@echo "🧪 Testing:"
	@echo "  test            Test deployed Lambda function"
	@echo "  test-prod       Test production deployment"
	@echo ""
	@echo "🧹 Cleanup:"
	@echo "  clean           Clean up local build files"
	@echo "  destroy         Delete AWS CloudFormation stack"
	@echo "  destroy-prod    Delete production stack"
	@echo ""
	@echo "📊 Monitoring:"
	@echo "  logs            Show Lambda function logs"
	@echo "  status          Show stack status"
	@echo ""
	@echo "Usage: make <command> [ENVIRONMENT=dev|prod] [REGION=eu-central-1]"

build-layer:
	@echo "🔧 Building Lambda Layer..."
	@chmod +x build-lambda-layer.sh
	@./build-lambda-layer.sh

deploy: build-layer
	@echo "🚀 Deploying RAG System to AWS..."
	@chmod +x deploy.sh
	@./deploy.sh $(ENVIRONMENT) $(REGION)

deploy-prod:
	@echo "🚀 Deploying to PRODUCTION..."
	@$(MAKE) deploy ENVIRONMENT=prod

test:
	@echo "🧪 Testing RAG System..."
	@chmod +x test-lambda.sh
	@./test-lambda.sh $(ENVIRONMENT) $(REGION)

test-prod:
	@echo "🧪 Testing PRODUCTION deployment..."
	@$(MAKE) test ENVIRONMENT=prod

clean:
	@echo "🧹 Cleaning up build files..."
	@rm -rf lambda-layer lambda-layer.zip
	@rm -rf lambda-package lambda-package.zip
	@echo "✅ Cleanup completed"

destroy:
	@echo "🗑️  Deleting CloudFormation stack..."
	@aws cloudformation delete-stack \
		--stack-name $(STACK_NAME)-$(ENVIRONMENT) \
		--region $(REGION)
	@echo "✅ Stack deletion initiated"
	@echo "💡 Check AWS Console for completion"

destroy-prod:
	@echo "🗑️  Deleting PRODUCTION stack..."
	@$(MAKE) destroy ENVIRONMENT=prod

logs:
	@echo "📊 Showing Lambda logs..."
	@aws logs describe-log-groups \
		--log-group-name-prefix "/aws/lambda/$(STACK_NAME)-$(ENVIRONMENT)" \
		--region $(REGION) \
		--query 'logGroups[0].logGroupName' \
		--output text | xargs -I {} aws logs filter-log-events \
		--log-group-name {} \
		--start-time $$(($$(date +%s) - 3600000)) \
		--region $(REGION) \
		--query 'events[0:10].message' \
		--output text

status:
	@echo "📊 Stack status:"
	@aws cloudformation describe-stacks \
		--stack-name $(STACK_NAME)-$(ENVIRONMENT) \
		--region $(REGION) \
		--query 'Stacks[0].{Status:StackStatus,LastUpdated:LastUpdatedTime}' \
		--output table

# Quick commands
quick-deploy: clean deploy
quick-test: test
quick-destroy: destroy clean
