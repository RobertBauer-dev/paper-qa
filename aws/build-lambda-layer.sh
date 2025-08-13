#!/bin/bash

# Lambda Layer Builder für RAG System
# Optimiert für minimale Größe und maximale Performance

set -e

echo "🔧 Building Lambda Layer..."

# Cleanup previous builds
rm -rf lambda-layer lambda-layer.zip

# Create layer structure
mkdir -p lambda-layer/python

# Install dependencies to layer
echo "📦 Installing dependencies..."
pip install -r aws/requirements-lambda.txt -t lambda-layer/python/ --no-deps

# Remove unnecessary files to reduce size
echo "🧹 Optimizing layer size..."
cd lambda-layer/python

# Remove unnecessary files
find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
find . -type d -name "tests" -exec rm -rf {} + 2>/dev/null || true
find . -type d -name "test" -exec rm -rf {} + 2>/dev/null || true
find . -name "*.pyc" -delete 2>/dev/null || true
find . -name "*.pyo" -delete 2>/dev/null || true
find . -name "*.pyd" -delete 2>/dev/null || true

# Remove documentation
find . -name "*.md" -delete 2>/dev/null || true
find . -name "*.txt" -delete 2>/dev/null || true
find . -name "*.rst" -delete 2>/dev/null || true

# Remove unnecessary packages for Lambda
rm -rf matplotlib* 2>/dev/null || true
rm -rf seaborn* 2>/dev/null || true
rm -rf jupyter* 2>/dev/null || true
rm -rf ipython* 2>/dev/null || true
rm -rf notebook* 2>/dev/null || true

cd ../..

# Create zip file
echo "📦 Creating layer zip..."
cd lambda-layer
zip -r ../lambda-layer.zip . -x "*.pyc" "*.pyo" "__pycache__/*" "tests/*" "test/*"
cd ..

# Show layer size
LAYER_SIZE=$(du -h lambda-layer.zip | cut -f1)
echo "✅ Lambda Layer created: lambda-layer.zip ($LAYER_SIZE)"

# Check if layer is too large (>250MB)
LAYER_SIZE_BYTES=$(stat -f%z lambda-layer.zip 2>/dev/null || stat -c%s lambda-layer.zip 2>/dev/null || echo 0)
MAX_SIZE=262144000  # 250MB in bytes

if [ $LAYER_SIZE_BYTES -gt $MAX_SIZE ]; then
    echo "⚠️  Warning: Layer size ($LAYER_SIZE) is larger than 250MB"
    echo "   Consider removing more dependencies or using multiple layers"
else
    echo "✅ Layer size is within limits"
fi

echo ""
echo "📋 Next steps:"
echo "1. Upload layer to S3: aws s3 cp lambda-layer.zip s3://your-bucket/"
echo "2. Create layer in AWS: aws lambda publish-layer-version --layer-name rag-dependencies --content S3Bucket=your-bucket,S3Key=lambda-layer.zip --compatible-runtimes python3.11"
echo "3. Deploy with: ./aws/deploy.sh dev eu-central-1" 