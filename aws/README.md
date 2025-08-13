# 🚀 AWS Lambda Deployment für RAG System

Kostengünstige Serverless-Deployment für dein RAG (Retrieval-Augmented Generation) System.

## 📊 Architektur

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Frontend      │    │   API Gateway   │    │   Lambda        │
│   (S3 Static)   │◄──►│   (Serverless)  │◄──►│   (Serverless)  │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                                        │
                                                        ▼
                                               ┌─────────────────┐
                                               │   S3 (Vector DB)│
                                               │   + DynamoDB    │
                                               └─────────────────┘
```

## 💰 Kosten

**Monatliche Kosten: $8-28**
- Lambda: ~$5-15 (pay-per-use)
- API Gateway: ~$1-5
- S3: ~$1-3 (storage)
- DynamoDB: ~$1-5 (pay-per-request)

## 🛠️ Voraussetzungen

1. **AWS CLI installiert und konfiguriert**
   ```bash
   # AWS CLI installieren
   curl "https://awscli.amazonaws.com/AWSCLIV2.pkg" -o "AWSCLIV2.pkg"
   sudo installer -pkg AWSCLIV2.pkg -target /
   
   # Konfigurieren
   aws configure
   ```

2. **OpenAI API Key**
   - Erstelle einen Account auf [OpenAI](https://platform.openai.com/)
   - Generiere einen API Key

3. **Docker** (optional, für lokales Testen)
   ```bash
   # macOS
   brew install docker
   ```

## 🚀 Deployment

### Schritt 1: Lambda Layer erstellen

```bash
# Script ausführbar machen
chmod +x aws/build-lambda-layer.sh

# Lambda Layer bauen
./aws/build-lambda-layer.sh
```

### Schritt 2: Deployment ausführen

```bash
# Script ausführbar machen
chmod +x aws/deploy.sh

# Deployment starten
./aws/deploy.sh dev eu-central-1
```

Das Script wird:
- ✅ Lambda Layer erstellen und hochladen
- ✅ CloudFormation Stack deployen
- ✅ OpenAI API Key in Secrets Manager speichern
- ✅ API Gateway URL ausgeben

### Schritt 3: Testen

```bash
# Script ausführbar machen
chmod +x aws/test-lambda.sh

# Tests ausführen
./aws/test-lambda.sh dev eu-central-1
```

## 📡 API Endpoints

Nach dem Deployment erhältst du eine API Gateway URL wie:
`https://abc123.execute-api.eu-central-1.amazonaws.com/dev`

### Health Check
```bash
curl -X GET https://your-api-url/dev/health
```

### Dokument hochladen
```bash
curl -X POST https://your-api-url/dev/documents/upload \
  -F 'file=@your-document.pdf'
```

### RAG Query
```bash
curl -X POST https://your-api-url/dev/query \
  -H 'Content-Type: application/json' \
  -d '{
    "question": "What is machine learning?",
    "strategy": "hybrid"
  }'
```

### Dokument-Statistiken
```bash
curl -X GET https://your-api-url/dev/documents/statistics
```

## 🔧 Konfiguration

### Umgebungsvariablen

Die Lambda-Funktion verwendet folgende Umgebungsvariablen:

```bash
ENVIRONMENT=dev
OPENAI_API_KEY={{resolve:secretsmanager:openai-api-key:SecretString:api_key}}
VECTOR_DB_PATH=/tmp/vector_db
```

### Retrieval-Strategien

Das System unterstützt verschiedene Retrieval-Strategien:

- **dense**: Vector-basierte Suche
- **sparse**: BM25-basierte Suche  
- **hybrid**: Kombination aus dense und sparse
- **compression**: Kontextuelle Kompression

## 📊 Monitoring

### CloudWatch Logs
```bash
# Lambda Logs anzeigen
aws logs describe-log-groups --log-group-name-prefix "/aws/lambda/rag-system-dev"

# Recent Logs
aws logs filter-log-events \
  --log-group-name "/aws/lambda/rag-system-dev" \
  --start-time $(($(date +%s) - 3600000))
```

### CloudWatch Metrics
- Lambda Invocations
- Lambda Duration
- Lambda Errors
- API Gateway Requests
- API Gateway Latency

### Cost Monitoring
```bash
# Kosten der letzten 30 Tage
aws ce get-cost-and-usage \
  --time-period Start=2024-01-01,End=2024-01-31 \
  --granularity MONTHLY \
  --metrics BlendedCost \
  --group-by Type=DIMENSION,Key=SERVICE
```

## 🔒 Sicherheit

### IAM Roles
- **LambdaExecutionRole**: Basis-Lambda-Berechtigungen
- **RAGSystemPolicy**: S3 und DynamoDB Zugriff

### Secrets Manager
- OpenAI API Key wird sicher in AWS Secrets Manager gespeichert
- Automatische Rotation möglich

### VPC (Optional)
Für zusätzliche Sicherheit kann die Lambda-Funktion in einer VPC ausgeführt werden.

## 🧹 Cleanup

```bash
# CloudFormation Stack löschen
aws cloudformation delete-stack \
  --stack-name rag-system-dev \
  --region eu-central-1

# S3 Bucket leeren und löschen
aws s3 rb s3://your-deployment-bucket --force

# Secrets Manager löschen
aws secretsmanager delete-secret \
  --secret-id openai-api-key \
  --force-delete-without-recovery
```

## 🚨 Troubleshooting

### Häufige Fehler

1. **Lambda Layer zu groß (>250MB)**
   ```bash
   # Layer-Größe reduzieren
   ./aws/build-lambda-layer.sh
   # Entferne unnötige Pakete aus requirements-lambda.txt
   ```

2. **Timeout-Fehler**
   - Lambda Timeout auf 300s erhöht
   - Für längere Verarbeitung: ECS Fargate verwenden

3. **Memory-Fehler**
   - Lambda Memory auf 1024MB erhöht
   - Für größere Modelle: ECS Fargate verwenden

4. **Import-Fehler**
   ```bash
   # Dependencies neu installieren
   pip install -r aws/requirements-lambda.txt
   ```

### Debugging

```bash
# Lambda-Funktion lokal testen
python -c "
import json
from aws.lambda_function import lambda_handler

event = {
    'httpMethod': 'GET',
    'path': '/health'
}

result = lambda_handler(event, None)
print(json.dumps(result, indent=2))
"
```

## 📈 Skalierung

### Auto-Scaling
- Lambda skaliert automatisch von 0 auf 1000+ Instanzen
- Keine manuelle Konfiguration erforderlich

### Performance-Optimierung
- **Provisioned Concurrency**: Für konsistente Performance
- **Reserved Concurrency**: Für Kostenvorhersage
- **Memory-Optimierung**: Mehr Memory = mehr CPU

### Limits
- **Timeout**: 15 Minuten (900 Sekunden)
- **Memory**: 10 GB
- **Payload**: 6 MB (synchron), 256 MB (asynchron)
- **Concurrent Executions**: 1000 (Standard)

## 🔄 Updates

### Code-Update
```bash
# Neues Deployment
./aws/deploy.sh dev eu-central-1
```

### Dependencies-Update
```bash
# Lambda Layer neu bauen
./aws/build-lambda-layer.sh
./aws/deploy.sh dev eu-central-1
```

## 📚 Weitere Ressourcen

- [AWS Lambda Best Practices](https://docs.aws.amazon.com/lambda/latest/dg/best-practices.html)
- [Serverless Framework](https://www.serverless.com/) (Alternative)
- [AWS SAM](https://aws.amazon.com/serverless/sam/) (Alternative)
- [Cost Optimization](https://aws.amazon.com/lambda/pricing/)

## 🆘 Support

Bei Problemen:
1. CloudWatch Logs prüfen
2. AWS Health Dashboard
3. AWS Support (falls verfügbar)
4. GitHub Issues (falls Open Source) 