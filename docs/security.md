# Security Documentation – RAG Customer Support API

## 1. Overview

The RAG Customer Support API uses API-key authentication to protect its chatbot and feedback endpoints.

The application is built with FastAPI and runs inside a Docker container. Security settings are provided through environment variables rather than hardcoded credentials.

## 2. Authentication

### API Key

The API uses the `X-API-Key` HTTP header to authenticate protected requests.

- The expected key is stored in the `API_KEY` environment variable.
- The application refuses to start if `API_KEY` is missing.
- Requests with a missing or invalid key receive HTTP `401 Unauthorized`.
- Key comparison uses Python's `secrets.compare_digest()` to reduce timing-based comparison risks.

Example:

```http
X-API-Key: YOUR_API_KEY
```

Never hardcode the API key in source code, Docker images, public repositories, or frontend applications.

## 3. Endpoint Security

| Endpoint | Authentication | Description |
|---|---|---|
| `GET /health` | Public | Health check for Docker and Azure |
| `POST /ask` | API Key required | Processes customer questions and returns answers with sources |
| `POST /feedback` | API Key required | Stores customer feedback |
| `GET /docs` | Public | Interactive Swagger API documentation |

The `/health` endpoint is intentionally public so infrastructure health checks can access it.

Although `/docs` is publicly accessible, protected API operations still require a valid API key.

## 4. Input Validation

The API uses Pydantic request models to validate incoming data.

### `/ask`

- `question`: Required, between 1 and 1000 characters.
- `k`: Number of retrieved chunks, between 1 and 10. Default: `2`.
- `use_rag`: Boolean. Default: `true`.
- Empty or whitespace-only questions are rejected.

### `/feedback`

- `question`: Required, between 1 and 1000 characters.
- `rating`: Must be either `up` or `down`.

Invalid request data receives HTTP `422 Unprocessable Entity`.

## 5. RAG Answer Safety

The chatbot uses retrieved knowledge-base content to answer customer questions.

A minimum retrieval score threshold is configured in the generation pipeline.

When the retrieved information is insufficient or does not meet the configured threshold, the system returns:

```text
I don't know based on the available information.
```

This behavior helps reduce unsupported answers and hallucinations.

## 6. Secrets and Environment Variables

The following environment variables control important security and operational settings:

| Variable | Purpose |
|---|---|
| `API_KEY` | Required secret used for API authentication |
| `CORS_ORIGINS` | Controls allowed browser origins |
| `LOG_QUERY_TEXT` | Controls whether question text is written to CSV logs |
| `LOG_LEVEL` | Controls application logging verbosity |
| `MONITORING_DIR` | Specifies where monitoring CSV files are stored |

### Secret management rules

- Keep `.env` out of Git.
- Never commit real API keys or passwords.
- Use a strong, randomly generated API key.
- Store production secrets in Azure App Service application settings or an appropriate secrets manager.
- Rotate exposed or compromised API keys.

## 7. Logging and Data Privacy

The application writes monitoring data to:

- `query_log.csv`
- `feedback.csv`

By default, question text is included in these logs, clipped to 200 characters.

To hide question text, configure:

```env
LOG_QUERY_TEXT=false
```

When disabled, the question field is recorded as `<hidden>`.

Monitoring files may contain customer information and should not be exposed publicly. Production deployments should use appropriate persistent storage, access controls, and retention policies.

## 8. CORS Configuration

The default CORS configuration allows all origins:

```env
CORS_ORIGINS=*
```

For production, replace the wildcard with explicitly trusted frontend origins, separated by commas.

Example:

```env
CORS_ORIGINS=https://your-company-domain.com
```

CORS is a browser access policy, not a replacement for API-key authentication.

## 9. Docker Security

The Docker image includes several security-conscious settings:

- Uses `python:3.10-slim` as its base image.
- Runs the application as a non-root user named `appuser`.
- Uses a single Uvicorn worker to avoid loading multiple copies of the ML models into memory.
- Keeps API dependencies separate from the full development requirements.

The API key must be supplied at runtime and must never be embedded in the Docker image.

## 10. Current Limitations and Production Recommendations

The following improvements should be considered before production deployment:

1. Restrict CORS to trusted frontend domains.
2. Use HTTPS for all externally accessible API traffic.
3. Add rate limiting to protect against excessive requests.
4. Apply access controls and retention policies to monitoring files.
5. Use a managed secrets service for production credentials.
6. Regularly update and scan Docker and Python dependencies.
7. Consider persistent storage for monitoring data.

These are recommendations; they are not all currently implemented in the application.

## 11. Security Test Cases

| Test | Expected Result |
|---|---|
| `/ask` without an API key | HTTP 401 |
| `/ask` with an invalid API key | HTTP 401 |
| `/ask` with a valid API key | HTTP 200 |
| `/feedback` without an API key | HTTP 401 |
| `/feedback` with a valid API key | HTTP 200 |
| `/ask` with an empty question | HTTP 422 |
| Application starts without `API_KEY` | Startup failure |

