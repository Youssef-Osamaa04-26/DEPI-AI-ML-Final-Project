# Deployment notes (Kerelos - Cloud / Backend)

The chatbot is a FastAPI service (`api/main.py`) packaged as a Docker image (`docker/Dockerfile`) and deployed to Azure App Service from Azure Container Registry (ACR).

## 1. API summary

| Endpoint | Auth | Purpose |
|---|---|---|
| `GET /health` | none | Returns `{"status": "ok"}` (Docker / Azure health checks) |
| `POST /ask` | `X-API-Key` | Body `{"question": "..."}` (optional `k` 1-10 and `use_rag`). Returns `{answer, sources, latency_ms}` |
| `POST /feedback` | `X-API-Key` | Body `{"question": "...", "rating": "up" or "down"}`. Feeds the satisfaction KPI |
| `GET /docs` | none | Swagger UI. Use the Authorize button to enter the key |

| Environment variable | Default | Meaning |
|---|---|---|
| `API_KEY` | none, **required** | Secret clients send in the `X-API-Key` header. The app refuses to start without it |
| `PIPELINE` | `auto` | `auto` = real `src/generation.py` if it exists, otherwise the mock. `real` or `mock` force one |
| `CORS_ORIGINS` | `*` | Comma-separated browser origins allowed to call the API (restrict in production) |
| `LOG_QUERY_TEXT` | `true` | `false` keeps question text out of the CSV logs (data confidentiality) |
| `MONITORING_DIR` | `data/monitoring` | Where `query_log.csv` and `feedback.csv` are written |
| `LOG_LEVEL` | `INFO` | Python log level |
| `WEBSITES_PORT` | none | Azure only. Must be `8000`, the port the container listens on |

## 2. Design decisions

- **API key from an environment variable**, compared in constant time, 401 on mismatch. The app stops at startup if the key is missing, so it can never run open by accident.
- **`/ask` is a plain `def`**: model inference blocks the thread, so FastAPI runs it in a thread pool and `/health` stays responsive.
- **Mock to real without touching the API**: it imports `answer()` from `src/generation.py` when that file exists, otherwise from `src/interfaces.py`. If generation.py exists but one of its own imports is missing, startup fails loudly instead of silently serving mock answers. The response header `X-Pipeline` shows which one is live.
- **Slim image**: `requirements-api.txt` only holds what the API needs. The full `requirements.txt` (streamlit, jupyter, mlflow, ...) would add gigabytes and slow every Azure pull. One uvicorn worker, because the models live in RAM.
- **Monitoring hook**: every `/ask` appends `timestamp, query, latency_ms` to `data/monitoring/query_log.csv`, and `/feedback` writes `feedback.csv`. This is the layout Abanob's dashboard already reads.

## 3. Run locally without Docker

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate        Mac/Linux: source .venv/bin/activate
pip install -r requirements-api.txt
```

Create a file named `.env` in the project root (it is git-ignored) containing one line, no quotes: `API_KEY=dev-key`. Then:

```bash
uvicorn api.main:app --reload
```

Open http://localhost:8000/docs, click Authorize, enter `dev-key`, and try `POST /ask`.

## 4. Run locally with Docker (do this first)

```bash
docker build -f docker/Dockerfile -t rag-support-api .
docker run --rm -p 8000:8000 -e API_KEY=dev-key --name rag-api rag-support-api
```

Stop with Ctrl+C. Test from a second terminal (Git Bash, Mac, Linux):

```bash
curl http://localhost:8000/health
curl -i -X POST http://localhost:8000/ask -H "Content-Type: application/json" -d '{"question":"How do I reset my password?"}'
curl -i -X POST http://localhost:8000/ask -H "Content-Type: application/json" -H "X-API-Key: dev-key" -d '{"question":"How do I reset my password?"}'
curl -i -X POST http://localhost:8000/ask -H "Content-Type: application/json" -H "X-API-Key: dev-key" -d '{"question":"   "}'
curl -i -X POST http://localhost:8000/feedback -H "Content-Type: application/json" -H "X-API-Key: dev-key" -d '{"question":"How do I reset my password?","rating":"up"}'
```

Windows PowerShell: `curl` is not real curl there. Use `curl.exe`, the Swagger page, or:

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/ask -Headers @{"X-API-Key"="dev-key"} -ContentType "application/json" -Body '{"question":"How do I reset my password?"}'
```

| Call | Expected |
|---|---|
| `GET /health` | 200 `{"status":"ok"}` |
| `/ask` without key, or with a wrong key | 401 `{"detail":"Invalid or missing API key"}` |
| `/ask` with the key | 200 with `answer`, `sources`, `latency_ms`, and header `x-pipeline: real` |
| `/ask` with a blank question (or `k` = 0) | 422 |
| `/feedback` with the key | 200 `{"status":"ok"}` |

Request lines (method, path, status, duration) are printed in the terminal running the container, or in `docker logs rag-api` if you started it detached.

**Dashboard link (optional):** to see live API traffic in Abanob's dashboard, run the API without Docker (section 3). Both use `data/monitoring/*.csv` in the project folder. With Docker, add `-v "${PWD}/data/monitoring:/app/data/monitoring"` to `docker run` (Git Bash on Windows: prefix the command with `MSYS_NO_PATHCONV=1`).

## 5. Deploy to Azure App Service (via ACR)

Commands use bash syntax. In PowerShell assign variables as `$RG = "rg-rag-support"` (and `$ACR_USER = az acr credential show ... -o tsv`), then use `$RG` the same way. Run `az login` first.

```bash
# 1. Names. ACR and APP must be globally unique (ACR: lowercase letters and digits only)
RG=rg-rag-support
LOCATION=westeurope        # if rejected: az account list-locations -o table
ACR=ragsupportkerelos42
PLAN=plan-rag-support
APP=rag-support-kerelos42

# 2. Resource group + container registry (admin user enabled so App Service can pull)
az group create --name $RG --location $LOCATION
az acr create --resource-group $RG --name $ACR --sku Basic --admin-enabled true

# 3. Push the image you already tested locally
az acr login --name $ACR
docker tag rag-support-api $ACR.azurecr.io/rag-support-api:v1
docker push $ACR.azurecr.io/rag-support-api:v1

# 4. Linux App Service plan + web app
az appservice plan create --name $PLAN --resource-group $RG --is-linux --sku B1
az webapp create --resource-group $RG --plan $PLAN --name $APP --deployment-container-image-name $ACR.azurecr.io/rag-support-api:v1

# 5. Give the web app the registry credentials
ACR_USER=$(az acr credential show --name $ACR --query username -o tsv)
ACR_PASS=$(az acr credential show --name $ACR --query "passwords[0].value" -o tsv)
az webapp config container set --name $APP --resource-group $RG --docker-custom-image-name $ACR.azurecr.io/rag-support-api:v1 --docker-registry-server-url https://$ACR.azurecr.io --docker-registry-server-user $ACR_USER --docker-registry-server-password $ACR_PASS

# 6. App settings become environment variables inside the container. Never put the key in the image or in git.
#    Generate a secret with: python -c "import secrets; print(secrets.token_urlsafe(32))"
az webapp config appsettings set --resource-group $RG --name $APP --settings API_KEY=PASTE_THE_LONG_SECRET_HERE WEBSITES_PORT=8000

# 7. HTTPS only, then restart
az webapp update --name $APP --resource-group $RG --https-only true
az webapp restart --name $APP --resource-group $RG

# 8. Watch the logs (the first start pulls the image, allow a few minutes)
az webapp log config --name $APP --resource-group $RG --docker-container-logging filesystem
az webapp log tail --name $APP --resource-group $RG
```

Verify (use the real hostname, newer apps may get a random suffix):

```bash
HOST=$(az webapp show --name $APP --resource-group $RG --query defaultHostName -o tsv)
curl https://$HOST/health
curl -i -X POST https://$HOST/ask -H "Content-Type: application/json" -H "X-API-Key: YOUR_SECRET" -d '{"question":"How do I reset my password?"}'
```

Also open `https://<host>/docs` in the browser. Optional: in the portal, Monitoring > Health check, set the path to `/health`.

Prefer clicking? Portal > Create a resource > Web App > Publish: Container, Linux > Docker tab: Azure Container Registry, pick the image. Then add `API_KEY` and `WEBSITES_PORT=8000` under Settings > Environment variables (older portal: Configuration).

**Deploy a new version.** Always use a new tag so Azure pulls it:

```bash
docker build -f docker/Dockerfile -t rag-support-api .
docker tag rag-support-api $ACR.azurecr.io/rag-support-api:v2
docker push $ACR.azurecr.io/rag-support-api:v2
az webapp config container set --name $APP --resource-group $RG --docker-custom-image-name $ACR.azurecr.io/rag-support-api:v2
```

**Cost control.** `az webapp stop --name $APP --resource-group $RG` pauses the app. `az group delete --name $RG --yes --no-wait` deletes everything when the course is over.

Notes: Azure terminates HTTPS for you, so the container only speaks HTTP. Files written inside the container (the CSV logs) are lost on restart, which is fine for the demo. `az acr build` (build in the cloud) is blocked on free-trial and student subscriptions, which is why step 3 builds locally.

## 6. Fallback plan if Azure fails

Time-box Azure to about 45 minutes. If `/health` is not green by then, switch to the first option that works.

1. **Docker Hub instead of ACR** (rules out registry auth problems). Push the image to a public Docker Hub repo, then create the web app with that image: `az webapp create ... --deployment-container-image-name YOURUSER/rag-support-api:v1`. Public images need no registry credentials. The key still comes from the app setting.
2. **Hugging Face Spaces (Docker).** Create a Space with SDK Docker. In a separate folder (the Space repo) put: `Dockerfile` (a copy of `docker/Dockerfile`), `api/`, `src/`, `requirements-api.txt`, and a `README.md` that starts with this block:

   ```
   ---
   title: RAG Support API
   sdk: docker
   app_port: 8000
   ---
   ```

   Add `API_KEY` under Settings > Variables and secrets. The Space runs the container as user 1000, which matches `appuser`. Push, wait for the build, then test `https://<user>-<space>.hf.space/health`.
3. **Run it on the demo laptop.** `docker run` as in section 4. If a public URL is needed: `cloudflared tunnel --url http://localhost:8000` (or `ngrok http 8000`).
4. **Backup video.** Record the local Docker run (build, run, 401 vs 200 in Swagger, logs) as part of the team's backup demo.

## 7. Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| "Application Error" or the container keeps restarting | Read `az webapp log tail`. Usually `WEBSITES_PORT=8000` is missing, or `API_KEY` is missing (the app refuses to start by design) |
| Pull error / unauthorized in the logs | Wrong registry credentials (step 5) or wrong tag. List tags: `az acr repository show-tags --name $ACR --repository rag-support-api -o table` |
| Built on an ARM laptop (Apple Silicon) | App Service needs x86-64: `docker build --platform linux/amd64 -f docker/Dockerfile -t rag-support-api .` |
| `TasksOperationsNotAllowed` | You used `az acr build`. Use the local build + push from step 3 |
| Quota or region error creating the plan | Common on new or student subscriptions. Try another region or SKU |
| `no space left on device` | Image too big. Keep `requirements-api.txt` slim and use CPU-only torch |
| 401 from curl | The header must be exactly `X-API-Key` and equal the `API_KEY` setting |
| `No module named 'src.retrieval'` at startup | generation.py was merged before retrieval.py. Set `PIPELINE=mock` until both are merged |
| First request is slow or the container is restarted while loading models | Raise `WEBSITES_CONTAINER_START_TIME_LIMIT` (default 230 s, max 1800) and scale the plan up |

## 8. When the real pipeline is merged

## 8. Real RAG Pipeline – Current Status

The real RAG pipeline has been integrated into the API.

The API uses `src/generation.py` to generate answers and `src/retrieval.py` to retrieve relevant knowledge-base chunks.

### Dependencies

The API dependencies in `requirements-api.txt` include:

- FastAPI and Uvicorn
- NumPy
- CPU-only PyTorch
- Transformers
- Sentence Transformers
- FAISS CPU

### Docker Build and Run

Build the image from the project root:

```bash
docker build --no-cache -f docker/Dockerfile -t depi-rag-api .
```

Run the container:

```bash
docker run -d --name depi-rag-container -p 8000:8000 --env-file .env depi-rag-api
```

Check the container:

```bash
docker ps
docker logs --tail 100 depi-rag-container
```

### Verification

The following tests were successfully executed against the local Docker API:

| Test | Expected / Observed Result |
|---|---|
| `GET /health` | HTTP 200 |
| Customer question: "How do I cancel my order?" | HTTP 200 with a relevant generated answer |
| Retrieved sources | Two relevant chunks |
| Top retrieval score | 0.814 |
| Unrelated question: "who won the world cup?" | Refusal: "I don't know based on the available information." |
| Top retrieval score for unrelated question | 0.1444 |
| Minimum retrieval threshold | 0.40 |

These tests demonstrate that the real retrieval and generation pipeline works locally and refuses questions when the retrieved information is insufficient.

### Important Deployment Notes

- The first request can be slow because the container may need to download and load the Hugging Face models.
- Subsequent requests are faster after model loading and caching.
- The Docker image should include the real model dependencies and the processed knowledge-base/index files.
- The API uses one Uvicorn worker to avoid loading multiple copies of the ML models into memory.
- Azure deployment must be verified separately. Successful local Docker execution does not mean the application is already deployed to Azure.


## 9. Screenshots for the slides

1. Swagger UI: the 401 without a key and the 200 with it, showing `sources`.
2. `docker ps` plus the log lines with request latency.
3. Azure Portal overview showing the web app Running, and `/health` answering on the Azure URL.
4. The Dockerfile or the `main.py` auth function, one short snippet.