# Running AutoRAG on a server (Docker)

This guide explains how to deploy the **AutoRAG** web application on a Linux server using the Docker image and Compose file included in this repository.

The application is a **Flask** service served by **Gunicorn** on port **8888**. The main process is [`simple_web_interface.py`](simple_web_interface.py), which serves **Jinja2 templates** and JSON APIs (no separate SPA in this repo).

---

## What you are running

| Component | Role |
|-----------|------|
| **Container `autorag`** | Runs Gunicorn with `simple_web_interface:app`, binds `0.0.0.0:8888`. |
| **ChromaDB** | Embedded (files under `simple_vector_db` inside the container, persisted via a volume). |
| **Ollama** | **Not** inside the container by default. You run Ollama on the **host** (or another machine) and point the app at it with `OLLAMA_BASE_URL`. |
| **Volumes** | Uploads, vector DB, workflows, evaluation outputs, fine-tuning artifacts, and Hugging Face cache are stored in **named Docker volumes** so data survives container restarts. |

---

## Prerequisites

1. **Linux server** with **Docker** and **Docker Compose** (v2 plugin: `docker compose`).
2. **Git** (or another way to get the repository onto the server).
3. **Ollama** installed and running where the container can reach it (usually the same host), with the models you need already pulled (for example the models referenced in your `.env`).
4. **Disk space**: several gigabytes for the Docker image (PyTorch, transformers, etc.) plus space for volumes (documents, Chroma data, Hugging Face cache).
5. **RAM**: plan for **several GB** minimum; ML workloads and embeddings scale with usage.

Optional:

- **NVIDIA GPU**: install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) if you want CUDA inside the container, then enable the `deploy.resources.reservations.devices` block in `docker-compose.yml` (see [GPU](#gpu-optional)).

---

## Quick start

1. **Clone the repository** on the server and go to the **repository root** (the directory that contains `Dockerfile` and `docker-compose.yml`).

2. **(Recommended)** Create **`AutoRAG/.env`** on the server with your settings (API keys, model names, `TESTING`, etc.).  
   Do **not** commit real secrets to Git. You can copy from a local template and edit on the server.

3. **Start the stack**:

   ```bash
   docker compose up --build -d
   ```

4. **Open the app** in a browser:

   ```text
   http://<SERVER_IP>:8888/
   ```

   If you use a cloud provider, open **TCP port 8888** in the security group / firewall (or put a reverse proxy on 443 and do not expose 8888 publicly—see [Reverse proxy](#reverse-proxy-optional)).

---

## Configuration

### `OLLAMA_BASE_URL` (required for local Ollama)

Inside a container, **`localhost` refers to the container itself**, not the host. The Compose file sets a default that works on many Linux setups:

```text
OLLAMA_BASE_URL=http://host.docker.internal:11434
```

`extra_hosts: host.docker.internal:host-gateway` maps `host.docker.internal` to the host’s IP on the Docker bridge.

**If Ollama does not respond**, check:

1. **Ollama is listening** on the host (often `127.0.0.1:11434`). For Docker bridge access, Ollama may need to listen on `0.0.0.0:11434` or you must use the **bridge gateway IP** (often `172.17.0.1`) instead of `host.docker.internal`, depending on your Docker version and OS.

2. **Firewall** on the host allows traffic from the Docker bridge to port **11434**.

3. **Override** when starting Compose:

   ```bash
   export OLLAMA_BASE_URL=http://172.17.0.1:11434
   docker compose up -d
   ```

   Or put `OLLAMA_BASE_URL=...` in a `.env` file **next to** `docker-compose.yml` (Compose loads this file for variable substitution).

### Optional `AutoRAG/.env`

`docker-compose.yml` references **`AutoRAG/.env`** with `required: false` (Docker Compose **2.24+**). If that file exists, variables such as `HF_TOKEN`, `DEEPL_API_KEY`, `USE_GROQ`, `OPENAI_API_KEY`, and Ollama model names are passed into the container.

If your Compose version is older and errors on `env_file`, remove or comment out the `env_file` block and pass variables via `environment:` or a root-level `.env` plus `environment:`.

---

## Data persistence (volumes)

Compose defines **named volumes** so application data is not lost when you recreate the container:

| Volume name (Compose) | Path inside container | Contents |
|------------------------|------------------------|----------|
| `autorag_uploads` | `/app/AutoRAG/simple_uploads` | Uploaded files |
| `autorag_vector_db` | `/app/AutoRAG/simple_vector_db` | ChromaDB / vector data |
| `autorag_workflows` | `/app/AutoRAG/workflow_results` | Workflow outputs |
| `autorag_evaluation` | `/app/AutoRAG/evaluation_results` | Evaluation runs |
| `autorag_fine_tuned` | `/app/AutoRAG/fine_tuned_models` | Fine-tuned model artifacts |
| `autorag_fine_tuning_jobs` | `/app/AutoRAG/fine_tuning_jobs` | Fine-tuning job metadata |
| `huggingface_cache` | `/home/appuser/.cache/huggingface` | Hugging Face downloads (speeds restarts) |

**Backup** these volumes (or the underlying Docker volume directories) if you need disaster recovery.

To **inspect** volume names:

```bash
docker volume ls | grep autorag
```

---

## Build and run without Compose (optional)

From the **repository root**:

```bash
docker build -t autorag:latest .
docker run --rm -p 8888:8888 \
  -e OLLAMA_BASE_URL=http://host.docker.internal:11434 \
  --add-host=host.docker.internal:host-gateway \
  -v autorag_data:/app/AutoRAG/simple_uploads \
  autorag:latest
```

You would normally add **all** the same volume mounts and env vars as in `docker-compose.yml` for parity.

---

## GPU (optional)

1. Install **NVIDIA drivers** on the host and the **NVIDIA Container Toolkit**.
2. In **`docker-compose.yml`**, uncomment the `deploy.resources.reservations.devices` section under `autorag`.
3. Recreate the stack:

   ```bash
   docker compose up -d --build
   ```

If you do **not** need GPU inside the container, leave that block commented; CPU execution is slower but valid.

---

## Health checks and logs

- The image defines a **HEALTHCHECK** that requests `http://127.0.0.1:8888/` inside the container (allow up to a few minutes on first boot while dependencies load).

- **Logs**:

  ```bash
  docker compose logs -f autorag
  ```

---

## Reverse proxy (optional)

For production, it is common **not** to expose port 8888 to the whole internet. Instead:

1. Run **Nginx**, **Caddy**, or **Traefik** on the host (or another container).
2. Terminate **TLS** (HTTPS) there.
3. **Proxy** to `http://127.0.0.1:8888` (or the Docker service name on the internal network).

Configure your proxy for **long timeouts** (the app uses Gunicorn with a **600** second timeout for heavy requests).

---

## Security checklist

- Do **not** commit real **API keys** or tokens; use `AutoRAG/.env` on the server with restrictive file permissions (`chmod 600`).
- Prefer **HTTPS** in front of the app when exposed beyond a private network.
- Restrict who can reach port **8888** (firewall / VPN) unless a reverse proxy handles access control.

---

## Troubleshooting

| Problem | What to check |
|--------|----------------|
| **502 / connection refused** | Container running? `docker compose ps`. Logs: `docker compose logs autorag`. |
| **Ollama errors / timeouts** | `OLLAMA_BASE_URL` correct from *inside* the container? Test: `docker compose exec autorag curl -sS "$OLLAMA_BASE_URL/api/tags"` (adjust URL). Host firewall and Ollama bind address. |
| **Out of memory** | Reduce concurrent usage; ensure **one** Gunicorn worker (default); add RAM or GPU memory as needed. |
| **First request very slow** | Normal: model and library loading. Hugging Face cache volume reduces repeat downloads. |
| **Compose fails on `env_file`** | Upgrade Docker Compose to **2.24+** or remove the `env_file` entry and pass variables manually. |

---

## Summary

1. Put the repo on the server; from the repo root run **`docker compose up --build -d`**.  
2. Configure **`OLLAMA_BASE_URL`** so the container can reach **Ollama** on the host (or elsewhere).  
3. Use **`AutoRAG/.env`** for API keys and model settings.  
4. Rely on **named volumes** for persistent data.  
5. Optionally enable **GPU** in Compose and put a **reverse proxy** with TLS in front for production.

For image internals (Python 3.12, `PYTHONPATH=/app`, `WORKDIR=/app/AutoRAG`, Gunicorn command), see the **`Dockerfile`** in the repository root.
