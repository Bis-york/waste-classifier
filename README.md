## Waste Classifier Server

Image-to-text FastAPI service that drives the Moondream model to classify municipal waste images.

### Prerequisites

- Python 3.10+ (for local launcher)
- Docker (optional, for container deployment)

### Quick Start (auto-bootstrap)

From the `moondream/` directory:

```bash
run_server.bat    # Windows
./run_server.sh   # macOS/Linux (make executable with chmod +x run_server.sh)
```

The script creates `.autovenv/`, installs `requirements.txt` if needed, then runs `uvicorn server:app` on `http://127.0.0.1:<PORT>` (default `8000`).

### Docker

```bash
docker build -t waste-classifier moondream
docker run --rm -p 8000:8000 waste-classifier
```

### Testing

Drop a JPEG on the web UI at `http://127.0.0.1:8000/` or use curl:

```bash
curl -F "image=@sample.jpg" http://127.0.0.1:8000/predict
```

The response is JSON describing the dominant item and category.

### Configuration

- Default prompt is embedded in `server.py`. Override with `PROMPT` environment variable or `.env` file.
- Listening port defaults to 8000; set `PORT` in the environment or `.env` to change it.
- Model weights download automatically the first time; cached in the user’s Hugging Face cache.

### Shutdown

Press `Ctrl+C` in the terminal (or `docker stop` if running detached) to stop the server.
