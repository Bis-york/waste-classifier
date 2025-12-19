## Waste Classifier

AI-powered waste classification system with camera-based web interface and FastAPI backend using the Moondream model.

### Components

1. **Web Interface** (`static/index.html`) - Standalone camera-enabled webpage
2. **API Server** (`server.py`) - FastAPI backend for image classification

### Prerequisites

- Python 3.10+ (for API server)
- Docker (optional, for container deployment)
- Modern web browser with camera support (for web interface)

### Quick Start

#### Option 1: Run Everything Locally

Start the API server:

```bash
python server.py
```

Then open your browser to `http://localhost:8000` to access the camera interface.

#### Option 2: Separate Hosting (Recommended for Production)

**API Server:**
```bash
python server.py  # Or deploy to cloud (Render, Railway, AWS, etc.)
```

**Web Interface:**
- Upload `static/index.html` to any static hosting:
  - GitHub Pages
  - Netlify
  - Vercel
  - Cloudflare Pages
  - Or any web server

The webpage works independently and can connect to any API endpoint.

### Docker

```bash
docker build -t waste-classifier .
docker run --rm -p 8000:8000 waste-classifier
```

Access at `http://localhost:8000`

### Using the Camera Interface

1. Open the webpage in your browser
2. Enter your API endpoint URL (e.g., `https://your-api.com/predict`)
3. Click "Start Camera" to activate your device camera
4. Point at a waste item and click "Take Photo"
5. The image is automatically sent to the API
6. Classification results appear instantly in JSON format

The API URL is saved in your browser's localStorage for convenience.

### API Testing

Test the `/predict` endpoint directly with curl:

```bash
curl -F "image=@sample.jpg" http://localhost:8000/predict
```

Response format:
```json
{
  "result": "{\"item_name\":\"plastic bottle\",\"category\":\"bottles and cans\"}"
}
```

### Configuration

**Environment Variables:**
- `PROMPT` - Custom classification prompt (default embedded in `server.py`)
- `PORT` - Server port (default `8000`)

You can set these in:
- Environment variables
- `.env` file in the project root

**Model:**
- Moondream weights download automatically on first run
- Cached in Hugging Face cache directory

### Waste Categories

The classifier identifies items into three categories:

- **bottles and cans** - Glass bottles, metal cans, plastic bottles, beverage containers
- **paper products** - Clean paper/cardboard, newspapers, magazines, office paper
- **garbage** - Food waste, soiled items, mixed materials, plastic bags, styrofoam

### Deployment Options

**Free Hosting for Static Webpage:**
- GitHub Pages (free with GitHub repo)
- Netlify (drag & drop deployment)
- Vercel (automatic deployment)
- Cloudflare Pages

**API Server Hosting:**
- Render / Railway / Fly.io (free tiers available)
- AWS / Google Cloud / Azure
- Heroku / DigitalOcean

**Quick Public Access (Testing):**
```bash
# Using ngrok to expose local server
ngrok http 8000
```

### Shutdown

Press `Ctrl+C` in the terminal (or `docker stop` if running detached) to stop the server.
