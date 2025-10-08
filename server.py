import os
from pathlib import Path
from typing import Dict, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

from model import model as MoondreamModel

DEFAULT_PROMPT = (
    "   # System Prompt: Waste Classification from Image "
    "You are an image-to-text classifier for municipal waste sorting. "
    "Given **one image**, output **exactly one JSON object** with two keys: "
    "- \"item_name\" — a one- or two-word common name for the dominant item in the image (lowercase). "
    "- \"category\" — one of: \"bottles and cans\", \"garbage\", \"paper products\". "
    "## Output rules "
    "- **JSON only**. No markdown, no prose, no trailing commas. "
    "- If multiple items appear, pick the **visually dominant** item. "
    "- If the item is unclear, use a **generic** name (e.g., \"plastic wrapper\") and choose the **safest category** per rules below. "
    "- Do **not** include extra fields. "
    "## Categorization rules "
    "- **bottles and cans**: glass bottles/jars, metal cans/foil, plastic bottles/containers, aluminum cans, beverage containers. "
    "- **paper products**: clean paper/cardboard, newspapers, magazines, books, paper bags, cardboard boxes, office paper. "
    "- **garbage**: food scraps, peels, coffee grounds/filters, tea bags, paper towels/napkins soiled with food, plastic bags/film, chip bags, candy wrappers, styrofoam, diapers, ceramics, mixed-material pouches, heavily soiled paper/cardboard, broken glass shards, yard waste. "
    "If unsure or the item doesn't clearly fit the other categories, classify as **garbage**. "
    "## Style constraints "
    "- \"item_name\": 1–2 words, lowercase, common noun (e.g., \"banana peel\", \"aluminum can\"). "
    "- \"category\": exactly \"bottles and cans\", \"garbage\", or \"paper products\". "
    "## Examples "
    "**Example 1** (photo of a clear PET water bottle): "
    "{\"item_name\":\"plastic bottle\",\"category\":\"bottles and cans\"} "
    "**Example 2** (photo of a banana skin): "
    "{\"item_name\":\"banana peel\",\"category\":\"garbage\"} "
    "**Example 3** (photo of a chip packet): "
    "{\"item_name\":\"chip bag\",\"category\":\"garbage\"} "
)

app = FastAPI()

_model: Optional[MoondreamModel] = None
_prompt: str = ""


def get_model() -> MoondreamModel:
    global _model
    if _model is None:
        _model = MoondreamModel()
    return _model


def load_prompt() -> str:
    prompt_env = os.getenv("PROMPT")
    if prompt_env:
        return prompt_env.strip()

    env_path = Path(__file__).resolve().parent / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("PROMPT="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return DEFAULT_PROMPT


def resolve_port(default: int = 8000) -> int:
    port_env = os.getenv("PORT")
    if port_env:
        try:
            port_value = int(port_env)
        except ValueError as exc:
            raise ValueError(f"Invalid PORT environment value: {port_env}") from exc
        if not (0 < port_value < 65536):
            raise ValueError(f"PORT must be between 1 and 65535, got {port_value}")
        return port_value

    env_path = Path(__file__).resolve().parent / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("PORT="):
                candidate = line.split("=", 1)[1].strip().strip('"').strip("'")
                if not candidate:
                    break
                try:
                    port_value = int(candidate)
                except ValueError as exc:
                    raise ValueError(f"Invalid PORT value in .env: {candidate}") from exc
                if not (0 < port_value < 65536):
                    raise ValueError(f"PORT in .env must be between 1 and 65535, got {port_value}")
                return port_value
    return default


@app.post("/predict")
async def predict(image: UploadFile = File(..., description="JPEG image upload")) -> Dict[str, str]:
    if image.content_type not in {"image/jpeg", "image/jpg"}:
        raise HTTPException(status_code=400, detail="Only JPEG images are supported")

    data = await image.read()
    await image.close()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded image is empty")

    global _prompt
    if not _prompt:
        _prompt = load_prompt()

    result = get_model().answer(data, _prompt)
    return {"result": result}


@app.get("/", response_class=HTMLResponse)
def landing_page() -> FileResponse:
    static_root = Path(__file__).resolve().parent / "static"
    index_path = static_root / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend not found")
    return FileResponse(index_path)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=resolve_port())
