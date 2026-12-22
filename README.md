# BordAI backend (experimental v0.2)

FastAPI backend that converts simplified image regions into a basic PES stitch pattern using OpenCV, Shapely and pyembroidery.

## Local run

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

Health: `GET /health`
Conversion: `POST /api/convert` as multipart/form-data. Required field: `image`. Optional fields: `svg`, `width_mm`, `height_mm`, `color_count`, `stitch_type`, `stitch_spacing_mm`, `metadata`.

## Tests

```bash
pip install pytest
pytest -q
```

## Render deployment

- Root Directory: blank (repository root)
- Build Command: `pip install -r requirements.txt`
- Start Command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
- Runtime: Python

This implementation is an experimental baseline, not a production digitizer. It generates actual stitch commands and writes/reopens a PES file, but does not yet provide professional photo digitizing, fabric-specific underlay, pull compensation, satin-column detection, stitch-angle optimization, machine hoop constraints, or broad machine compatibility. Always test generated patterns in an embroidery simulator and on a suitable test fabric before relying on them.
