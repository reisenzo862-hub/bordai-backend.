from io import BytesIO

from PIL import Image, ImageDraw

from pipeline.preprocess import preprocess_image
from pipeline.contours import extract_regions
from pipeline.stitches import build_stitch_plan
from pipeline.pes_exporter import export_and_validate_pes


def make_test_image() -> bytes:
    image = Image.new("RGB", (160, 120), "white")
    draw = ImageDraw.Draw(image)
    draw.ellipse((25, 15, 135, 110), fill=(30, 80, 180))
    draw.ellipse((55, 45, 70, 60), fill=(255, 255, 255))
    draw.ellipse((90, 45, 105, 60), fill=(255, 255, 255))
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def test_pipeline_exports_real_pes():
    normalized = preprocess_image(make_test_image(), 80, 60, 4)
    regions = extract_regions(normalized)
    assert regions
    plan = build_stitch_plan(regions, 80, 60, "FILL", 1.2)
    data = export_and_validate_pes(plan)
    assert data.startswith(b"#PES")
    assert len(data) > 32
