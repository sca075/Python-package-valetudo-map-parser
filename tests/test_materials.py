"""Test material overlay functionality."""

import asyncio
import json
import logging
import sys
from pathlib import Path


# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from SCR.valetudo_map_parser.config.shared import CameraSharedManager
from SCR.valetudo_map_parser.hypfer_handler import HypferMapImageHandler
from SCR.valetudo_map_parser.map_data import ImageData


logging.basicConfig(level=logging.INFO)
_LOGGER = logging.getLogger(__name__)


async def run_materials():
    """Check that materials are extracted and applied."""
    # Load test JSON
    json_path = Path(__file__).parent / "X40_carpet.json"
    with open(json_path) as f:
        json_data = json.load(f)

    # Test material extraction
    layers, active_zones, materials = ImageData.find_layers(
        json_data["layers"], None, None, None
    )

    _LOGGER.info("Materials extracted: %s", materials)
    assert materials == {
        "1": "wood_horizontal",
        "2": "tile",
        "3": "wood_vertical",
        "4": "wood_horizontal",
        "5": "wood_vertical",
        "6": "wood_vertical",
    }, f"Expected 6 materials, got {materials}"

    # Test image generation with materials
    device_info = {
        "rand256": False,
        "image_rotate": 0,
        "image_auto_zoom": False,
    }

    from SCR.valetudo_map_parser.config.colors import ColorsManagement

    shared = CameraSharedManager("test_materials", device_info).get_instance()
    ColorsManagement(shared).set_initial_colours(device_info)

    # async_get_image parses the JSON into handler.json_data before drawing.
    handler = HypferMapImageHandler(shared)
    image_data, _ = await handler.async_get_image(json_data)

    assert image_data is not None, "Image generation failed"
    assert handler.json_data is not None, "JSON data not stored"
    assert hasattr(handler.json_data, "materials"), "Materials not in json_data"
    assert handler.json_data.materials == materials, "Materials not stored correctly"

    _LOGGER.info("✅ Material extraction and storage test passed!")
    _LOGGER.info("Materials in handler: %s", handler.json_data.materials)

    # Save test image
    if image_data:
        output_path = Path("/tmp/test_materials_output.png")
        image_data.save(output_path)
        _LOGGER.info("✅ Test image saved to %s", output_path)
        _LOGGER.info("Image size: %s", image_data.size)

    return True


def test_materials():
    assert asyncio.run(run_materials())


async def render_map(json_data, name):
    from SCR.valetudo_map_parser.config.colors import ColorsManagement

    device_info = {"rand256": False, "image_rotate": 0, "image_auto_zoom": False}
    shared = CameraSharedManager(name, device_info).get_instance()
    ColorsManagement(shared).set_initial_colours(device_info)
    image, _ = await HypferMapImageHandler(shared).async_get_image(json_data)
    return image


def test_materials_follow_segment_id_not_position():
    json_path = Path(__file__).parent / "X40_carpet.json"
    with open(json_path) as f:
        contiguous = json.load(f)
    with_gap = json.loads(json.dumps(contiguous))
    for layer in with_gap["layers"]:
        meta = layer.get("metaData") or {}
        if layer["type"] == "segment" and int(meta["segmentId"]) >= 2:
            meta["segmentId"] = str(int(meta["segmentId"]) + 1)

    expected = asyncio.run(render_map(contiguous, "test_materials_contiguous"))
    actual = asyncio.run(render_map(with_gap, "test_materials_with_gap"))

    assert actual.tobytes() == expected.tobytes()


def _build_17_segment_map(material_17th):
    """Build a 17-segment map on real pixel regions.

    Segments 1-16 use the 'generic' material (no overlay); the 17th uses the
    given material. Draw order segment IDs are a contiguous 1..17, so the 17th
    segment's draw position is 16.
    """
    json_path = Path(__file__).parent / "X40_carpet.json"
    with open(json_path) as f:
        base = json.load(f)

    original_segments = [l for l in base["layers"] if l["type"] == "segment"]
    layers = [l for l in base["layers"] if l["type"] != "segment"]
    for i in range(17):
        # Reuse real segment pixel regions so the overlay has a valid area to
        # draw on (cycling the originals keeps every clone on the real map).
        clone = json.loads(json.dumps(original_segments[i % len(original_segments)]))
        clone["metaData"] = {
            **clone["metaData"],
            "segmentId": str(i + 1),
            "material": material_17th if i == 16 else "generic",
        }
        layers.append(clone)
    base["layers"] = layers
    return base


def test_material_applied_to_17th_segment_without_room_id_wrap():
    """Regression: room_id wraps mod 16, so the 17th segment must NOT index
    segment_ids with the wrapped room_id (which would reuse segment 0's
    material). segment_index (non-wrapping) keeps the lookup correct.

    With the old wrapping lookup, the 17th segment would read segment_ids[0]
    (segment '1', material 'generic') and the overlay would never be called.
    With the fix it reads segment_ids[16] (segment '17') and the overlay runs
    with the 17th segment's own material.
    """
    from SCR.valetudo_map_parser import hypfer_draw

    applied_materials = []
    original = hypfer_draw.ImageDraw._apply_material_overlay

    def _spy(self, img_np_array, pixels, pixel_size, material, material_colors):
        applied_materials.append(material)
        return original(
            self, img_np_array, pixels, pixel_size, material, material_colors
        )

    hypfer_draw.ImageDraw._apply_material_overlay = _spy
    try:
        asyncio.run(render_map(_build_17_segment_map("tile"), "test_materials_17"))
    finally:
        hypfer_draw.ImageDraw._apply_material_overlay = original

    # Only the 17th segment carries a non-generic material, so the overlay must
    # be applied exactly once, with that segment's own material.
    assert applied_materials == ["tile"], (
        f"Expected the 17th segment's 'tile' material to be applied once; "
        f"got {applied_materials}. An empty list means the room_id wrap bug "
        f"made the 17th segment reuse segment 0's material."
    )


if __name__ == "__main__":
    result = asyncio.run(run_materials())
    if result:
        print("\n✅ All material tests passed!")
    else:
        print("\n❌ Material tests failed!")
        sys.exit(1)
