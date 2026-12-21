"""Test that Hypfer no-mop areas are drawn independently from the no-go areas.

Issue #90: "Hide no-mop areas" must hide only the no-mop areas, the no-mop
areas need their own color and the no-go areas must keep their own switch.
"""

import asyncio
import sys
from pathlib import Path

import numpy as np


# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from SCR.valetudo_map_parser.config.colors import ColorsManagement
from SCR.valetudo_map_parser.config.drawable_elements import (
    DrawableElement,
    DrawingConfig,
)
from SCR.valetudo_map_parser.config.shared import CameraSharedManager
from SCR.valetudo_map_parser.const import COLORS
from SCR.valetudo_map_parser.hypfer_handler import HypferMapImageHandler


# Unique colors with full alpha, so the zones replace the floor pixels exactly.
NO_GO_RGB = (250, 10, 10)
NO_MOP_RGB = (10, 250, 250)

DEFAULT_NO_MOP_RGB = (147, 112, 219)
DEFAULT_WALL_RGB = (255, 255, 0)


def count_color(pixels, rgb):
    return int(np.all(pixels == rgb, axis=-1).sum())


def build_map_json():
    """Build a small Hypfer map: one room with a no-go and a no-mop polygon."""
    floor_pixels = []
    for y in range(20, 120):
        for x in range(20, 120):
            floor_pixels.extend([x, y])

    def polygon(zone_type, left, top, right, bottom):
        return {
            "__class": "PolygonMapEntity",
            "metaData": {},
            "points": [left, top, right, top, right, bottom, left, bottom],
            "type": zone_type,
        }

    wall_pixels = []
    for x in range(19, 121):
        wall_pixels.extend([x, 19, x, 120])
    for y in range(20, 120):
        wall_pixels.extend([19, y, 120, y])

    return {
        "__class": "ValetudoMap",
        "metaData": {"version": 2, "totalLayerArea": 10000},
        "size": {"x": 1000, "y": 1000},
        "pixelSize": 5,
        "layers": [
            {
                "__class": "MapLayer",
                "metaData": {"segmentId": "1", "active": False, "area": 10000},
                "type": "segment",
                "pixels": floor_pixels,
            },
            {
                "__class": "MapLayer",
                "metaData": {"area": 404},
                "type": "wall",
                "pixels": wall_pixels,
            },
        ],
        "entities": [
            {
                "__class": "PointMapEntity",
                "metaData": {"angle": 90},
                "points": [550, 550],
                "type": "robot_position",
            },
            {
                "__class": "PointMapEntity",
                "metaData": {"angle": 90},
                "points": [550, 550],
                "type": "charger_location",
            },
            polygon("no_go_area", 150, 150, 250, 250),
            polygon("no_mop_area", 350, 350, 450, 450),
        ],
    }


def build_device_info(**extra):
    device_info = {
        "rand256": False,
        "image_rotate": 0,
        "image_auto_zoom": False,
        "color_no_go": list(NO_GO_RGB),
        "alpha_no_go": 255.0,
        "color_no_mop": list(NO_MOP_RGB),
        "alpha_no_mop": 255.0,
    }
    device_info.update(extra)
    return device_info


async def render(name, device_info, user_colors=None):
    """Render the test map, optionally replacing the user colors list."""
    shared = CameraSharedManager(name, device_info).get_instance()
    ColorsManagement(shared).set_initial_colours(device_info)
    if user_colors is not None:
        shared.user_colors = user_colors
    image, _ = await HypferMapImageHandler(shared).async_get_image(build_map_json())
    assert image is not None, "Image generation failed"
    pixels = np.array(image.convert("RGB"))
    assert count_color(pixels, DEFAULT_WALL_RGB) > 0, "The map was not drawn"
    return pixels


def test_colors_list_ends_with_no_mop():
    """no_mop is appended, so the indices of the existing colors do not shift."""
    assert COLORS[:13] == [
        "wall",
        "zone_clean",
        "robot",
        "background",
        "move",
        "charger",
        "carpet",
        "no_go",
        "go_to",
        "text",
        "material_wood",
        "material_tile",
        "mop_move",
    ]
    assert COLORS[13] == "no_mop"


def test_drawing_config_no_mop_color_is_independent_from_no_go():
    """color_no_mop must not be overwritten by color_no_go in DrawingConfig."""
    device_info = build_device_info()
    config = DrawingConfig()
    config.update_from_device_info(device_info)

    no_mop_color = config.get_property(DrawableElement.NO_MOP_AREA, "color")
    restricted_color = config.get_property(DrawableElement.RESTRICTED_AREA, "color")

    assert no_mop_color[:3] == NO_MOP_RGB
    assert restricted_color[:3] == NO_GO_RGB


def test_drawing_config_without_no_mop_color_keeps_default():
    """An old device_info without color_no_mop keeps the default no-mop color."""
    device_info = {"color_no_go": list(NO_GO_RGB)}
    config = DrawingConfig()
    config.update_from_device_info(device_info)

    no_mop_color = config.get_property(DrawableElement.NO_MOP_AREA, "color")

    assert no_mop_color[:3] == DEFAULT_NO_MOP_RGB


def test_no_mop_drawn_with_own_color():
    pixels = asyncio.run(render("no_mop_both_enabled", build_device_info()))

    assert count_color(pixels, NO_MOP_RGB) > 0, "no-mop area not drawn"
    assert count_color(pixels, NO_GO_RGB) > 0, "no-go area not drawn"


def test_no_mop_hidden_keeps_no_go():
    device_info = build_device_info(disable_no_mop_areas=True)
    pixels = asyncio.run(render("no_mop_disabled", device_info))

    assert count_color(pixels, NO_MOP_RGB) == 0, "no-mop area must be hidden"
    assert count_color(pixels, NO_GO_RGB) > 0, "no-go area must still be drawn"


def test_no_mop_drawn_when_restricted_areas_disabled():
    device_info = build_device_info(disable_restricted_areas=True)
    pixels = asyncio.run(render("restricted_disabled", device_info))

    assert count_color(pixels, NO_MOP_RGB) > 0, "no-mop area must still be drawn"
    assert count_color(pixels, NO_GO_RGB) == 0, "no-go area must be hidden"


def test_both_disabled_draws_no_zones():
    device_info = build_device_info(
        disable_restricted_areas=True, disable_no_mop_areas=True
    )
    pixels = asyncio.run(render("both_disabled", device_info))

    assert count_color(pixels, NO_MOP_RGB) == 0
    assert count_color(pixels, NO_GO_RGB) == 0


def test_short_user_colors_list_uses_default_no_mop_color():
    """A user_colors list of an older version (without no_mop) must not crash."""
    device_info = {"rand256": False, "image_rotate": 0, "image_auto_zoom": False}
    shared = CameraSharedManager("short_user_colors", device_info).get_instance()
    ColorsManagement(shared).set_initial_colours(device_info)
    full_colors = list(shared.user_colors)
    assert len(full_colors) == len(COLORS)
    assert full_colors[-1][:3] == DEFAULT_NO_MOP_RGB

    short_colors = full_colors[:-1]

    # update_user_colors completes the list with the default no-mop color.
    shared.update_user_colors(short_colors)
    assert shared.user_colors == full_colors

    # Assigning the short list directly must not crash the drawing either.
    expected = asyncio.run(render("short_expected", device_info))
    actual = asyncio.run(render("short_direct", device_info, short_colors))

    assert np.array_equal(actual, expected)

    # The no-mop area is drawn (the image differs from the one without it).
    hidden_info = {**device_info, "disable_no_mop_areas": True}
    hidden = asyncio.run(render("short_hidden", hidden_info, short_colors))
    assert not np.array_equal(actual, hidden)
