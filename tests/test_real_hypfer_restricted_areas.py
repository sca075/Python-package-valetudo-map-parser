"""Render a real Hypfer map export that has restricted areas.

The map (ValetudoMapExport-TightSquigglyTrout) contains 3 no-go areas, 1 no-mop
area and 1 active zone. Each zone type must be drawn only when its own element
is enabled: no-go areas by RESTRICTED_AREA, no-mop areas by NO_MOP_AREA.

Set VALETUDO_TEST_OUTPUT_DIR to also save the rendered PNGs of the 4
configurations to that directory (nothing is written otherwise).
"""

import asyncio
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np


# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from SCR.valetudo_map_parser.config.colors import ColorsManagement
from SCR.valetudo_map_parser.config.shared import CameraSharedManager
from SCR.valetudo_map_parser.hypfer_handler import HypferMapImageHandler


MAP_FILE = (
    Path(__file__).parent / "ValetudoMapExport-TightSquigglyTrout-2026-12-20T23-40-22.json"
)

# Unique colors with full alpha, so the zones replace the floor pixels exactly.
NO_GO_RGB = (250, 10, 10)
NO_MOP_RGB = (10, 250, 250)
DEFAULT_WALL_RGB = (255, 255, 0)

CONFIGS = {
    "all_enabled": {},
    "no_mop_disabled": {"disable_no_mop_areas": True},
    "restricted_disabled": {"disable_restricted_areas": True},
    "both_disabled": {"disable_restricted_areas": True, "disable_no_mop_areas": True},
}


def count_color(pixels, rgb):
    return int(np.all(pixels == rgb, axis=-1).sum())


def load_map_json():
    with open(MAP_FILE, encoding="utf-8") as file:
        return json.load(file)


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


async def render(name, device_info):
    """Render the real map and return the RGB pixels."""
    shared = CameraSharedManager(name, device_info).get_instance()
    ColorsManagement(shared).set_initial_colours(device_info)
    image, _ = await HypferMapImageHandler(shared).async_get_image(load_map_json())
    assert image is not None, f"Image generation failed for {name}"

    output_dir = os.environ.get("VALETUDO_TEST_OUTPUT_DIR")
    if output_dir:
        image.save(Path(output_dir) / f"real_hypfer_{name}.png")

    pixels = np.array(image.convert("RGB"))
    assert count_color(pixels, DEFAULT_WALL_RGB) > 0, "The map was not drawn"
    return pixels


def render_all_configs():
    return {
        name: asyncio.run(render(f"real_{name}", build_device_info(**extra)))
        for name, extra in CONFIGS.items()
    }


def test_map_has_restricted_areas():
    """The export is a raw Valetudo map payload with the expected zones."""
    map_json = load_map_json()
    types = Counter(entity["type"] for entity in map_json["entities"])

    assert map_json["__class"] == "ValetudoMap"
    assert types["no_go_area"] == 3
    assert types["no_mop_area"] == 1
    assert types["active_zone"] == 1


def test_real_map_restricted_areas_follow_their_own_switch():
    images = render_all_configs()
    counts = {
        name: {
            "no_go": count_color(pixels, NO_GO_RGB),
            "no_mop": count_color(pixels, NO_MOP_RGB),
        }
        for name, pixels in images.items()
    }

    # The obstacles are drawn with the no-go color too, so some no-go colored
    # pixels remain when the no-go areas are hidden. Compare against that baseline.
    obstacle_no_go = counts["both_disabled"]["no_go"]
    assert counts["restricted_disabled"]["no_go"] == obstacle_no_go

    # No-mop pixels: present when NO_MOP_AREA is enabled, whatever RESTRICTED_AREA is.
    assert counts["all_enabled"]["no_mop"] > 0
    assert counts["restricted_disabled"]["no_mop"] > 0
    assert counts["no_mop_disabled"]["no_mop"] == 0
    assert counts["both_disabled"]["no_mop"] == 0

    # No-go pixels: present when RESTRICTED_AREA is enabled, whatever NO_MOP_AREA is.
    assert counts["all_enabled"]["no_go"] > obstacle_no_go
    assert counts["no_mop_disabled"]["no_go"] > obstacle_no_go

    # The no-mop area is drawn after the no-go areas, so its size does not
    # depend on the no-go switch, and the no-go size not on the no-mop switch.
    assert counts["all_enabled"]["no_mop"] == counts["restricted_disabled"]["no_mop"]
    assert counts["all_enabled"]["no_go"] == counts["no_mop_disabled"]["no_go"]


def test_real_map_each_switch_changes_only_its_own_zones():
    images = render_all_configs()
    all_enabled = images["all_enabled"]
    no_mop_mask = np.all(all_enabled == NO_MOP_RGB, axis=-1)
    # No-go colored pixels of the zones, without the obstacles (same color).
    no_go_mask = np.all(all_enabled == NO_GO_RGB, axis=-1) & ~np.all(
        images["both_disabled"] == NO_GO_RGB, axis=-1
    )
    assert no_mop_mask.any() and no_go_mask.any()

    # Every switch changes the image.
    for name in ("no_mop_disabled", "restricted_disabled", "both_disabled"):
        assert not np.array_equal(images[name], all_enabled), name
    assert not np.array_equal(images["no_mop_disabled"], images["restricted_disabled"])

    changed_by_no_mop = np.any(images["no_mop_disabled"] != all_enabled, axis=-1)
    changed_by_no_go = np.any(images["restricted_disabled"] != all_enabled, axis=-1)

    # Hiding the no-mop area changes exactly the pixels of the no-mop area.
    assert np.array_equal(changed_by_no_mop, no_mop_mask)

    # Hiding the restricted areas changes the no-go areas (and the active zone,
    # which has the same switch) but never the no-mop area.
    assert not (changed_by_no_go & no_mop_mask).any()
    assert not (no_go_mask & ~changed_by_no_go).any()

    # Hiding both changes exactly the union of the two.
    changed_by_both = np.any(images["both_disabled"] != all_enabled, axis=-1)
    assert np.array_equal(changed_by_both, changed_by_no_mop | changed_by_no_go)
