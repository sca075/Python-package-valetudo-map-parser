"""Room visibility follows Valetudo segment IDs, not draw order."""

from SCR.valetudo_map_parser.config.drawable_elements import (
    DrawableElement,
    DrawingConfig,
    segment_is_enabled,
    segment_room_id,
)


def _config_with_hidden(*room_ids: int) -> DrawingConfig:
    """Return a drawing config with the given segment IDs disabled."""
    config = DrawingConfig()
    for room_id in room_ids:
        config.disable_element(getattr(DrawableElement, f"ROOM_{room_id}"))
    return config


def test_segment_room_id_uses_valetudo_id_when_present():
    """A numeric segment ID wins over the draw-order fallback."""
    assert segment_room_id("7", fallback_index=6) == 7
    assert segment_room_id(None, fallback_index=6) == 6
    assert segment_room_id("nope", fallback_index=6) == 6
    assert segment_room_id("16", fallback_index=1) is None


def test_hiding_segment_seven_does_not_hide_the_seventh_layer():
    """disable_room_7 hides segment 7 even when it is not the seventh layer."""
    config = _config_with_hidden(7)
    # Upstairs-style IDs: 1, 3, 4, 5, 6, 7, 8. Segment 8 is the seventh layer.
    assert segment_is_enabled(config, "7", fallback_index=6) is False
    assert segment_is_enabled(config, "8", fallback_index=7) is True
    assert segment_is_enabled(config, "6", fallback_index=5) is True
