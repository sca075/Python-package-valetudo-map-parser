"""
Image Draw Class for Valetudo Hypfer Image Handling.
This class is used to simplify the ImageHandler class.
Version: 0.1.10
"""

from __future__ import annotations

import logging

from .config.colors import ColorIndex
from .config.drawable_elements import DrawableElement, segment_is_enabled
from .config.material import MaterialColors, MaterialTileRenderer
from .config.types import Color, JsonType, NumpyArray, RobotPosition, RoomStore
from .config.utils import point_in_polygon


_LOGGER = logging.getLogger(__name__)


class ImageDraw:
    """Class to handle the image creation.
    It Draws each element of the images, like the walls, zones, paths, etc."""

    def __init__(self, image_handler):
        self.img_h = image_handler
        self.file_name = self.img_h.shared.file_name
        if self.img_h.shared.robot_size is None:
            self.robot_size = 25
        else:
            self.robot_size = self.img_h.shared.robot_size

    async def draw_go_to_flag(
        self, np_array: NumpyArray, entity_dict: dict, color_go_to: Color
    ) -> NumpyArray:
        """Draw the goto target flag on the map."""
        go_to = entity_dict.get("go_to_target")
        if go_to:
            np_array = await self.img_h.draw.go_to_flag(
                np_array,
                (go_to[0]["points"][0], go_to[0]["points"][1]),
                self.img_h.shared.image_rotate,
                color_go_to,
            )
        return np_array

    async def async_draw_base_layer(
        self,
        img_np_array,
        compressed_pixels_list,
        layer_type,
        color_wall,
        color_zone_clean,
        pixel_size,
        disabled_rooms=None,
    ):
        """Draw the base layer of the map with parallel processing for rooms.

        Args:
            img_np_array: The image array to draw on
            compressed_pixels_list: The list of compressed pixels to draw
            layer_type: The type of layer to draw (segment, floor, wall)
            color_wall: The color to use for walls
            color_zone_clean: The color to use for clean zones
            pixel_size: The size of each pixel
            disabled_rooms: A set of room IDs that are disabled

        Returns:
            A tuple of (room_id, img_np_array)
        """
        room_id = 0
        # Non-wrapping draw index for segment layers. Unlike room_id (which
        # cycles mod 16 for palette selection), this tracks the true segment
        # draw position so segment_ids can be indexed correctly past 16 rooms.
        segment_index = 0

        # Sequential processing for rooms/segments (dependencies require this)
        for compressed_pixels in compressed_pixels_list:
            pixels = self.img_h.data.sublist(compressed_pixels, 3)

            if layer_type in ["segment", "floor"]:
                img_np_array, room_id, segment_index = await self._process_room_layer(
                    img_np_array,
                    pixels,
                    layer_type,
                    room_id,
                    segment_index,
                    pixel_size,
                    color_zone_clean,
                )
            elif layer_type == "wall":
                img_np_array = await self._process_wall_layer(
                    img_np_array, pixels, pixel_size, color_wall, disabled_rooms
                )

        return room_id, img_np_array

    async def _process_room_layer(
        self,
        img_np_array,
        pixels,
        layer_type,
        room_id,
        segment_index,
        pixel_size,
        color_zone_clean,
    ):
        """Process a room layer (segment or floor)."""
        # Check if this room should be drawn. disable_room_N follows the
        # Valetudo segment ID, which can differ from the draw-order index when
        # segment IDs have gaps.
        draw_room = True
        if layer_type == "segment" and hasattr(self.img_h, "drawing_config"):
            segment_ids = getattr(
                getattr(self.img_h, "json_data", None), "segment_ids", []
            )
            segment_id = (
                segment_ids[segment_index] if segment_index < len(segment_ids) else None
            )
            draw_room = segment_is_enabled(
                self.img_h.drawing_config,
                segment_id,
                fallback_index=room_id + 1,
            )

        # Get the room color
        room_color = self.img_h.shared.rooms_colors[room_id]

        try:
            if layer_type == "floor":
                # Floor layers always use color_room_0 (rooms_colors[0])
                # This ensures consistency across different vacuum models
                room_color = self.img_h.shared.rooms_colors[0]
            elif layer_type == "segment":
                room_color = self._get_active_room_color(
                    room_id, room_color, color_zone_clean
                )

            # Only draw the room if it's enabled
            if draw_room:
                img_np_array = await self.img_h.draw.from_json_to_image(
                    img_np_array, pixels, pixel_size, room_color
                )

                # Apply material overlay if present for this segment and enabled
                if (
                    layer_type == "segment"
                    and hasattr(self.img_h, "json_data")
                    and self.img_h.drawing_config.is_enabled(
                        DrawableElement.MATERIAL_OVERLAY
                    )
                ):
                    # Valetudo segment IDs can have gaps, so the draw position
                    # (segment_index) is not the segment ID. segment_index does
                    # not wrap mod 16 the way room_id does, so it stays correct
                    # past the first 16 segments.
                    segment_ids = getattr(self.img_h.json_data, "segment_ids", [])
                    segment_id = (
                        segment_ids[segment_index]
                        if segment_index < len(segment_ids)
                        else None
                    )
                    materials = getattr(self.img_h.json_data, "materials", {})
                    material = materials.get(segment_id)
                    if material and material != "generic":
                        # Get material colors from shared.user_colors using named indices
                        material_colors = MaterialColors(
                            wood_rgba=self.img_h.shared.user_colors[
                                ColorIndex.MATERIAL_WOOD
                            ],
                            tile_rgba=self.img_h.shared.user_colors[
                                ColorIndex.MATERIAL_TILE
                            ],
                        )
                        img_np_array = self._apply_material_overlay(
                            img_np_array,
                            pixels,
                            pixel_size,
                            material,
                            material_colors,
                        )

            # Increment indices only for segment layers, not for floor layers.
            # room_id cycles mod 16 for palette selection; segment_index does
            # not wrap so it tracks the true draw position for segment_ids.
            if layer_type == "segment":
                room_id = (room_id + 1) % 16  # Cycle room_id back to 0 after 15
                segment_index += 1

        except IndexError as e:
            _LOGGER.debug("%s: Image Draw Error: %s", self.file_name, str(e))

        return img_np_array, room_id, segment_index

    def _apply_material_overlay(
        self, img_np_array, pixels, pixel_size, material, material_colors
    ):
        """Apply material texture overlay to a room segment."""
        try:
            tile = MaterialTileRenderer.get_tile(material, pixel_size, material_colors)
            if tile is None:
                return img_np_array

            if not pixels:
                return img_np_array

            # Apply overlay directly to each pixel block
            for x, y, count in pixels:
                row = y * pixel_size
                col = x * pixel_size
                for i in range(count):
                    c_start = col + i * pixel_size
                    c_end = c_start + pixel_size
                    overlay = MaterialTileRenderer.tile_block(
                        tile, row, row + pixel_size, c_start, c_end
                    )
                    region = img_np_array[row : row + pixel_size, c_start:c_end]
                    alpha = overlay[..., 3:4] / 255.0
                    region[:] = (1 - alpha) * region + alpha * overlay

        except (IndexError, ValueError, TypeError, AttributeError) as e:
            _LOGGER.debug("%s: Material overlay error: %s", self.file_name, str(e))

        return img_np_array

    def _get_active_room_color(self, room_id, room_color, color_zone_clean):
        """Adjust the room color if the room is active."""
        if self.img_h.active_zones and room_id < len(self.img_h.active_zones):
            if self.img_h.active_zones[room_id] == 1:
                return tuple(
                    ((2 * room_color[i]) + color_zone_clean[i]) // 3 for i in range(4)
                )
        return room_color

    async def _process_wall_layer(
        self, img_np_array, pixels, pixel_size, color_wall, disabled_rooms=None
    ):
        """Process a wall layer.

        Args:
            img_np_array: The image array to draw on
            pixels: The pixels to draw
            pixel_size: The size of each pixel
            color_wall: The color to use for the walls
            disabled_rooms: A set of room IDs that are disabled

        Returns:
            The updated image array
        """
        # Draw walls

        # If there are no disabled rooms, draw all walls
        if not disabled_rooms:
            return await self.img_h.draw.from_json_to_image(
                img_np_array, pixels, pixel_size, color_wall
            )

        # If there are disabled rooms, we need to check each wall pixel
        # to see if it belongs to a disabled room

        # Get the element map if available
        element_map = getattr(self.img_h, "element_map", None)
        if element_map is None:
            _LOGGER.debug(
                "%s: Element map not available, drawing all walls", self.file_name
            )
            return await self.img_h.draw.from_json_to_image(
                img_np_array, pixels, pixel_size, color_wall
            )

        # Filter out walls that belong to disabled rooms
        filtered_pixels = []
        for x, y, z in pixels:
            # Check if this wall pixel is adjacent to a disabled room
            # by checking the surrounding pixels in the element map
            is_disabled_room_wall = False

            # Check the element map at this position and surrounding positions
            # to see if this wall is adjacent to a disabled room
            for dx in range(-1, 2):
                for dy in range(-1, 2):
                    # Skip the center pixel
                    if dx == 0 and dy == 0:
                        continue

                    # Calculate the position to check
                    check_x = x + dx
                    check_y = y + dy

                    # Make sure the position is within bounds
                    if (
                        check_x < 0
                        or check_y < 0
                        or check_x >= element_map.shape[1]
                        or check_y >= element_map.shape[0]
                    ):
                        continue

                    # Get the element at this position
                    element = element_map[check_y, check_x]

                    # Check if this element is a disabled one
                    # Room elements are in the range 101-115 (ROOM_1 to ROOM_15)
                    if 101 <= element <= 115:
                        room_id = element - 101  # Convert to 0-based index
                        if room_id in disabled_rooms:
                            is_disabled_room_wall = True
                            break

                if is_disabled_room_wall:
                    break

            # If this wall is not adjacent to a disabled room, add it to the filtered pixels
            if not is_disabled_room_wall:
                filtered_pixels.append((x, y, z))

        # Draw the filtered walls
        if filtered_pixels:
            return await self.img_h.draw.from_json_to_image(
                img_np_array, filtered_pixels, pixel_size, color_wall
            )

        return img_np_array

    async def async_draw_obstacle(
        self, np_array: NumpyArray, obstacle_positions: list[dict], color_no_go: Color
    ) -> NumpyArray:
        """Draw the obstacle positions from the entity data."""
        if obstacle_positions:
            await self.img_h.draw.async_draw_obstacles(
                np_array, obstacle_positions, color_no_go
            )
        return np_array

    async def async_draw_charger(
        self,
        np_array: NumpyArray,
        entity_dict: dict,
        color_charger: Color,
    ) -> NumpyArray:
        """Get the charger position from the entity data."""
        try:
            charger_pos = entity_dict.get("charger_location")
        except KeyError:
            _LOGGER.debug("%s: No charger position found.", self.file_name)
            return np_array
        if charger_pos:
            charger_pos = charger_pos[0]["points"]
            self.img_h.charger_pos = {
                "x": charger_pos[0],
                "y": charger_pos[1],
            }
            np_array = await self.img_h.draw.battery_charger(
                np_array, charger_pos[0], charger_pos[1], color_charger
            )
            return np_array
        return np_array

    async def async_draw_zones(
        self,
        m_json: JsonType,
        np_array: NumpyArray,
        color_zone_clean: Color,
        color_no_go: Color,
        color_carpet: Color = None,
        color_no_mop: Color = None,
    ) -> NumpyArray:
        """Get the zone clean from the JSON data.

        Each zone type is drawn only if its own element is enabled:
        RESTRICTED_AREA for the active and no-go zones, NO_MOP_AREA for the
        no-mop zones (independent of RESTRICTED_AREA) and CARPET for carpets.
        """
        drawing_config = self.img_h.drawing_config
        restricted_enabled = drawing_config.is_enabled(DrawableElement.RESTRICTED_AREA)

        try:
            zone_clean = self.img_h.data.find_zone_entities(m_json)
        except (ValueError, KeyError):
            zone_clean = None

        if zone_clean:
            # Process zones sequentially to avoid memory-intensive array copies
            # This is more memory-efficient than parallel processing with copies

            # Active zones
            zones_active = zone_clean.get("active_zone")
            if zones_active and restricted_enabled:
                np_array = await self.img_h.draw.zones(
                    np_array, zones_active, color_zone_clean
                )

            # No-go zones
            no_go_zones = zone_clean.get("no_go_area")
            if no_go_zones and restricted_enabled:
                np_array = await self.img_h.draw.zones(
                    np_array, no_go_zones, color_no_go
                )

            # No-mop zones, fall back to the no-go color if no color is given
            no_mop_zones = zone_clean.get("no_mop_area")
            if no_mop_zones and drawing_config.is_enabled(DrawableElement.NO_MOP_AREA):
                np_array = await self.img_h.draw.zones(
                    np_array,
                    no_mop_zones,
                    color_no_go if color_no_mop is None else color_no_mop,
                )

            # Carpet zones (kept behind RESTRICTED_AREA as before this change)
            carpet_zones = zone_clean.get("carpet")
            if (
                carpet_zones
                and color_carpet
                and restricted_enabled
                and drawing_config.is_enabled(DrawableElement.CARPET)
            ):
                np_array = await self.img_h.draw.zones(
                    np_array, carpet_zones, color_carpet
                )

        return np_array

    async def async_draw_virtual_walls(
        self, m_json: JsonType, np_array: NumpyArray, color_no_go: Color
    ) -> NumpyArray:
        """Get the virtual walls from the JSON data."""
        try:
            virtual_walls = self.img_h.data.find_virtual_walls(m_json)
        except (ValueError, KeyError):
            virtual_walls = None

        if virtual_walls:
            _LOGGER.debug("%s: Got virtual walls.", self.file_name)
            np_array = await self.img_h.draw.draw_virtual_walls(
                np_array, virtual_walls, color_no_go
            )
        return np_array

    async def async_draw_paths(
        self,
        np_array: NumpyArray,
        m_json: JsonType,
        color_move: Color,
        color_gray: Color,
        color_mop_move: Color,
    ) -> NumpyArray:
        """Get the paths from the JSON data."""
        # Initialize the variables
        path_pixels = None
        predicted_path = None
        # Extract the paths data from the JSON data.
        try:
            paths_data = self.img_h.data.find_paths_entities(m_json)
            predicted_path = paths_data.get("predicted_path", [])
            path_pixels = paths_data.get("path", [])
        except KeyError as e:
            _LOGGER.debug("%s: Error extracting paths data:", str(e))

        if predicted_path:
            predicted_path = predicted_path[0]["points"]
            predicted_path = self.img_h.data.sublist(predicted_path, 2)
            predicted_pat2 = self.img_h.data.sublist_join(predicted_path, 2)
            np_array = await self.img_h.draw.lines(
                np_array, predicted_pat2, 2, color_gray
            )
        if path_pixels:
            # Calculate path width and color based on mop mode
            if self.img_h.shared.mop_mode:
                path_width = self.img_h.shared.mop_path_width
                path_color = color_mop_move
            else:
                path_width = 5  # Default width
                path_color = color_move

            for path in path_pixels:
                # Get the points from the current path and extend multiple paths.
                points = path.get("points", [])
                sublist = self.img_h.data.sublist(points, 2)
                self.img_h.shared.map_new_path = self.img_h.data.sublist_join(
                    sublist, 2
                )
                np_array = await self.img_h.draw.lines(
                    np_array, self.img_h.shared.map_new_path, path_width, path_color
                )
        return np_array

    def _check_active_zone_and_set_zooming(self) -> None:
        """Helper function to check active zones and set zooming state."""
        if self.img_h.active_zones and self.img_h.robot_in_room:
            segment_id = str(self.img_h.robot_in_room["id"])
            room_store = RoomStore(self.file_name)
            room_keys = list(room_store.get_rooms().keys())

            if segment_id in room_keys:
                position = room_keys.index(segment_id)
                if position < len(self.img_h.active_zones):
                    self.img_h.zooming = bool(self.img_h.active_zones[position])
                else:
                    self.img_h.zooming = False
            else:
                _LOGGER.debug(
                    "%s: Segment ID %s not found in room_keys %s",
                    self.file_name,
                    segment_id,
                    room_keys,
                )
                self.img_h.zooming = False
        else:
            self.img_h.zooming = False

    def _create_robot_position_dict(
        self, robot_x: int, robot_y: int, angle: float, room_name: str | None
    ) -> RobotPosition:
        """Create a robot position dictionary."""
        return {
            "x": robot_x,
            "y": robot_y,
            "angle": angle,
            "in_room": room_name,
        }

    def _check_cached_room_outline(
        self, robot_x: int, robot_y: int, angle: float
    ) -> RobotPosition | None:
        """Check if robot is still in cached room using outline."""
        if "outline" in self.img_h.robot_in_room:
            outline = self.img_h.robot_in_room["outline"]
            if point_in_polygon(int(robot_x), int(robot_y), outline):
                self._check_active_zone_and_set_zooming()
                return self._create_robot_position_dict(
                    robot_x, robot_y, angle, self.img_h.robot_in_room["room"]
                )
        return None

    def _check_cached_room_bbox(
        self, robot_x: int, robot_y: int, angle: float
    ) -> RobotPosition | None:
        """Check if robot is still in cached room using bounding box."""
        if all(k in self.img_h.robot_in_room for k in ["left", "right", "up", "down"]):
            if (
                (self.img_h.robot_in_room["right"] >= int(robot_x))
                and (self.img_h.robot_in_room["left"] <= int(robot_x))
            ) and (
                (self.img_h.robot_in_room["down"] >= int(robot_y))
                and (self.img_h.robot_in_room["up"] <= int(robot_y))
            ):
                self._check_active_zone_and_set_zooming()
                return self._create_robot_position_dict(
                    robot_x, robot_y, angle, self.img_h.robot_in_room["room"]
                )
        return None

    def _check_room_with_outline(
        self, room: dict, room_count: int, robot_x: int, robot_y: int, angle: float
    ) -> RobotPosition | None:
        """Check if robot is in room using outline polygon."""
        outline = room["outline"]
        if point_in_polygon(int(robot_x), int(robot_y), outline):
            self.img_h.robot_in_room = {
                "id": room.get("id", room_count),
                "room": str(room["name"]),
                "outline": outline,
            }
            self._check_active_zone_and_set_zooming()
            return self._create_robot_position_dict(
                robot_x, robot_y, angle, self.img_h.robot_in_room["room"]
            )
        return None

    def _check_room_with_corners(
        self, room: dict, room_count: int, robot_x: int, robot_y: int, angle: float
    ) -> RobotPosition | None:
        """Check if robot is in room using corner bounding box."""
        corners = room["corners"]
        self.img_h.robot_in_room = {
            "id": room.get("id", room_count),
            "left": int(corners[0][0]),
            "right": int(corners[2][0]),
            "up": int(corners[0][1]),
            "down": int(corners[2][1]),
            "room": str(room["name"]),
        }
        if (
            (self.img_h.robot_in_room["right"] >= int(robot_x))
            and (self.img_h.robot_in_room["left"] <= int(robot_x))
        ) and (
            (self.img_h.robot_in_room["down"] >= int(robot_y))
            and (self.img_h.robot_in_room["up"] <= int(robot_y))
        ):
            self._check_active_zone_and_set_zooming()
            return self._create_robot_position_dict(
                robot_x, robot_y, angle, self.img_h.robot_in_room["room"]
            )
        return None

    async def async_get_robot_in_room(
        self, robot_y: int = 0, robot_x: int = 0, angle: float = 0.0
    ) -> RobotPosition:
        """Get the robot position and return in what room is."""
        # Check cached room first
        if self.img_h.robot_in_room:
            result = self._check_cached_room_outline(robot_x, robot_y, angle)
            if result:
                return result
            result = self._check_cached_room_bbox(robot_x, robot_y, angle)
            if result:
                return result

        # Prepare for room search
        last_room = self.img_h.robot_in_room
        map_boundary = 20000

        # Check boundary conditions or missing room data
        if (
            abs(robot_x) > map_boundary
            or abs(robot_y) > map_boundary
            or self.img_h.rooms_pos is None
        ):
            self.img_h.robot_in_room = last_room
            self.img_h.zooming = False
            return self._create_robot_position_dict(
                robot_x, robot_y, angle, last_room["room"] if last_room else None
            )

        # Search through all rooms
        for room_count, room in enumerate(self.img_h.rooms_pos):
            if "outline" in room:
                result = self._check_room_with_outline(
                    room, room_count, robot_x, robot_y, angle
                )
                if result:
                    return result
            elif "corners" in room:
                result = self._check_room_with_corners(
                    room, room_count, robot_x, robot_y, angle
                )
                if result:
                    return result

        # Robot not found in any room
        self.img_h.robot_in_room = last_room
        self.img_h.zooming = False
        return self._create_robot_position_dict(
            robot_x, robot_y, angle, last_room["room"] if last_room else None
        )

    async def async_get_robot_position(self, entity_dict: dict) -> tuple | None:
        """Get the robot position from the entity data."""
        robot_pos = None
        robot_position = None
        robot_position_angle = None
        try:
            robot_pos = entity_dict.get("robot_position")
        except KeyError:
            _LOGGER.debug("%s No robot position found.", self.file_name)
            return None, None, None
        finally:
            if robot_pos:
                robot_position = robot_pos[0]["points"]
                robot_position_angle = round(
                    float(robot_pos[0]["metaData"]["angle"]), 1
                )
                if self.img_h.rooms_pos is None:
                    self.img_h.robot_pos = {
                        "x": robot_position[0],
                        "y": robot_position[1],
                        "angle": robot_position_angle,
                    }
                else:
                    self.img_h.robot_pos = await self.async_get_robot_in_room(
                        robot_y=(robot_position[1]),
                        robot_x=(robot_position[0]),
                        angle=robot_position_angle,
                    )

        return robot_pos, robot_position, robot_position_angle
