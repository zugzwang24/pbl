"""Capture reproducible 10 Hz dashcam and ground truth clips from CARLA 0.9."""

from __future__ import annotations

import argparse
import csv
import json
import math
import queue
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory


FPS = 10
FRAME_COUNT = 90
SPEED_MPS = 14.0
ROAD_LOOKAHEAD_M = 205.0
LANE_WIDTH_M = 3.5
WIDTH, HEIGHT = 1280, 720
FOV_DEG = 52.0
CAMERA_FORWARD_M = 0.80
CAMERA_HEIGHT_M = 1.68
CAMERA_PITCH_DEG = -5.5
VEHICLE_GROUND_CLEARANCE_M = 0.04
THRESHOLD_M = 30.0
FIRST_CROSSING_FRAME = 50
STOCK_CUTIN_SOURCE = "stock_town04_cutin"
STOCK_CUTIN_SPEEDS = ((0.0, 8.5), (2.5, 8.5), (3.0, 14.0), (6.0, 14.0), (6.7, 1.0), (8.9, 1.0))


@dataclass(frozen=True)
class CameraView:
    width: int
    height: int
    fov_deg: float
    forward_m: float
    height_m: float
    pitch_deg: float


DASHCAM = CameraView(WIDTH, HEIGHT, FOV_DEG, CAMERA_FORWARD_M, CAMERA_HEIGHT_M, CAMERA_PITCH_DEG)
OVERHEAD = CameraView(1280, 960, 64.0, 21.0, 62.0, -90.0)


@dataclass(frozen=True)
class Scenario:
    name: str
    distance_m: float
    hold: bool


SCENARIOS = (Scenario("cutin_25m", 25.0, True), Scenario("retreat_25m", 25.0, False),
             Scenario("cutin_35m", 35.0, True))


@dataclass(frozen=True)
class Road:
    x: float
    y: float
    z: float
    yaw_deg: float
    lane_width: float
    adjacent_left: float
    map_name: str
    road_id: int
    lane_id: int
    source: str

    def point(self, forward: float, left: float) -> tuple[float, float]:
        yaw = math.radians(self.yaw_deg)
        c, s = math.cos(yaw), math.sin(yaw)
        return self.x + forward * c + left * s, self.y + forward * s - left * c

    def coordinates(self, x: float, y: float) -> tuple[float, float]:
        yaw = math.radians(self.yaw_deg)
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = x - self.x, y - self.y
        return dx * c + dy * s, dx * s - dy * c


def heading_difference(a: float, b: float) -> float:
    return (a - b + 180.0) % 360.0 - 180.0


def driving_neighbor(carla, waypoint, other) -> bool:
    return (
        other is not None and other.lane_type == carla.LaneType.Driving and not other.is_junction
        and other.road_id == waypoint.road_id and abs(other.lane_width - LANE_WIDTH_M) <= 0.20
        and abs(heading_difference(other.transform.rotation.yaw, waypoint.transform.rotation.yaw)) <= 1.0
    )


def select_road(carla, road_map, source: str, *, first_waypoint=None,
                lookahead_m: float = ROAD_LOOKAHEAD_M) -> Road | None:
    # Sample well ahead of the last actor position so the lane does not end in the shot.
    coarse = tuple(s for s in (0.0, 20.0, 45.0, 75.0, 105.0, 140.0, 175.0) if s < lookahead_m)
    coarse += (lookahead_m,)
    stations = (*coarse, *(s for s in range(5, int(lookahead_m), 5) if s not in coarse))
    waypoints = (first_waypoint,) if first_waypoint is not None else road_map.generate_waypoints(4.0)
    for first in waypoints:
        if first.is_junction or first.lane_type != carla.LaneType.Driving:
            continue
        if abs(first.lane_width - LANE_WIDTH_M) > 0.15:
            continue
        left, right = first.get_left_lane(), first.get_right_lane()
        if not driving_neighbor(carla, first, left) or not driving_neighbor(carla, first, right):
            continue
        loc, rotation = first.transform.location, first.transform.rotation
        road = Road(loc.x, loc.y, loc.z, rotation.yaw, first.lane_width, first.lane_width,
                    road_map.name, first.road_id, first.lane_id, source)
        _, initial_left = road.coordinates(left.transform.location.x, left.transform.location.y)
        if abs(initial_left - first.lane_width) > 0.20:
            continue
        for distance in stations:
            samples = first.next(distance) if distance else [first]
            if len(samples) != 1:
                break
            wp = samples[0]
            if wp.road_id != first.road_id or wp.lane_id != first.lane_id or wp.is_junction:
                break
            neighbors = wp.get_left_lane(), wp.get_right_lane()
            if not all(driving_neighbor(carla, wp, side) for side in neighbors):
                break
            _, lane_center = road.coordinates(wp.transform.location.x, wp.transform.location.y)
            # The assigned straight boundaries must agree with the stock road's
            # markings, including at the frame that first puts the center inside.
            if abs(lane_center) + abs(wp.lane_width - first.lane_width) / 2 > 0.01:
                break
            valid = True
            for side, lane in zip((0, 1, -1), (wp, *neighbors)):
                position = lane.transform.location
                _, local_y = road.coordinates(position.x, position.y)
                valid &= abs(local_y - side * first.lane_width) <= 0.20
                valid &= abs(position.z - loc.z) <= 0.085
                valid &= abs(lane.lane_width - first.lane_width) <= 0.15
                valid &= abs(heading_difference(lane.transform.rotation.yaw, rotation.yaw)) <= 0.6
            if not valid:
                break
        else:
            return Road(loc.x, loc.y, loc.z, rotation.yaw, first.lane_width, initial_left,
                        road_map.name, first.road_id, first.lane_id, source)
    return None


def opendrive_road() -> str:
    lanes = []
    for lane_id in (-1, -2, -3):
        marking = "solid" if lane_id == -3 else "broken"
        lanes.append(f'<lane id="{lane_id}" type="driving" level="false"><link/>'
                     f'<width sOffset="0" a="{LANE_WIDTH_M}" b="0" c="0" d="0"/>'
                     f'<roadMark sOffset="0" type="{marking}" weight="standard" color="white" width="0.15"/>'
                     '</lane>')
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<OpenDRIVE>
  <header revMajor="1" revMinor="4" name="cutin_test" version="1.0" date="" north="30" south="-30" east="275" west="0"/>
  <road name="Cut-in test road" length="275.0" id="1" junction="-1">
    <link/>
    <type s="0" type="motorway"><speed max="25" unit="m/s"/></type>
    <planView><geometry s="0" x="0" y="0" hdg="0" length="275"><line/></geometry></planView>
    <elevationProfile><elevation s="0" a="0" b="0" c="0" d="0"/></elevationProfile>
    <lanes><laneSection s="0">
      <center><lane id="0" type="none" level="false"><roadMark sOffset="0" type="solid" weight="standard" color="white" width="0.15"/></lane></center>
      <right>{''.join(lanes)}</right>
    </laneSection></lanes>
    <objects/><signals/>
  </road>
</OpenDRIVE>
'''


def prepare_world(carla, client, map_name: str, mode: str):
    if mode == "stock-cutin":
        if map_name not in {"Town04", "Town04_Opt"}:
            raise ValueError("The stock cut-in corridor is available on Town04 and Town04_Opt.")
        world = client.get_world()
        if world.get_map().name.replace("\\", "/").rsplit("/", 1)[-1] != map_name:
            print(f"Loading CARLA {map_name}", flush=True)
            world = client.load_world(map_name)
        road_map = world.get_map()
        first = road_map.get_waypoint_xodr(45, 5, 402.0)
        if first is None:
            raise RuntimeError("Town04 road 45, lane 5, station 402 m is absent.")
        road = select_road(carla, road_map, STOCK_CUTIN_SOURCE, first_waypoint=first, lookahead_m=120.0)
        if road is None:
            raise RuntimeError("The 120 m Town04 cut-in corridor did not pass the flatness and lane checks.")
        return world, road

    if mode != "opendrive":
        world = client.get_world()
        candidates = [map_name]
        available = {name.rsplit("/", 1)[-1] for name in client.get_available_maps()}
        if mode == "auto" and map_name != "Town06" and "Town06" in available:
            candidates.append("Town06")
        for candidate in candidates:
            if world.get_map().name.replace("\\", "/").rsplit("/", 1)[-1] != candidate:
                print(f"Loading CARLA {candidate}", flush=True)
                world = client.load_world(candidate)
            road = select_road(carla, world.get_map(), "stock")
            if road is not None:
                return world, road
        if mode == "stock":
            raise RuntimeError(f"No straight, flat three-lane corridor on {map_name}.")
        print(f"No qualifying corridor on {', '.join(candidates)}. Generating a flat OpenDRIVE road.", flush=True)
    parameters = carla.OpendriveGenerationParameters(vertex_distance=1.0, max_road_length=35.0,
                                                     wall_height=0.0, additional_width=0.0,
                                                     smooth_junctions=False, enable_mesh_visibility=True)
    world = client.generate_opendrive_world(opendrive_road(), parameters)
    road = select_road(carla, world.get_map(), "generated_opendrive")
    if road is None:
        raise RuntimeError("Could not verify the generated three-lane road.")
    return world, road


def longitudinal_samples(road: Road) -> list[tuple[float, float]]:
    if road.source != STOCK_CUTIN_SOURCE:
        return [(SPEED_MPS * (frame / FPS), SPEED_MPS) for frame in range(FRAME_COUNT)]

    def stock_speed(time_s: float) -> float:
        for (start, initial), (end, final) in zip(STOCK_CUTIN_SPEEDS, STOCK_CUTIN_SPEEDS[1:]):
            if time_s <= end:
                return initial + (final - initial) * (time_s - start) / (end - start)
        return STOCK_CUTIN_SPEEDS[-1][1]

    # Keep 14 m/s through the maneuvers. Slowing at the start and end fits the
    # actual three-lane corridor without altering any lateral or distance schedule.
    samples = [(0.0, stock_speed(0.0))]
    for frame in range(1, FRAME_COUNT):
        past_station, past_speed = samples[-1]
        speed = stock_speed(frame / FPS)
        samples.append((past_station + (past_speed + speed) / (2 * FPS), speed))
    return samples


def target_lateral(scenario: Scenario, frame: float, road: Road) -> float:
    edge = road.lane_width / 2
    if not scenario.hold:
        approach = min(1.0, max(0.0, (frame - 44.5) / 12.0))
        # The body overlaps the stripe briefly. Its center stays in the adjacent lane.
        nearest_center = edge + 0.35
        return road.adjacent_left - (road.adjacent_left - nearest_center) * math.sin(math.pi * approach) ** 2

    start = 29.0
    # Phase-shift using the measured lane separation so sample 50 is the first inside.
    progress_at_crossing = (edge - 0.015) / road.adjacent_left
    phase_at_crossing = math.acos(2 * progress_at_crossing - 1)
    duration = (FIRST_CROSSING_FRAME - start) * math.pi / phase_at_crossing
    phase = min(1.0, max(0.0, (frame - start) / duration))
    return road.adjacent_left * (1 + math.cos(math.pi * phase)) / 2


def vehicle_transform(carla, road: Road, bbox, station: float, lateral: float, yaw_deg: float):
    x, y = road.point(station, lateral)
    if bbox is None:
        return carla.Transform(carla.Location(x=x, y=y, z=road.z + 0.30), carla.Rotation(yaw=yaw_deg))
    yaw = math.radians(yaw_deg)
    c, s = math.cos(yaw), math.sin(yaw)
    x -= bbox.location.x * c - bbox.location.y * s
    y -= bbox.location.x * s + bbox.location.y * c
    z = road.z + VEHICLE_GROUND_CLEARANCE_M - bbox.location.z + bbox.extent.z
    return carla.Transform(carla.Location(x=x, y=y, z=z), carla.Rotation(yaw=yaw_deg))


def vehicle_center(carla, actor_transform, bbox):
    center = bbox.location
    # CARLA's transform() mutates its input, so pass a copy of the box offset.
    return actor_transform.transform(carla.Location(x=center.x, y=center.y, z=center.z))


def spawn_car(carla, world, road: Road, role: str, station: float, lateral: float,
              preferred_type: str | None = None):
    library = world.get_blueprint_library()
    preferred = ("vehicle.lincoln.mkz_2017", "vehicle.lincoln.mkz2017", "vehicle.tesla.model3")
    if preferred_type is not None:
        preferred = (preferred_type, "vehicle.mercedes.sprinter", "vehicle.volkswagen.t2_2021",
                     "vehicle.volkswagen.t2", "vehicle.ford.ambulance")
    available = {item.id: item for item in library.filter("vehicle.*")}
    blueprint = next((available[name] for name in preferred if name in available), None)
    if blueprint is None:
        raise RuntimeError(f"No requested or compatible CARLA vehicle blueprint is available: {', '.join(preferred)}.")
    if preferred_type is not None and blueprint.id != preferred_type:
        print(f"Using {blueprint.id} because {preferred_type} is unavailable.", flush=True)
    blueprint.set_attribute("role_name", role)
    if blueprint.has_attribute("color"):
        if preferred_type is None:
            blueprint.set_attribute("color", "215,28,22" if role == "cutin_target" else "30,38,52")
        elif blueprint.get_attribute("color").is_modifiable:
            blueprint.set_attribute("color", "235,235,235")
    transform = vehicle_transform(carla, road, None, station, lateral, road.yaw_deg)
    actor = world.spawn_actor(blueprint, transform)
    actor.set_simulate_physics(False)
    return actor


def calibration(view: CameraView = DASHCAM) -> dict:
    focal = view.width / (2 * math.tan(math.radians(view.fov_deg) / 2))
    angle = math.radians(view.pitch_deg)
    axes = ((0.0, -1.0, 0.0), (math.sin(angle), 0.0, -math.cos(angle)),
            (math.cos(angle), 0.0, math.sin(angle)))
    mount = (view.forward_m, 0.0, view.height_m)
    return {
        "image_size": [view.width, view.height], "horizontal_fov_deg": view.fov_deg,
        "camera_intrinsic": [[focal, 0.0, view.width / 2], [0.0, focal, view.height / 2], [0.0, 0.0, 1.0]],
        "distortion_opencv": [0.0] * 5,
        "camera_from_lidar": [[*axis, -sum(a * b for a, b in zip(axis, mount))] for axis in axes],
        "vehicle_from_lidar_translation_m": [0.0, 0.0, 0.0],
        "camera_mount_ego_forward_left_up_m": list(mount), "camera_pitch_deg": view.pitch_deg,
        "ego_coordinates": "Virtual lidar origin is the ego center projected onto z=0; x forward, y left, z up.",
    }


def spawn_camera(carla, world, ego, ego_box, ego_transform, road: Road, view: CameraView):
    blueprint = world.get_blueprint_library().find("sensor.camera.rgb")
    for attribute, value in {"image_size_x": view.width, "image_size_y": view.height, "fov": view.fov_deg,
                             "sensor_tick": 0, "enable_postprocess_effects": "false",
                             "lens_k": 0, "lens_kcube": 0, "lens_circle_multiplier": 0}.items():
        if blueprint.has_attribute(attribute):
            blueprint.set_attribute(attribute, str(value))
    transform = carla.Transform(carla.Location(x=ego_box.location.x + view.forward_m, y=ego_box.location.y,
                                               z=road.z + view.height_m - ego_transform.location.z),
                                carla.Rotation(pitch=view.pitch_deg))
    return world.spawn_actor(blueprint, transform, attach_to=ego, attachment_type=carla.AttachmentType.Rigid)


def image_box(bbox, target_transform, camera_transform, intrinsics: list[list[float]],
              view: CameraView, *, clamp_to_image: bool = True) -> tuple:
    inverse = camera_transform.get_inverse_matrix()
    pixels = []
    for vertex in bbox.get_world_vertices(target_transform):
        world_pos = vertex.x, vertex.y, vertex.z, 1.0
        ahead, right, up = [sum(a * b for a, b in zip(row, world_pos)) for row in inverse[:3]]
        if ahead > 0.01:
            pixels.append((intrinsics[0][0] * right / ahead + intrinsics[0][2],
                           -intrinsics[1][1] * up / ahead + intrinsics[1][2]))
    if not pixels:
        return "", "", "", ""
    u, v = zip(*pixels)
    if clamp_to_image:
        return (max(0.0, min(u)), max(0.0, min(v)),
                min(view.width - 1.0, max(u)), min(view.height - 1.0, max(v)))
    return min(u), min(v), max(u), max(v)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def capture_case(carla, world, road: Road, scenario: Scenario, output: Path,
                 *, far_vehicle: str | None = None, overhead: bool = False, pose_client=None) -> dict:
    rgb = output / "rgb"
    rgb.mkdir(parents=True)
    cameras = queue.Queue()
    actors = []
    camera = None
    truth, poses = [], []
    measured = {}
    saved = set()
    view = OVERHEAD if overhead else DASHCAM
    calibration_data = calibration(view)
    intrinsics = calibration_data["camera_intrinsic"]
    boundary = road.lane_width / 2
    previously_inside = previously_touching = False
    first_timestamp = None

    def save_images() -> None:
        while True:
            try:
                image = cameras.get_nowait()
            except queue.Empty:
                return
            if image.frame not in measured:
                continue
            idx, ego_transform, target_transform, timestamp = measured.pop(image.frame)
            if (image.width, image.height) != (view.width, view.height) or abs(image.fov - view.fov_deg) > 0.01:
                raise RuntimeError("Camera returned unexpected image dimensions or field of view.")
            if abs(image.timestamp - timestamp) > 0.001:
                raise RuntimeError(f"Camera and actor timestamps differ at capture frame {idx}.")
            filename = rgb / f"{idx:06d}.png"
            image.save_to_disk(str(filename))
            if not filename.is_file():
                raise RuntimeError(f"Could not save CARLA RGB frame {idx} to {filename}.")
            camera_transform = image.transform
            box = image_box(target_box, target_transform, camera_transform, intrinsics, view,
                            clamp_to_image=not overhead)
            if box[0] == "" or box[2] <= box[0] or box[3] <= box[1]:
                raise RuntimeError(f"Target was not visible in {scenario.name} frame {idx}.")
            truth[idx].update(zip(("target_x1", "target_y1", "target_x2", "target_y2"), box))
            if overhead:
                ego_pixels = image_box(ego_box, ego_transform, camera_transform, intrinsics, view,
                                       clamp_to_image=False)
                for x1, y1, x2, y2 in (box, ego_pixels):
                    if x1 == "" or not (0 <= x1 < x2 < view.width and 0 <= y1 < y2 < view.height):
                        raise RuntimeError(f"Overhead frame {idx} does not fully contain both vehicle boxes.")
                truth[idx].update(zip(("ego_x1", "ego_y1", "ego_x2", "ego_y2"), ego_pixels))
                loc, rot = camera_transform.location, camera_transform.rotation
                truth[idx].update(camera_carla_x_m=loc.x, camera_carla_y_m=loc.y, camera_carla_z_m=loc.z,
                                  camera_carla_pitch_deg=rot.pitch, camera_carla_yaw_deg=rot.yaw,
                                  camera_carla_roll_deg=rot.roll)
            saved.add(idx)

    try:
        ego = spawn_car(carla, world, road, "ego", 0.0, 0.0)
        actors.append(ego)
        requested_type = far_vehicle if scenario.name == "cutin_35m" else None
        target = spawn_car(carla, world, road, "cutin_target", scenario.distance_m, road.adjacent_left,
                           preferred_type=requested_type)
        actors.append(target)
        ego_type, target_type = ego.type_id, target.type_id
        ego_box, target_box = ego.bounding_box, target.bounding_box
        ego_start = vehicle_transform(carla, road, ego_box, 0.0, 0.0, road.yaw_deg)
        ego.set_transform(ego_start)
        camera = spawn_camera(carla, world, ego, ego_box, ego_start, road, view)
        actors.append(camera)
        camera.listen(cameras.put)

        # Let the render pipeline initialize and keep the warm-up frame IDs outside the capture.
        for _ in range(5):
            world.tick()
            save_images()

        for frame, (station, speed_mps) in enumerate(longitudinal_samples(road)):
            time_s = frame / FPS
            left = target_lateral(scenario, frame, road)
            lateral_delta = target_lateral(scenario, frame + 0.5, road) - target_lateral(scenario, frame - 0.5, road)
            yaw_delta = math.degrees(math.atan2(lateral_delta * FPS, speed_mps))
            ego_transform = vehicle_transform(carla, road, ego_box, station, 0.0, road.yaw_deg)
            target_transform = vehicle_transform(carla, road, target_box, station + scenario.distance_m,
                                                 left, road.yaw_deg - yaw_delta)
            if pose_client is None:
                ego.set_transform(ego_transform)
                target.set_transform(target_transform)
            else:
                # Apply both poses before ticking so the camera sees them in the same frame.
                updates = pose_client.apply_batch_sync([
                    carla.command.ApplyTransform(ego.id, ego_transform),
                    carla.command.ApplyTransform(target.id, target_transform),
                ], False)
                errors = [update.error for update in updates if update.has_error()]
                if errors:
                    raise RuntimeError(f"Could not apply CARLA actor poses: {errors}")
            world_frame = world.tick()
            snapshot = world.get_snapshot()
            if snapshot.frame != world_frame:
                raise RuntimeError("Another client is advancing the synchronous CARLA world.")
            ego_pose = snapshot.find(ego.id).get_transform()
            target_pose = snapshot.find(target.id).get_transform()
            ego_center = vehicle_center(carla, ego_pose, ego_box)
            target_center = vehicle_center(carla, target_pose, target_box)
            ego_x, ego_y = road.coordinates(ego_center.x, ego_center.y)
            target_x, target_y = road.coordinates(target_center.x, target_center.y)
            x_relative, y_relative = target_x - ego_x, target_y - ego_y
            if pose_client is not None and (
                abs(ego_x - station) > 0.01 or abs(ego_y) > 0.01
                or abs(x_relative - scenario.distance_m) > 0.01 or abs(y_relative - left) > 0.01
            ):
                raise RuntimeError(f"CARLA did not synchronize actor poses in {scenario.name}, frame {frame}.")
            inside = -boundary <= y_relative <= boundary
            yaw_difference = math.radians(heading_difference(target_pose.rotation.yaw, ego_pose.rotation.yaw))
            half_body_width = (target_box.extent.y * abs(math.cos(yaw_difference))
                               + target_box.extent.x * abs(math.sin(yaw_difference)))
            touches = y_relative - half_body_width <= boundary and y_relative + half_body_width >= -boundary
            timestamp = snapshot.timestamp.elapsed_seconds
            if first_timestamp is None:
                first_timestamp = timestamp
            truth.append({
                "case": scenario.name, "source_frame": frame, "timestamp_s": time_s,
                "image_file": f"rgb/{frame:06d}.png", "carla_frame": world_frame,
                "target_forward_m": round(x_relative, 6), "target_left_m": round(y_relative, 6),
                "target_x1": "", "target_y1": "", "target_x2": "", "target_y2": "",
                "ego_lane_left_m": boundary, "ego_lane_right_m": -boundary,
                "center_inside": int(inside), "center_crossing": int(inside and not previously_inside),
                "body_touches_ego": int(touches), "retreat_done": int(previously_touching and not touches),
                "ego_carla_x_m": ego_center.x, "ego_carla_y_m": ego_center.y, "ego_carla_z_m": ego_center.z,
                "ego_carla_yaw_deg": ego_pose.rotation.yaw,
                "target_carla_x_m": target_center.x, "target_carla_y_m": target_center.y,
                "target_carla_z_m": target_center.z, "target_carla_yaw_deg": target_pose.rotation.yaw,
            })
            poses.append({"frame": frame, "x_m": ego_x, "y_m": ego_y,
                          "yaw_rad": math.radians(heading_difference(road.yaw_deg, ego_pose.rotation.yaw)),
                          "speed_mps": speed_mps, "sensor_time_s": timestamp - first_timestamp, "segment_id": 0})
            previously_inside, previously_touching = inside, touches
            measured[world_frame] = frame, ego_pose, target_pose, timestamp
            save_images()

        # GPU cameras can lag simulation snapshots by several ticks.
        for _ in range(16):
            if len(saved) == FRAME_COUNT:
                break
            world.tick()
            save_images()
        if len(saved) != FRAME_COUNT:
            raise RuntimeError(f"Missing CARLA RGB frames: {sorted(set(range(FRAME_COUNT)) - saved)}")
    finally:
        if camera is not None:
            camera.stop()
        for actor in reversed(actors):
            actor.destroy()

    crosses = [row for row in truth if row["center_crossing"]]
    touches = [row["source_frame"] for row in truth if row["body_touches_ego"]]
    retreats = [row["source_frame"] for row in truth if row["retreat_done"]]
    first_cross = crosses[0] if crosses else None
    if scenario.hold:
        if len(crosses) != 1 or first_cross["source_frame"] != FIRST_CROSSING_FRAME or not truth[-1]["center_inside"]:
            raise RuntimeError(f"{scenario.name}: measured trajectory did not cross and stay in the ego lane.")
        if abs(first_cross["target_forward_m"] - scenario.distance_m) > 0.02:
            raise RuntimeError(f"{scenario.name}: incorrect center-to-center crossing distance.")
    elif crosses or len(retreats) != 1 or not touches or not 0 < retreats[0] - touches[0] < FPS:
        raise RuntimeError(f"{scenario.name}: expected brief body overlap and no center crossing: {touches}, {retreats}.")

    write_csv(output / "ground_truth.csv", truth)
    write_csv(output / "ego_poses.csv", poses)
    edges = (-3 * boundary, -boundary, boundary, 3 * boundary)
    with (output / "lanes.txt").open("w", encoding="ascii") as handle:
        for idx in range(FRAME_COUNT):
            handle.writelines(f"{idx} {lane_id} {edge:.6f} 0 0 0 1 1 01\n" for lane_id, edge in enumerate(edges))
    (output / "ground_planes.txt").write_text("".join(f"{idx} 0 0 1 0\n" for idx in range(FRAME_COUNT)), encoding="ascii")
    (output / "ipm_calibration.json").write_text(json.dumps(calibration_data, indent=2) + "\n", encoding="utf-8")
    summary = {
        "case": scenario.name, "fps": FPS, "frame_count": FRAME_COUNT, "distance_threshold_m": THRESHOLD_M,
        "target_nominal_center_to_center_m": scenario.distance_m, "center_crossing_frame": first_cross and first_cross["source_frame"],
        "center_crossing_forward_m": first_cross and first_cross["target_forward_m"],
        "body_touch_frame": touches[0] if touches else None, "retreat_frame": retreats[0] if retreats else None,
        "body_touch_duration_s": (retreats[0] - touches[0]) / FPS if retreats else None,
        "final_target_center_inside": bool(truth[-1]["center_inside"]),
        "ground_truth_near_entry": first_cross is not None and first_cross["target_forward_m"] <= THRESHOLD_M,
        "road": road.__dict__, "ego_blueprint": ego_type, "target_blueprint": target_type,
        "actor_motion": "Deterministic trajectories with vehicle dynamics disabled; synchronized actual actor transforms are recorded.",
        "lane_input": "Known map geometry in the ego coordinate system; independent of target trajectories.",
    }
    if road.source == STOCK_CUTIN_SOURCE:
        summary["ego_longitudinal_speed_profile"] = [
            {"time_s": time, "speed_mps": speed} for time, speed in STOCK_CUTIN_SPEEDS
        ]
    if requested_type is not None:
        summary["requested_target_blueprint"] = requested_type
    if overhead:
        summary["capture_view"] = "overhead"
    (output / "scenario.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--map", default="Town04")
    parser.add_argument("--road-mode", choices=("auto", "stock", "opendrive", "stock-cutin"), default="auto",
                        help="Use stock-cutin for the verified short Town04 corridor.")
    parser.add_argument("--case", choices=tuple(scenario.name for scenario in SCENARIOS),
                        help="Capture just this case. The default captures all three cases.")
    parser.add_argument("--far-vehicle", help="Preferred CARLA blueprint for the 35 m target only.")
    parser.add_argument("--overhead", action="store_true", help="Capture a native straight-down CARLA RGB view.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new directory.")
    try:
        import carla
    except ImportError:
        parser.exit(1, "The CARLA Python API matching the running 0.9 server is required.\n")

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    client = carla.Client(args.host, args.port)
    client.set_timeout(args.timeout)
    if client.get_client_version() != client.get_server_version():
        raise RuntimeError(f"CARLA client {client.get_client_version()} and server {client.get_server_version()} differ.")
    world, road = prepare_world(carla, client, args.map, args.road_mode)
    print(f"Using {road.source} road {road.road_id}, lane {road.lane_id}, map {road.map_name}", flush=True)
    original_settings, original_weather = world.get_settings(), world.get_weather()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 1 / FPS
    settings.no_rendering_mode = False
    settings.substepping = True
    settings.max_substep_delta_time = 0.01
    settings.max_substeps = 10
    world.apply_settings(settings)
    try:
        world.set_weather(carla.WeatherParameters.ClearNoon)
        with TemporaryDirectory(prefix=".carla-capture-", dir=output.parent) as directory:
            staging = Path(directory) / "capture"
            cases = []
            for scenario in SCENARIOS:
                if args.case is not None and scenario.name != args.case:
                    continue
                print(f"Capturing {scenario.name}", flush=True)
                cases.append(capture_case(carla, world, road, scenario, staging / scenario.name,
                                          far_vehicle=args.far_vehicle, overhead=args.overhead,
                                          pose_client=client if args.overhead else None))
            (staging / "summary.json").write_text(json.dumps({"cases": cases}, indent=2) + "\n", encoding="utf-8")
            staging.rename(output)
    finally:
        world.set_weather(original_weather)
        world.apply_settings(original_settings)
    print(f"Saved CARLA capture to {output}", flush=True)


if __name__ == "__main__":
    main()
