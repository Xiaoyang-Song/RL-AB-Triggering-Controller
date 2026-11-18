#!/usr/bin/env python


from __future__ import print_function

import argparse
import collections
import datetime
import glob
import logging
import math
import os
import time
import numpy.random as random
import re
import sys
import weakref
import threading
import queue
import cv2
import csv


try:
    import numpy as np
except ImportError:
    raise RuntimeError(
        'cannot import numpy, make sure numpy package is installed')

# ==============================================================================
# -- Find CARLA module ---------------------------------------------------------
# ==============================================================================
try:
    sys.path.insert(0, glob.glob('C:/Users/asmaalm/Downloads/CARLA_0.9.15/WindowsNoEditor/PythonAPI/carla/dist/carla-*%d.%d-%s.egg' % (
        sys.version_info.major,
        sys.version_info.minor,
        'win-amd64' if os.name == 'nt' else 'linux-x86_64'))[0])
except IndexError:
    pass

# ==============================================================================
# -- Add PythonAPI for release mode --------------------------------------------
# ==============================================================================
try:
    sys.path.insert(1, 'C:/Users/asmaalm/Downloads/CARLA_0.9.15/WindowsNoEditor/PythonAPI/carla')
except IndexError:
    pass

import carla
from carla import ColorConverter as cc

from agents.navigation.basic_agent import BasicAgent  # pylint: disable=import-error
from agents.navigation.behavior_agent import BehaviorAgent  # pylint: disable=import-error



class ConstantVelocityAgent(BasicAgent):
    """
    ConstantVelocityAgent implements an agent that navigates the scene at a fixed velocity.
    This agent will fail if asked to perform turns that are impossible are the desired speed.
    This includes lane changes. When a collision is detected, the constant velocity will stop,
    wait for a bit, and then start again.
    """

    def __init__(self, vehicle, target_speed=20, opt_dict={}, map_inst=None, grp_inst=None):
        """
        Initialization the agent parameters, the local and the global planner.

            :param vehicle: actor to apply to agent logic onto
            :param target_speed: speed (in Km/h) at which the vehicle will move
            :param opt_dict: dictionary in case some of its parameters want to be changed.
                This also applies to parameters related to the LocalPlanner.
            :param map_inst: carla.Map instance to avoid the expensive call of getting it.
            :param grp_inst: GlobalRoutePlanner instance to avoid the expensive call of getting it.
        """
        super().__init__(vehicle, target_speed, opt_dict=opt_dict, map_inst=map_inst, grp_inst=grp_inst)

        self._use_basic_behavior = False  # Whether or not to use the BasicAgent behavior when the constant velocity is down
        self._target_speed = target_speed / 3.6  # [m/s]
        self._current_speed = vehicle.get_velocity().length()  # [m/s]
        self._constant_velocity_stop_time = None
        self._collision_sensor = None

        self._restart_time = float('inf')  # Time after collision before the constant velocity behavior starts again

        if 'restart_time' in opt_dict:
            self._restart_time = opt_dict['restart_time']
        if 'use_basic_behavior' in opt_dict:
            self._use_basic_behavior = opt_dict['use_basic_behavior']

        self.is_constant_velocity_active = True
        #self._set_collision_sensor()
        self._set_constant_velocity(self._target_speed)

    def set_target_speed(self, speed):
        """Changes the target speed of the agent [km/h]"""
        self._target_speed = speed / 3.6
        self._local_planner.set_speed(speed)

    def stop_constant_velocity(self):
        """Stops the constant velocity behavior"""
        self.is_constant_velocity_active = False
        self._vehicle.disable_constant_velocity()
        self._constant_velocity_stop_time = self._world.get_snapshot().timestamp.elapsed_seconds

    def restart_constant_velocity(self):
        """Public method to restart the constant velocity"""
        self.is_constant_velocity_active = True
        self._set_constant_velocity(self._target_speed)

    def _set_constant_velocity(self, speed):
        """Forces the agent to drive at the specified speed"""
        self._vehicle.enable_constant_velocity(carla.Vector3D(speed, 0, 0))

    def run_step(self):
        control = self._local_planner.run_step()
        self._set_constant_velocity(self._target_speed)

        return control


# ==============================================================================
# -- Global functions ----------------------------------------------------------
# ==============================================================================

speed_list = []

GLOBAL_BRAKE = False

def find_weather_presets():
    """Method to find weather presets"""
    rgx = re.compile('.+?(?:(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|$)')
    def name(x): return ' '.join(m.group(0) for m in rgx.finditer(x))
    presets = [x for x in dir(carla.WeatherParameters) if re.match('[A-Z].+', x)]
    return [(getattr(carla.WeatherParameters, x), name(x)) for x in presets]


def get_actor_display_name(actor, truncate=250):
    """Method to get actor display name"""
    name = ' '.join(actor.type_id.replace('_', '.').title().split('.')[1:])
    return (name[:truncate - 1] + u'\u2026') if len(name) > truncate else name



# ==============================================================================
# -- World ---------------------------------------------------------------
# ==============================================================================

class World(object):
    """ Class representing the surrounding environment """

    def __init__(self, carla_world, args):
        """Constructor method"""
        self._args = args
        self.world = carla_world
        try:
            self.map = self.world.get_map()
        except RuntimeError as error:
            print('RuntimeError: {}'.format(error))
            print('  The server could not send the OpenDRIVE (.xodr) file:')
            print('  Make sure it exists, has the same name of your town, and is correct.')
            sys.exit(1)
        # self.hud = hud
        self.player = None
        self.collision_sensor = None
        self.lane_invasion_sensor = None
        self.gnss_sensor = None
        self.camera_manager = None
        self._weather_presets = find_weather_presets()
        self._weather_index = 0
        self.restart(args)
        # self.world.on_tick(hud.on_world_tick)
        self.recording_enabled = False
        self.recording_start = 0

    def restart(self, args):
        """Restart the world"""
        # Keep same camera config if the camera manager exists.

        vehicle_bp = self.world.get_blueprint_library().find('vehicle.nissan.patrol_2021')

        vehicle_bp.set_attribute('role_name', 'hero')
        if vehicle_bp.has_attribute('color'):
            vehicle_bp.set_attribute('color', '255,255,255')

        # Spawn the player.
        if self.player is not None:
            spawn_point = self.player.get_transform()
            spawn_point.location.z = 0.1
            spawn_point.rotation.roll = 0.0
            spawn_point.rotation.pitch = 0.0
            self.destroy()
            self.player = self.world.try_spawn_actor(vehicle_bp, spawn_point)
            self.modify_vehicle_physics(self.player)
        attempts = 0
        while self.player is None:

            # spawn_points = self.map.get_spawn_points()
            # spawn_point = random.choice(spawn_points) if spawn_points else carla.Transform()

            vehicle_spawn_point = carla.Transform()
            vehicle_spawn_point.location.x = args.ego_location_x
            vehicle_spawn_point.location.y = args.ego_location_y
            vehicle_spawn_point.location.z = 0.1
            vehicle_spawn_point.rotation.yaw = args.ego_rotation_yaw

            self.player = self.world.try_spawn_actor(vehicle_bp, vehicle_spawn_point)
            self.modify_vehicle_physics(self.player)
            attempts += 1
            if self.player is None and attempts >= 50:
                raise RuntimeError(f"ego spawn blocked at ({args.ego_location_x},{args.ego_location_y})")
        

    def next_weather(self, reverse=False):
        """Get next weather setting"""
        self._weather_index += -1 if reverse else 1
        self._weather_index %= len(self._weather_presets)
        preset = self._weather_presets[self._weather_index]
        self.hud.notification('Weather: %s' % preset[1])
        self.player.get_world().set_weather(preset[0])

    def modify_vehicle_physics(self, actor):
        print("modify_vehicle_physics")
        #If actor is not a vehicle, we cannot use the physics control
        try:
            physics_control = actor.get_physics_control()
            physics_control.use_sweep_wheel_collision = True
            actor.apply_physics_control(physics_control)


        except Exception:
            pass

    def tick(self, clock):
        """Method for every tick"""
        self.hud.tick(self, clock)

    def render(self, display):
        """Render world"""
        self.camera_manager.render(display)
        self.hud.render(display)

    def destroy_sensors(self):
        """Destroy sensors"""
        self.camera_manager.sensor.destroy()
        self.camera_manager.sensor = None
        self.camera_manager.index = None

    def destroy(self):
        """Destroys all actors"""
        actors = [
            self.player]
        for actor in actors:
            if actor is not None:
                actor.destroy()


# ==============================================================================
# -- ClientSideBoundingBoxes ---------------------------------------------------
# ==============================================================================

#######################
#This part was adapted from Gear project
CONNECTIONS = [
	[1, 2], 
	[2, 4], 
	[4, 3], 
	[1, 3],
	[5, 6], 
	[6, 8], 
	[8, 7], 
	[7, 5], 
	[1, 5], 
	[2, 6], 
	[3, 7], 
	[4, 8]
]

def is_point_in_front(point):
    return point[2] > 0.5 and point[2] < 100


def is_point_in_image(point, image_size):
    image_h, image_w = image_size
    return point[0] >= 0 and point[0] < image_w and point[1] >= 0 and point[1] < image_h

def is_point_occluded(point, depth_map):
    neighbors = [[1, 1], [1, 0], [1, -1], [0, -1], [-1, -1], [-1, 0], [-1, 1], [0, 1], [0, 0]]
    occluded = []
    
    point_dist = point[-1]
    for n in neighbors:
        point_n = (point[:2] + np.array(n)).astype(int)
        occluded.append(False)
        if is_point_in_image(point_n, depth_map.shape[:2]) and point_dist > depth_map[point_n[1], point_n[0]]:
            occluded[-1] = True
    
    # print(occluded)
    return sum(occluded) > 4

def is_bbox_small(vertices, min_area=10):
    w, h = np.amax(vertices[:, 0]) - np.amin(vertices[:, 0]), np.amax(vertices[:, 1]) - np.amin(vertices[:, 1])
    return w * h < min_area

##########

#FROM CARLA
class ClientSideBoundingBoxes(object):
    """
    This is a module responsible for creating 3D bounding boxes and drawing them
    client-side on pygame surface.
    """

    @staticmethod
    def get_bounding_boxes(vehicles, camera):
        """
        Creates 3D bounding boxes based on carla vehicle list and camera.
        """

        bounding_boxes = [ClientSideBoundingBoxes.get_bounding_box(vehicles, camera)]
        # filter objects behind camera
        # bounding_boxes = [bb for bb in bounding_boxes if all(bb[:, 2] > 0)]
        bounding_boxes = [bb for bb in bounding_boxes if bb[:, 2].max() > 0]
        return bounding_boxes



    @staticmethod
    def get_bounding_box(vehicle, camera):
        """
        Returns 3D bounding box for a vehicle based on camera view.
        """

        bb_cords = ClientSideBoundingBoxes._create_bb_points(vehicle)
        cords_x_y_z = ClientSideBoundingBoxes._vehicle_to_sensor(bb_cords, vehicle, camera)[:3, :]
        cords_y_minus_z_x = np.concatenate([cords_x_y_z[1, :], -cords_x_y_z[2, :], cords_x_y_z[0, :]])
        bbox = np.transpose(np.dot(camera.calibration, cords_y_minus_z_x))
        camera_bbox = np.concatenate([bbox[:, 0] / bbox[:, 2], bbox[:, 1] / bbox[:, 2], bbox[:, 2]], axis=1)
        return camera_bbox

    @staticmethod
    def _create_bb_points(vehicle):
        """
        Returns 3D bounding box for a vehicle.
        """

        cords = np.zeros((8, 4))
        extent = vehicle.bounding_box.extent
        cords[0, :] = np.array([extent.x, extent.y, -extent.z, 1])
        cords[1, :] = np.array([-extent.x, extent.y, -extent.z, 1])
        cords[2, :] = np.array([-extent.x, -extent.y, -extent.z, 1])
        cords[3, :] = np.array([extent.x, -extent.y, -extent.z, 1])
        cords[4, :] = np.array([extent.x, extent.y, extent.z, 1])
        cords[5, :] = np.array([-extent.x, extent.y, extent.z, 1])
        cords[6, :] = np.array([-extent.x, -extent.y, extent.z, 1])
        cords[7, :] = np.array([extent.x, -extent.y, extent.z, 1])
        return cords

    @staticmethod
    def _vehicle_to_sensor(cords, vehicle, sensor):
        """
        Transforms coordinates of a vehicle bounding box to sensor.
        """

        world_cord = ClientSideBoundingBoxes._vehicle_to_world(cords, vehicle)
        sensor_cord = ClientSideBoundingBoxes._world_to_sensor(world_cord, sensor)
        return sensor_cord

    @staticmethod
    def _vehicle_to_world(cords, vehicle):
        """
        Transforms coordinates of a vehicle bounding box to world.
        """

        bb_transform = carla.Transform(vehicle.bounding_box.location)
        bb_vehicle_matrix = ClientSideBoundingBoxes.get_matrix(bb_transform)
        vehicle_world_matrix = ClientSideBoundingBoxes.get_matrix(vehicle.get_transform())
        bb_world_matrix = np.dot(vehicle_world_matrix, bb_vehicle_matrix)
        world_cords = np.dot(bb_world_matrix, np.transpose(cords))
        return world_cords

    @staticmethod
    def _world_to_sensor(cords, sensor):
        """
        Transforms world coordinates to sensor.
        """

        sensor_world_matrix = ClientSideBoundingBoxes.get_matrix(sensor.get_transform())
        world_sensor_matrix = np.linalg.inv(sensor_world_matrix)
        sensor_cords = np.dot(world_sensor_matrix, cords)
        return sensor_cords

    @staticmethod
    def get_matrix(transform):
        """
        Creates matrix from carla transform.
        """

        rotation = transform.rotation
        location = transform.location
        c_y = np.cos(np.radians(rotation.yaw))
        s_y = np.sin(np.radians(rotation.yaw))
        c_r = np.cos(np.radians(rotation.roll))
        s_r = np.sin(np.radians(rotation.roll))
        c_p = np.cos(np.radians(rotation.pitch))
        s_p = np.sin(np.radians(rotation.pitch))
        matrix = np.matrix(np.identity(4))
        matrix[0, 3] = location.x
        matrix[1, 3] = location.y
        matrix[2, 3] = location.z
        matrix[0, 0] = c_p * c_y
        matrix[0, 1] = c_y * s_p * s_r - s_y * c_r
        matrix[0, 2] = -c_y * s_p * c_r - s_y * s_r
        matrix[1, 0] = s_y * c_p
        matrix[1, 1] = s_y * s_p * s_r + c_y * c_r
        matrix[1, 2] = -s_y * s_p * c_r + c_y * s_r
        matrix[2, 0] = s_p
        matrix[2, 1] = -c_p * s_r
        matrix[2, 2] = c_p * c_r
        return matrix
    


# ==============================================================================
# -- Measurment --------------------------------------------------------
# ==============================================================================


class measurments:
    def __init__(self, ego, walker, cm):
        self.ego = ego
        self.walker = walker
        self.cm = cm
        self.measurments_path = os.path.join(self.cm.root_dir, self.cm.new_subfolder_name, "measurments")
        self.collision_time = None
        self.hit_frame = None  
        self.collision_list = []
        self.measurements_list = []
        
        if not os.path.exists(self.measurments_path):
            os.mkdir(self.measurments_path)

    def collision_callback(self, sensor_data): 
        print("BAM!")
        if self.collision_time == None:
            self.collision_time = time.time()
        if self.hit_frame is None:  
            self.hit_frame = self.cm.get_frame_number()
        impulse = sensor_data.normal_impulse
        intensity = math.sqrt(impulse.x**2 + impulse.y**2 + impulse.z**2)

        ev = self.ego.get_velocity()
        v_impact_ms = math.sqrt(ev.x**2 + ev.y**2 + ev.z**2)
        el = self.ego.get_location()

        self.collision_list.append({'frame': self.cm.get_frame_number(),
                                    'intensity': intensity,
                                    'v_impact_ms': v_impact_ms,
                                    'v_impact_kmh': round(v_impact_ms*3.6, 3),
                                    'impact_x': el.x,
                                    'impact_y': el.y})

    def add_measurements(self, final_ev, distance, gap_eff, walker_vel_ms, ego_vel_ms,
                         ttc_live, ttc_at_trigger, ttc_threshold, sim_time, sim_time_ms, walker_status):
        wt = self.walker.get_transform()
        et = self.ego.get_transform()
        wlocation = wt.location
        elocation = et.location

        data = {
                "frame": self.cm.get_frame_number(),
                "sim_time": sim_time,
                "sim_time_ms": sim_time_ms,
                "ped_height": self.walker.bounding_box.extent.z*2,
                "walker": str(self.walker.type_id),
                "ego": str(self.ego.type_id),
                "e_veloc": final_ev,
                "distance": distance,
                "gap_eff": gap_eff,
                "walker_vel_ms": walker_vel_ms,
                "ego_vel_ms": ego_vel_ms,
                "ttc_ms": ttc_live,
                "ttc_at_trigger": ttc_at_trigger,
                "ttc_threshold": ttc_threshold,
                "walker_status": walker_status,
                "w_location_x": wlocation.x,
                "w_location_y": wlocation.y,
                "w_location_z": wlocation.z,
                "e_location_x": elocation.x,
                "e_location_y": elocation.y,
                "e_location_z": elocation.z,
                "w_rotation_pitch": wt.rotation.pitch,
                "w_rotation_yaw": wt.rotation.yaw,
                "w_rotation_roll": wt.rotation.roll,
                "e_rotation_pitch": et.rotation.pitch,
                "e_rotation_yaw": et.rotation.yaw,
                "e_rotation_roll": et.rotation.roll,
        }

        self.measurements_list.append(data)

    def save_to_file(self, verbose=True):
        if len(self.collision_list) > 0:
            with open(f'{self.measurments_path}/collision.csv', 'w', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=self.collision_list[0].keys())
                writer.writeheader()
                writer.writerows(self.collision_list)
        elif verbose:
            print('No Collision Data')

        if len(self.measurements_list) > 0:
            field_names = list(self.measurements_list[0].keys())
            with open(f'{self.measurments_path}/measurements.csv', 'w', newline='') as csvfile:
                csv_writer = csv.DictWriter(csvfile, fieldnames=field_names, restval="")
                csv_writer.writeheader()
                csv_writer.writerows(self.measurements_list)

        elif verbose:
            print('No Measurements Data')

        # with open(f'{measurments_path}/frame_{str(frame)}_measurements.csv', 'w') as csvfile:
        #     writer = csv.DictWriter(csvfile, fieldnames=data.keys())

        #     writer.writeheader()
            
        #     writer.writerow(data)

            

def is_pedestrian_in_the_picture(projected_points, img_width, img_height, depth_img, cam, visibility_threshold=0.5):
    depth_np = np.float32(np.frombuffer(depth_img.raw_data, dtype=np.uint8).reshape(img_height, img_width, 4)[:, :, :-1])
    depth_norm = 1000 * (depth_np[:, :, 2] + depth_np[:, :, 1] * 256 + depth_np[:, :, 0] * 256 * 256) / (256 * 256 * 256 - 1)
    
    midpoints = [(projected_points[conn[0] - 1, :] + projected_points[conn[1] - 1, :]) / 2 for conn in CONNECTIONS]
    
    visible_midpoints = [
        is_point_in_front(mid) 
        and is_point_in_image(mid, depth_norm.shape[:2]) 
        and not is_point_occluded(mid, depth_norm)
        for mid in midpoints
    ]
    
    visible_ratio = sum(visible_midpoints) / len(midpoints)
    
    print("visible_ratio ", visible_ratio, " cam ", cam)
    ok = visible_ratio >= visibility_threshold and not is_bbox_small(projected_points)

    return  ok, visible_ratio

# ==============================================================================
# -- Trigger Information --------------------------------------------------------
# ==============================================================================

class Trigger_Infromation:
    def __init__(self,  cm):
        self.cm = cm
        self.trigger_path = os.path.join(self.cm.root_dir, self.cm.new_subfolder_name, "trigger_info")
        self.current_trigger = {}
        self.trigger_info_list = []
        if not os.path.exists(self.trigger_path):
            os.mkdir(self.trigger_path)


    def add_trigger_info(self): 
        self.trigger_info_list.append(self.current_trigger.copy())
        self.current_trigger.clear()

    def save_to_file(self, verbose=True):
        if len(self.trigger_info_list) > 0:
            field_names = list(self.trigger_info_list[0].keys())
            with open(f'{self.trigger_path}/trigger_info.csv', 'w', newline='') as csvfile:
                csv_writer = csv.DictWriter(csvfile, fieldnames=field_names)
                csv_writer.writeheader()
                csv_writer.writerows(self.trigger_info_list)

        elif verbose:
            print('No Trigger Data')


# ==============================================================================
# -- IMG BUFFER --------------------------------------------------------
# ==============================================================================
def get_latest_image_name(folder_path):
    files = os.listdir(folder_path)
    image_files = [file for file in files if re.search(r'\.png$', file, re.IGNORECASE)]

    if not image_files:
        return 0

    sorted_images = sorted(image_files, key=lambda x: int(re.findall(r'\d+', x)[0]), reverse=True)

    latest_image = sorted_images[0]

    return int(latest_image[:-4])+1


class ImgBuffer:
    def __init__(self, file_name, size,rows, cols, depth, camera_id):
        self.file_name = file_name
        self.file_buffer_name = file_name+'/' + camera_id 
        self.size = size
        self.sensor_name = camera_id
        self.img_buffer = np.empty(shape=(size, rows, cols, depth),dtype=np.uint8)
        self.img_buffer_count = 0

    def to_bgra_array(self,image):
        array = np.frombuffer(image.raw_data, dtype=np.uint8)
        array = np.reshape(array, (image.height, image.width, 4))
        return array


    def to_rgb_array(self,image):
        array = self.to_bgra_array(image)
        # Convert BGRA to RGB.
        array = array[:, :, :3]
        array = array[:, :, ::-1]
        return array

    def is_full(self):
        return self.img_buffer_count == self.size

    def save_as_files(self):

        last_file_name = get_latest_image_name(self.file_name)
        print(f'last_file_name {last_file_name}')
        
        for i in range(self.img_buffer_count):
            image = self.img_buffer[i]

            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            i = i+ last_file_name
            
            cv2.imwrite(f'{self.file_name}/{i}.png', image)
    
    def reset(self):
        self.img_buffer = np.empty_like(self.img_buffer)
        self.img_buffer_count = 0
    

    def save_to_buffer(self):
        save_name = self.file_buffer_name  + '.npy'
        
        folder = os.path.dirname(save_name)
        if not os.path.isdir(folder):
            os.makedirs(folder)

        np.save(save_name, self.img_buffer[:self.img_buffer_count + 1])


    def add_image(self, img):
        if self.is_full():
            # self.save_to_buffer()
            self.save_as_files()
            self.reset()
            self.add_image(img)
        else:
            raw_image = np.frombuffer(img.raw_data, dtype=np.uint8)
            raw_image = raw_image.reshape(
                            self.img_buffer.shape[1], self.img_buffer.shape[2], -1)

            self.img_buffer[self.img_buffer_count] = self.to_rgb_array(img)
            self.img_buffer_count += 1

# ==============================================================================
# -- CameraManager -------------------------------------------------------------
# ==============================================================================

VIEW_WIDTH = 800
VIEW_HEIGHT = 400
VIEW_FOV = 90

BB_COLOR = (248, 64, 24)


def retrieve_data(sensor_queue, frame, timeout=5):
    while True:
        try:
            data = sensor_queue.get(True,timeout)
        except queue.Empty:
            return None
        if data.frame == frame:
            return data


class camera_util_manager:
    def __init__(self,root_dir):
        self.frame_number = 0
        self.root_dir = root_dir

        if not os.path.exists(self.root_dir):
            os.mkdir(self.root_dir)

        self.create_subfolder()
        self.cam1 = os.path.join(self.new_subfolder_path, "cam1")

        if not os.path.exists(self.cam1):
            os.mkdir(self.cam1)
        
        self.cam2 = os.path.join(self.new_subfolder_path, "cam2")

        if not os.path.exists(self.cam2):
            os.mkdir(self.cam2)
        

        self.cam4 = os.path.join(self.new_subfolder_path, "cam4")

        if not os.path.exists(self.cam4):
            os.mkdir(self.cam4)
    
    def get_frame_number(self):
        return self.frame_number

    def increase_frame_number(self):
        self.frame_number+=1
    
    def create_subfolder(self):
        items = os.listdir(self.root_dir)
        subfolders = [item for item in items if os.path.isdir(os.path.join(self.root_dir, item))]
        numeric_subfolders = [int(folder) for folder in subfolders if folder.isdigit()]

        if not numeric_subfolders:
            self.new_subfolder_name = "1"
        else:
            self.new_subfolder_name = str(max(numeric_subfolders) + 1)
        
        self.new_subfolder_path = os.path.join(self.root_dir, self.new_subfolder_name)

        os.makedirs(self.new_subfolder_path)
        print(f"Created new subfolder: {self.new_subfolder_path}")


    



# ==============================================================================
# -- Game Loop ---------------------------------------------------------
# ==============================================================================



def game_loop(args):
    global speed_list, GLOBAL_BRAKE
    """
    Main loop of the simulation. It handles updating all the HUD information,
    ticking the agent and, if needed, the world.
    """

    world = None


    try:


        if args.seed:
            random.seed(args.seed)

        client = carla.Client(args.host, args.port)
        client.set_timeout(60.0)

        
        sim_world = client.get_world() 

        settings_original = sim_world.get_settings()
        settings = sim_world.get_settings()
        settings.synchronous_mode = True
        settings.substepping = True

        settings.max_substep_delta_time = 0.001
        settings.max_substeps = 16


        fixed_delta_seconds = 1.0 / 1000
        # fixed_delta_seconds = 0.0016

        settings.fixed_delta_seconds = fixed_delta_seconds

        sim_world.apply_settings(settings) 

        client.reload_world(False)

        traffic_manager = client.get_trafficmanager()
        traffic_manager.set_synchronous_mode(True)


        world = World(client.get_world(), args)
        

        idx = 0
        nonvehicles_list = []
        q_list = []
        

        # ---
        # Pedestrian Spawn Point
        # ---
        # 1 - Getting the SpawnPoint for the Pedestrian


        bus_spawn_point = carla.Transform()
        bus_spawn_point.location = carla.Location(x=args.actor_location_x, y=args.actor_location_y, z=0.1)
        # Pedestrian Velocity and direction
        direction = carla.Vector3D(x=0.0, y=-1.0, z=0.0)
        pedestrian_velocity = args.velocitww
        # Setting pedestrian BluePrint


        pedestrian_gender = "walker.pedestrian.0004" if  args.gender=="male" else "walker.pedestrian.0001"
        print(world.world.get_blueprint_library().filter(pedestrian_gender))
        walker_bp =  world.world.get_blueprint_library().filter(pedestrian_gender)[0]

        if walker_bp.has_attribute('is_invincible'):
            walker_bp.set_attribute('is_invincible', 'false') 


        vehicle_bus_bp = world.world.get_blueprint_library().find('vehicle.carlamotors.carlacola')

        world.world.tick()


        agent = ConstantVelocityAgent(world.player, args.velocityv)
        agent.set_target_speed(args.velocityv)
        agent.follow_speed_limits(False)
        agent.ignore_traffic_lights(True)
        agent.ignore_stop_signs(True)
        agent.ignore_vehicles(True)
    



        traffic_manager.ignore_walkers_percentage(world.player, 100)
        traffic_manager.auto_lane_change(world.player, False)     


        world.world.tick()
        
        wpnt = world.map.get_waypoint(world.player.get_location())
        
        tt = ((wpnt.next(args.actor_distance))[0]).transform 
        # tt.location.z = 1.0-> calculate it dynamiclly to avoid crash
        tt.location.y = 12
        # tt.location.y = args.ego_location_y + args.ped_distance
        tt.rotation.yaw = args.pedestrian_rotation_yaw

        #ped loction z is calculated now using more accurate method. 
        g = world.world.ground_projection(carla.Location(tt.location.x, tt.location.y, 5.0), 20.0)
        ground_z = g.location.z if g else 0.0
        if g is None:
            print("WARNING: CARLA ground_projection failed. Back to ground_z = 0")
        tt.location.z = ground_z + 1.5 # 1.5 is extra safety space

        # 2 - Spawning the Walker
        walker_1 = world.world.spawn_actor(walker_bp, tt)
        # 3 - Adding the Walker to the actors list
        nonvehicles_list.append(walker_1)
        half_h = walker_1.bounding_box.extent.z
        tt.location.z = ground_z + half_h + 0.20
        walker_1.set_transform(tt)

        vehicle_bus_bp = world.world.get_blueprint_library().find('vehicle.carlamotors.carlacola')


        bus_spawn_point = carla.Transform()
        bus_spawn_point.location = carla.Location(x=tt.location.x, y=tt.location.y, z=0.5)

        bus_spawn_point.location.y = 11
        # bus_spawn_point.location.y -= 1
        bus_spawn_point.location.x -= args.bus_offset

        vehicle_bus = world.world.spawn_actor(vehicle_bus_bp, bus_spawn_point)
        nonvehicles_list.append(vehicle_bus)

        world.player.disable_constant_velocity()
        world.player.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
        world.player.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))
        calm = 0
        for k in range(800):
            world.world.tick()
            ok = (abs(walker_1.get_velocity().z) < 0.01 and
                  abs(vehicle_bus.get_velocity().z) < 0.01)
            calm = calm + 1 if ok else 0
            if k >= 100 and calm >= 50:
                break
        world.player.apply_control(carla.VehicleControl())
        

        KICK_SPEED = 3.0
        KICK_TICKS = 50
        kick_until_tick = KICK_TICKS if pedestrian_velocity < 2.9 else -1
        start_speed = KICK_SPEED if kick_until_tick > 0 else pedestrian_velocity
        walker_1.apply_control(carla.WalkerControl(direction, start_speed, False))
        walking = True

        walker_status = "pending"
        next_probe_tick = 500
        recovery_kicks = 0
        MAX_KICKS = 3
        physics_on = False
        hit_t_ms = None
        K_CONSEC = 3
        SAVE_EVERY = 20
        vis_streak_cam1 = 0
        vis_streak_cam4 = 0
        t_vis_ms = None
        WALKER_R   = walker_1.bounding_box.extent.y
        EGO_HALF_W = world.player.bounding_box.extent.y
        bb = world.player.bounding_box
        EGO_NOSE = bb.location.x + bb.extent.x

        spectator = world.world.get_spectator()
        transform = world.player.get_transform()
        spectator.set_transform(carla.Transform(transform.location + carla.Location(z=10),
        carla.Rotation(pitch=-90)))

        cm = camera_util_manager(args.dir)


        
        # CAMERAS

        tick_queue = queue.Queue()
        world.world.on_tick(tick_queue.put)
        q_list.append(tick_queue)
        tick_idx = idx
        idx = idx+1
        camera_bp = world.world.get_blueprint_library().find('sensor.camera.rgb')
        camera_bp.set_attribute('image_size_x', f'{VIEW_WIDTH}')
        camera_bp.set_attribute('image_size_y', f'{VIEW_HEIGHT}')
        camera_bp.set_attribute('fov', f'{VIEW_FOV}')

    
        calibration = np.identity(3)
        calibration[0, 2] = VIEW_WIDTH / 2.0
        calibration[1, 2] = VIEW_HEIGHT / 2.0
        calibration[0, 0] = calibration[1, 1] = VIEW_WIDTH / (2.0 * np.tan(VIEW_FOV * np.pi / 360.0))
        

        #camera 1
        camera1 = world.world.spawn_actor(camera_bp, carla.Transform( carla.Location(x=0.6, z=1.636),
        carla.Rotation()), attach_to=world.player)

        camera1.calibration = calibration

        camera1_idx = idx

        nonvehicles_list.append(camera1)
        camera1_queue = queue.Queue()


        camera1.listen(camera1_queue.put)
        q_list.append(camera1_queue)

        img_buffer_1 = ImgBuffer(f'{cm.cam1}', 1000, VIEW_HEIGHT, VIEW_WIDTH, 3, '1')
        idx = idx+1
        print('camera 1 ready')


        #camera 2
        camera2 = world.world.spawn_actor(camera_bp, carla.Transform( carla.Location(x = 1, z=10),
        carla.Rotation(pitch=-90)), attach_to=world.player)

        
        camera2.calibration = calibration

        nonvehicles_list.append(camera2)
        camera2_queue = queue.Queue()

        camera2_idx = idx


        camera2.listen(camera2_queue.put)
        q_list.append(camera2_queue)
        img_buffer_2 = ImgBuffer(f'{cm.cam2}', 1000, VIEW_HEIGHT, VIEW_WIDTH, 3, '2')
        idx = idx+1
        print('camera 2 ready')



        #camera 3 - depth
        camera_depth_bp = world.world.get_blueprint_library().find('sensor.camera.depth')
        camera_depth_bp.set_attribute('image_size_x', f'{VIEW_WIDTH}')
        camera_depth_bp.set_attribute('image_size_y', f'{VIEW_HEIGHT}')
        camera_depth_bp.set_attribute('fov', f'{VIEW_FOV}')

        camera3 = world.world.spawn_actor(camera_depth_bp, carla.Transform(carla.Location(x=0.6, z=1.636),
        carla.Rotation()), attach_to=world.player)
        


        nonvehicles_list.append(camera3)
        camera3_queue = queue.Queue()
        camera3.listen(camera3_queue.put)
        q_list.append(camera3_queue)
        camera3_idx = idx
        idx = idx+1
        print('camera 3 ready')


        #camera 4
        camera4 = world.world.spawn_actor(camera_bp, carla.Transform( carla.Location(x = 3, z=0.35),
        carla.Rotation()), attach_to=world.player)
        camera4.calibration = calibration

        nonvehicles_list.append(camera4)
        camera4_queue = queue.Queue()

        camera4_idx = idx

        camera4.listen(camera4_queue.put)
        q_list.append(camera4_queue)
        img_buffer_4 = ImgBuffer(f'{cm.cam4}', 1000, VIEW_HEIGHT, VIEW_WIDTH, 3, '4')
        idx = idx+1
        print('camera 4 ready')

        camera5 = world.world.spawn_actor(camera_depth_bp, carla.Transform(carla.Location(x=3, z=0.35), carla.Rotation()), attach_to=world.player)
        nonvehicles_list.append(camera5)
        camera5_queue = queue.Queue()
        camera5_idx = idx
        camera5.listen(camera5_queue.put)
        q_list.append(camera5_queue)
        idx = idx + 1
        print('camera 5 ready')

        
        PROCESS_FLAG = True
        skip_frame = 0

        
        mm = measurments(world.player, walker_1, cm)
        ti = Trigger_Infromation(cm)


        # ---
        # Adding a collision sensor
        # ---
        col_bp = world.world.get_blueprint_library().find('sensor.other.collision')
        sensor_spawn_point = carla.Transform()
        col = world.world.spawn_actor(col_bp, sensor_spawn_point, attach_to = world.player)
        col.listen(lambda data: mm.collision_callback(data))
        nonvehicles_list.append(col)
        #----

        start_t = time.time()

        SAW_WALKER =False

        BRAKE_TRIGGER = False

        ss_top = 10

        init_speed = args.velocityv

        stop_run = False


        simulat_time = 0

        apply_brake =False
        first_frame =True

        current_deceleration = args.gforce * 9.81 #Deceleration in m/s²

        v0_kmh = args.velocityv

        # Convert initial velocity to m/s
        v0 = v0_kmh * (1000 / 3600)  # 1 km/h = 1000/3600 m/s

        total_steps = int(args.simulat_time / fixed_delta_seconds)


        delay_count = 0
        simulat_time_dec = 1

        SAW_WALKER_cam1 =0
        SAW_WALKER_cam4 = 0 
        TTC_FLAG = False
        TTC= -999
        for simulat_time in range(total_steps) :
            sim_time_ms = simulat_time * fixed_delta_seconds * 1000.0  
            ti.current_trigger.clear()
            ti.current_trigger["collision"] = "NA"
            ti.current_trigger["stop_run"]="true"
            ti.current_trigger["total_steps"]=total_steps
            ti.current_trigger["request_simulat_time"]=args.simulat_time
            ti.current_trigger["fixed_delta_seconds"]=fixed_delta_seconds
            ti.current_trigger["current_simulat_time"]=simulat_time


            transform = world.player.get_transform()
            spectator.set_transform(carla.Transform(transform.location + carla.Location(z=10),
            carla.Rotation(pitch=-90)))
 
            nowFrame = world.world.tick()

            data = [retrieve_data(q,nowFrame) for q in q_list]
            assert all(x.frame == nowFrame for x in data if x is not None)

            if None in data:
                continue

            if stop_run == False:
                ti.current_trigger["stop_run"]="false"
                control = agent.run_step()
                world.player.apply_control(control)
            
            

            if first_frame:
                first_frame = False
                continue

            #distance = world.map.get_waypoint(walker_1.get_location()).transform.location.x - world.map.get_waypoint(world.player.get_location()).transform.location.x

            e_t = world.player.get_transform()
            fwd = e_t.get_forward_vector()
            rel_x = walker_1.get_location().x - e_t.location.x
            rel_y = walker_1.get_location().y - e_t.location.y

            distance = rel_x*fwd.x + rel_y*fwd.y
            gap_eff  = distance-(EGO_NOSE + WALKER_R)


            wv = walker_1.get_velocity()
            ev = world.player.get_velocity()
            walker_vel_ms = math.sqrt(wv.x**2 + wv.y**2 + wv.z**2)
            ego_vel_ms =  math.sqrt(ev.x**2 + ev.y**2 + ev.z**2)

            walker_vel_mms = walker_vel_ms /1000
            ego_vel_mms = ego_vel_ms / 1000

            final_ev = 3.6 * math.sqrt(ev.x**2 + ev.y**2 + ev.z**2)


            ego_vel_mms = 0 if ego_vel_mms < 0 else ego_vel_mms

            # if TTC_FLAG == False:
            #     TTC = (round(distance / (walker_vel_ms + ego_vel_ms), 2)) * 1000 

            v_close = (ev.x - wv.x)*fwd.x + (ev.y - wv.y)*fwd.y
            ttc_live = 1000.0 * gap_eff / max(v_close, 0.1)
            if TTC_FLAG == False:
                TTC = ttc_live

            # print(round(final_ev,6)," - TTC " ,TTC," - S  ",TTC/1000," - ", simulat_time)


            mm.add_measurements(round(final_ev,6),
                                distance, gap_eff,
                                walker_vel_ms, ego_vel_ms,
                                ttc_live, TTC, args.ttc_threshold,
                                simulat_time, sim_time_ms, walker_status)
            
            ti.current_trigger["e_veloc"]=round(final_ev,6)
            ti.current_trigger["TTC"]=TTC
            ti.current_trigger["TTC_threshold"]=args.ttc_threshold
            ti.current_trigger["pedestrian_velocity"]=round((pedestrian_velocity  ) , 2)

            # if distance >=0 :
            #     walker_Control = carla.WalkerControl(direction, round((pedestrian_velocity  ) , 2), False)
            #     walker_1.apply_control(walker_Control)


            if hit_t_ms is None and mm.hit_frame is not None:
                hit_t_ms = sim_time_ms
                print(f"IMPACT at {hit_t_ms:.0f} ms  (v = {final_ev:.1f} km/h)")
                if walker_status in ("pending", "recovering"):
                    walker_status = "ok"
                if walking: 
                    walker_1.apply_control(carla.WalkerControl(direction, 0.0, False))
                    walking = False
            lat_q = rel_y*fwd.x - rel_x*fwd.y
            imminent = (0.0 < gap_eff < 0.15) and abs(lat_q) <= (EGO_HALF_W + WALKER_R + 0.10)
            if not physics_on and (imminent or mm.hit_frame is not None):
                physics_on = True
                stop_run = True
                world.player.disable_constant_velocity()
                print(f"PHYSICS HANDOVER at {sim_time_ms:.0f} ms (gap_eff = {gap_eff:.2f} m)")
            if physics_on:
                brake_now = 1.0 if (args.brake_flag == 1 or mm.hit_frame is not None) else 0.0
                world.player.apply_control(carla.VehicleControl(throttle=0.0, brake=brake_now))

            lat_offset = walker_1.get_location().y - world.player.get_location().y
            if walking and mm.hit_frame is None and lat_offset < -(EGO_HALF_W + WALKER_R + 0.5):
                walker_1.apply_control(carla.WalkerControl(direction, 0.0, False))
                walking = False

            if kick_until_tick > 0 and walking and simulat_time >= kick_until_tick:
                walker_1.apply_control(carla.WalkerControl(direction, pedestrian_velocity, False))
                kick_until_tick = -1

            if (walker_status in ("pending", "recovering") and simulat_time >= next_probe_tick
                    and walking and mm.hit_frame is None):
                cmd = walker_1.get_control().speed
                act = walker_1.get_velocity().length()
                if cmd == 0:
                    walker_status = "never_commanded"
                elif act >= 0.3 * cmd:
                    walker_status = "ok" if recovery_kicks == 0 else "recovered"
                elif recovery_kicks < MAX_KICKS:
                    walker_1.apply_control(carla.WalkerControl(direction, KICK_SPEED, False))
                    kick_until_tick = simulat_time + KICK_TICKS
                    recovery_kicks += 1
                    walker_status = "recovering"
                    next_probe_tick = simulat_time + 500
                else:
                    walker_status = "stuck"
                if simulat_time < 1000:
                    print(f"WALKER @0.5s: cmd={cmd:.2f}, actual={act:.2f} and status is {walker_status}")
                else:
                    print(f"WALKER @{sim_time_ms:.0f}ms: cmd={cmd:.2f}, actual={act:.2f}, "
                          f"kicks={recovery_kicks}, status={walker_status}")
            ti.current_trigger["walker_status"] = walker_status
            ti.current_trigger["recovery_kicks"] = recovery_kicks

            # img_buffer_1.add_image(data[camera1_idx])
            # img_buffer_2.add_image(data[camera2_idx])
            # img_buffer_4.add_image(data[camera4_idx])

            if args.save_images == 1 and simulat_time % SAVE_EVERY == 0:
                img_buffer_1.add_image(data[camera1_idx])
                img_buffer_2.add_image(data[camera2_idx])
                img_buffer_4.add_image(data[camera4_idx])

            ti.current_trigger["SAW_WALKER_cam1"]=SAW_WALKER_cam1
            ti.current_trigger["SAW_WALKER_cam4"]=SAW_WALKER_cam4

            ok1 = ok4 = False
            ratio1 = ratio4 = 0.0
            bbs1 = ClientSideBoundingBoxes.get_bounding_boxes(walker_1, camera1)
            bbs4 = [] if sim_time_ms < 260 else ClientSideBoundingBoxes.get_bounding_boxes(walker_1, camera4)
            if len(bbs1) > 0:
                ok1, ratio1 = is_pedestrian_in_the_picture(np.array(bbs1[0]), VIEW_WIDTH, VIEW_HEIGHT,
                                                        data[camera3_idx], "cam1", args.visibility_on_cam1)
            if len(bbs4) > 0:
                ok4, ratio4 = is_pedestrian_in_the_picture(np.array(bbs4[0]), VIEW_WIDTH, VIEW_HEIGHT,
                                                        data[camera5_idx], "cam4", args.visibility_on_cam4)
            vis_streak_cam1 = vis_streak_cam1 + 1 if ok1 else 0
            vis_streak_cam4 = vis_streak_cam4 + 1 if ok4 else 0

            if SAW_WALKER == False and (vis_streak_cam1 >= K_CONSEC or vis_streak_cam4 >= K_CONSEC):
                SAW_WALKER = True
                t_vis_ms   = sim_time_ms
                if vis_streak_cam1 >= K_CONSEC and SAW_WALKER_cam1 == 0:
                    SAW_WALKER_cam1 = simulat_time
                elif SAW_WALKER_cam4 == 0:
                    SAW_WALKER_cam4 = simulat_time
                print("WALKER SEEN at", t_vis_ms, "ms")

            ti.current_trigger["vis_ratio_cam1"] = ratio1
            ti.current_trigger["vis_ratio_cam4"] = ratio4
            ti.current_trigger["t_vis_ms"] = t_vis_ms if t_vis_ms is not None else -1


            # if args.brake_flag == 1 and SAW_WALKER == False and delay_count >= args.time_delay:
            #     bounding_boxes_cam1 = ClientSideBoundingBoxes.get_bounding_boxes(walker_1, camera1)


            #     bounding_boxes_cam4 = [] if cm.get_frame_number()<260 else  ClientSideBoundingBoxes.get_bounding_boxes(walker_1, camera4)

            #     if len(bounding_boxes_cam1)>0:
            #         bounding_boxes_cam1 = np.array(bounding_boxes_cam1[0])
            #         if is_pedestrian_in_the_picture(bounding_boxes_cam1, VIEW_WIDTH, VIEW_HEIGHT, data[camera3_idx], "cam1", args.visibility_on_cam1):
            #             SAW_WALKER = True
            #             print("WALKER1 "*20)
            #             if SAW_WALKER_cam1 ==0:
            #                 SAW_WALKER_cam1 = simulat_time
            #             ti.current_trigger["SAW_WALKER_cam1"]= SAW_WALKER_cam1

            #     if len(bounding_boxes_cam4)>0 and SAW_WALKER == False:
            #         bounding_boxes_cam4 = np.array(bounding_boxes_cam4[0])
            #         if is_pedestrian_in_the_picture(bounding_boxes_cam4, VIEW_WIDTH, VIEW_HEIGHT, data[camera3_idx], "cam4", args.visibility_on_cam4):
            #             SAW_WALKER = True
            #             print("WALKER4 "*20)
            #             if SAW_WALKER_cam4 ==0:
            #                 SAW_WALKER_cam4 = simulat_time
            #             ti.current_trigger["SAW_WALKER_cam4"]=SAW_WALKER_cam4
            
            # if  args.time_delay > 0:
            #     delay_count +=1
            
            # ti.current_trigger["delay_count"]=delay_count
            # ti.current_trigger["delay_threshold"]=args.time_delay


            ti.current_trigger["GLOBAL_BRAKE"]=0
            ti.current_trigger["apply_brake"]=0
            ti.current_trigger["new_velocity"]= "N/A"

            # if delay_count >= args.time_delay:
            lat_now = -rel_x*fwd.y + rel_y*fwd.x 
            v_lat = -wv.x*fwd.y  + wv.y*fwd.x
            lat_at_ttc = lat_now + v_lat * (TTC / 1000.0)
            in_corridor = abs(lat_at_ttc) <= (EGO_HALF_W + WALKER_R + 0.2)

            if TTC <= args.ttc_threshold and TTC_FLAG == False and GLOBAL_BRAKE == False and gap_eff > 0 and in_corridor:
                print("THRESSSSSSSS")
                GLOBAL_BRAKE = True
                TTC_FLAG = True

            print("frame ", simulat_time, " - SAW_WALKER ", SAW_WALKER, " TTC ", TTC, "TTC_FLAG ", TTC_FLAG)
            if TTC_FLAG and SAW_WALKER and args.brake_flag == 1 and not physics_on and sim_time_ms >= t_vis_ms + args.time_delay:
                print("GLOBAL_BRAKE")
                ti.current_trigger["GLOBAL_BRAKE"]=True
                stop_run = True
                ti.current_trigger["apply_brake"]=True

                time_s = fixed_delta_seconds

                velocity_m_s = max(0.0, v0 - current_deceleration * time_s)

                new_velocity = round(velocity_m_s * (3600 / 1000), 6)
                v0 = new_velocity * (1000 / 3600)

                ti.current_trigger["new_velocity"]=new_velocity

                agent.set_target_speed(new_velocity)
                agent.run_step()
            

            ti.current_trigger["frame_number"] = cm.get_frame_number()
            ti.add_trigger_info()
            cm.increase_frame_number()

            if simulat_time % 1000 == 999:
                mm.save_to_file(verbose=False)
                ti.save_to_file(verbose=False)
            
        
        print("simulat_time ",simulat_time)
        

    finally:
        if 'start_t' in dir():
            print(time.time() - start_t)
        if args.save_images == 1 and 'img_buffer_1' in dir():
            try:
                img_buffer_1.save_as_files()
                img_buffer_2.save_as_files()
                img_buffer_4.save_as_files()
            except Exception as e:
                print("save images:", e)
        print("SAVE Collision...")

        # mm.save_to_file()
        # ti.save_to_file()
        if 'mm' in dir():
            try: mm.save_to_file()
            except Exception as e: print("save mm:", e)
        if 'ti' in dir():
            try: ti.save_to_file()
            except Exception as e: print("save ti:", e)
        
        print("clean up...")
        if 'nonvehicles_list' in dir():
            for i in nonvehicles_list:
                try:
                    if hasattr(i, 'is_listening') and i.is_listening:
                        i.stop()
                    i.destroy()
                except Exception as e:
                    print("cleanup:", e)
        try:
            if world is not None and world.player is not None:
                world.player.destroy()
        except Exception as e:
            print("cleanup:", e)


        # for i in nonvehicles_list:
        #     i.destroy()
        
        # world.player.destroy()
        

        if world is not None:
            settings = world.world.get_settings()
            settings.synchronous_mode = False
            settings.fixed_delta_seconds = None
            world.world.apply_settings(settings)
            if 'traffic_manager' in dir():
                traffic_manager.set_synchronous_mode(False)
        
        sim_world.apply_settings(settings_original) 

        print("THE END")



# ==============================================================================
# -- main() --------------------------------------------------------------
# ==============================================================================


def main():
    print("Number of active threads:", threading.active_count())

    """Main method"""

    argparser = argparse.ArgumentParser(
        description='CARLA Automatic Control Client')
    argparser.add_argument(
        '-v', '--verbose',
        action='store_true',
        dest='debug',
        help='Print debug information')
    argparser.add_argument(
        '--host',
        metavar='H',
        default='127.0.0.1',
        help='IP of the host server (default: 127.0.0.1)')
    argparser.add_argument(
        '-p', '--port',
        metavar='P',
        default=2000,
        type=int,
        help='TCP port to listen to (default: 2000)')


    argparser.add_argument(
        '-s', '--seed',
        help='Set seed for repeating executions (default: None)',
        default=None,
        type=int)

    argparser.add_argument(
        '--velocityv',
        metavar='VV',
        default=60,
        type=float,
        help='Vehicle velocity. Defaul 60 km/h ')

    argparser.add_argument(
        '--velocitww',
        metavar='WW',
        default=10,
        type=float,
        help='Pedestrian velocity. Defaul 10 m/s ')

    argparser.add_argument(
        '--actor_location_x',
        default=85.516594,
        type=float,
        help='actor x location. Defaul 85.516594 in world coordinate ')

    argparser.add_argument(
        '--actor_location_y',
        default=7.808423,
        type=float,
        help='actor y location. Defaul 7.808423 in world coordinate ')

    argparser.add_argument(
        '--ego_location_x',
        default=51.5,
        type=float,
        help='ego x location. Defaul 51.5 in world coordinate ')

    argparser.add_argument(
        '--ego_location_y',
        default=7.8,
        type=float,
        help='ego y location. Defaul 7.8 in world coordinate ')

    argparser.add_argument(
        '--ego_rotation_yaw',
        default=0,
        type=float,
        help='ego yaw rotation. Defaul 0 in world coordinate ')

    argparser.add_argument(
        '--pedestrian_offset',
        default=4,
        type=float,
        help='pedestrian offset. Defaul 4 (it will be added to actor actor(pedestrian) y) ')


    argparser.add_argument(
        '--pedestrian_rotation_yaw',
        default=-90,
        type=float,
        help='pedestrian yaw rotation. Defaul -90 in world coordinate ')

    argparser.add_argument(
        '--bus_offset',
        default=4,
        type=float,
        help='bus offset. Defaul 3 (it will be added to y and subtracted from x)')



    argparser.add_argument(
        '--dir',
        metavar='d',
        default="report_1",
        help='root folder ')
    
    argparser.add_argument(
        '--brake_flag',
        type = int,
        default=0,
        help='0 = no brake, 1= apply brake')
        

    argparser.add_argument(
        '--gforce',
        type=float,
        default=1.0,
        help='g-force')
    
   
    argparser.add_argument(
        '--simulat_time',
        type = int,
        default=15,
        help='Simulation duration in seconds')

    argparser.add_argument(
        '--ped_distance',
        default=10,
        type=float,
        help='actor distance in meter ')

    argparser.add_argument(
        '--actor_distance',
        default=10,
        type=float,
        help='actor distance in meter ')
    
    argparser.add_argument(
        '--ttc_threshold',
        default=500,
        type=float,
        help='TCC threshold ')

    argparser.add_argument(
        '--time_delay',
        default=0,
        type=int,
        help='pedestrian delay after detect in millisecond ')

    argparser.add_argument(
        "--gender", 
        choices=["male", "female"], 
        default="female", 
        help="Specify the gender: male or female"
    )
    

    argparser.add_argument(
        '--visibility_on_cam1',
        default=0.25,
        type=float,
        help='from 0.0 to 1.0')
    
    argparser.add_argument(
        '--visibility_on_cam4',
        default=0.7,
        type=float,
        help='from 0.0 to 1.0')

    argparser.add_argument('--save_images', type=int, default=0,
        help='0 = no image files or 1 = save every Nth frame')
    
    args = argparser.parse_args()

    if args.velocityv < 2:
        print("Sorry! Vehicle velocity cannot be less than 2 km/h ")
        return

    if args.actor_distance < 8:
        print("Sorry! actor distance  cannot be less than 8m ")
        return

    log_level = logging.DEBUG if args.debug else logging.INFO
    logging.basicConfig(format='%(levelname)s: %(message)s', level=log_level)

    logging.info('listening to server %s:%s', args.host, args.port)

    print(__doc__)

    try:
        game_loop(args)

    except KeyboardInterrupt:
        print('\nCancelled by user. Bye!')


if __name__ == '__main__':
    main()
