# Copyright (C) 2025 Malcom3D <malcom3d.gpl@gmail.com>
#
# This file is part of pbrAudio.
#
# pbrAudio is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# pbrAudio is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with pbrAudio.  If not, see <https://www.gnu.org/licenses/>.
# SPDX-License-Identifier: GPL-3.0-or-later

import sys
# Increase recursion limit for large mesh files
sys.setrecursionlimit(10000)

import os
import numpy as np
from typing import List, Tuple, Any, Dict
from dataclasses import dataclass, field
from dask import delayed, compute

# Configure Dask to use more threads
from dask import config as dask_config
#dask_config.set(scheduler='processes', num_workers=1024)
dask_config.set({'num_workers': 1024, 'optimization.fuse.active': True, 'optimization.fuse.max_depth': 10,})

from pbrAudioCommon import EntityManager, CollisionData, ForceDataSequence, tmpTrajectoryData
from pbrAudioCommon import _update_status
from pbrAudioCommon import debug_print, set_debug, set_debug_prefix

from pbrAudioStorage import StorageEngine

from ellipsoidalProxy import ProxyMesh

from ..core.position_solver import PositionSolver
from ..core.rotation_solver import RotationSolver
from ..core.vertex_solver import VertexSolver
from ..core.normal_solver import NormalSolver
from ..core.flight_path import FlightPath
from ..core.distance_solver import DistanceSolver
from ..core.force_solver import ForceSolver
from ..core.collision_solver import CollisionSolver
from ..core.force_synth import ForceSynth
from ..lib.post_process import postProcess

@dataclass
class physicsEngine:
    entity_manager: EntityManager
    obj_dyn: List[int] = field(default_factory=list)
    obj_static: List[int] = field(default_factory=list)
    obj_pairs: List[int] = field(default_factory=list)
    storage_engine: StorageEngine = None

    def __post_init__(self):
        config = self.entity_manager.get('config')

        set_debug(config.system.debug)
        set_debug_prefix(self.__class__.__name__)

        self.storage_engine = StorageEngine(self.entity_manager)
        debug_print("StorageEngine initialized.")

        self.status_dir = f"{config.system.cache_path}/status/{__class__.__name__}"
        self.progress_ratio = 100/13 # 100/num_functions
        self.progress = 0

        # Ensure status directory exists
        os.makedirs(self.status_dir, exist_ok=True)

        obj_static, obj_dyn, obj_pairs = ([] for _ in range(3))
        for config_obj in config.objects:
            if not config_obj.static and not config_obj.idx in obj_dyn:
                self.obj_dyn.append(config_obj.idx)
            if config_obj.static and not config_obj.idx in obj_static:
                self.obj_static.append(config_obj.idx)
        for i in range(len(config.objects)):
            for j in range(i + 1, len(config.objects)):
                self.obj_pairs.append([config.objects[i].idx, config.objects[j].idx])

        # Determine begin total samples
        fps = config.system.fps
        fps_base = config.system.fps_base
        subframes = config.system.subframes
        sample_rate = config.system.sample_rate
        sfps = ( fps / fps_base ) * subframes # subframes per seconds
        self.total_samples = int(config.system.total_frames * sample_rate / sfps)

        self._register_storage_schema()

    def bake(self):
        step_done = []
        self.progress = _update_status(f"{self.status_dir}", "/bake", self.progress)

        with open(f"{self.status_dir}/step_done", 'r') as file:
            step_done = file.read().split()

        if '_proxy' not in step_done:
            self._proxy()
        if '_static' not in step_done:
            self._static()
        if '_traj' not in step_done:
            self._pos()
            self._rot()
            self._norm()
            self._vertex()
            self._traj()
        if '_pp_traj' not in step_done:
            self._pp_traj()
        if '_dists' not in step_done:
            self._dists()
        if '_force' not in step_done:
            self._force()
        if '_collision' not in step_done:
            self._collision()
        if '_force_synth' not in step_done:
            self._force_synth()
        if '_post_process' not in step_done:
            self._post_process()

    def _register_storage_schema(self):
        """ 
        Registers the data schema for raw audio-force tracks with the StorageEngine.
        This defines how the data is organized on the graph.
        """
        debug_print("Registering storage schema for audio-force tracks...")
        config = self.entity_manager.get('config')
        track_names = ['non_collision', 'impact', 'sliding', 'scraping', 'rolling', 'coupling_strength']
        if config.system.enable_noise_enhancement:
            track_names += ['sliding_sound', 'scraping_sound', 'rolling_sound']

        # default_behaviors/kinds = [ collection, engine, object, track, signal ]
        default_behaviors = {
            'collection': 'none',
            'engine': 'none',
            'object': 'multi',
            'track': 'single',
            'signal': 'merge'
            }
        default_kinds = {
            'collection': 'multi-track',
            'engine': 'multi-track',
            'object': 'multi-track',
            'track': 'mono',
            'signal': 'mono',
            }

        self.storage_engine.register(
            collection=config.system.collection,
            objs_type="objects",
            engine=self.__class__.__name__,
            track_group="audio-force",
            track_names=track_names,
            signal_type="float32",
            total_samples=int(self.total_samples),
            sample_rate=config.system.sample_rate,
            bit_depth=config.system.bit_depth,
            subtype='FLOAT',
            metadata={'description': f'Raw audio-force tracks from {self.__class__.__name__}'},
            default_behaviors=default_behaviors,
            default_kinds=default_kinds
        )

        self.progress = _update_status(f"{self.status_dir}", "/bake", self.progress + self.progress_ratio)
        debug_print("Force synth Storage schema registered.")

    def _proxy(self):
        config = self.entity_manager.get('config')
        process_limit = config.system.process_limit
        tasks_proxy = []
        for obj_idx in self.obj_dyn + self.obj_static:
            if process_limit > 0:
                tasks_proxy += [self.proxy(obj_idx)]
            else:
                results_proxy = compute(*tasks_proxy)
                tasks_proxy = []
                process_limit = config.system.process_limit

#        tasks_proxy = [self.proxy(obj_idx) for obj_idx in self.obj_dyn + self.obj_static]
#        results_proxy = compute(*tasks_proxy)
        self.progress = _update_status(f"{self.status_dir}", "/proxy", self.progress + self.progress_ratio)

    def _static(self):
        config = self.entity_manager.get('config')
        process_limit = config.system.process_limit
        tasks_static = []
        for obj_idx in self.obj_static:
            if process_limit > 0:
                tasks_static += [self.static(obj_idx)]
            else:
                results_static = compute(*tasks_static)
                tasks_static = []
                process_limit = config.system.process_limit

#        tasks_static = [self.static(obj_idx) for obj_idx in self.obj_static]
#        results_static = compute(*tasks_static)
        self.progress = _update_status(f"{self.status_dir}", "/bake", self.progress + self.progress_ratio)

    def _pos(self):
        config = self.entity_manager.get('config')
        process_limit = config.system.process_limit
        tasks_pos = []
        for obj_idx in self.obj_dyn:
            if process_limit > 0:
                tasks_pos += [self.position(obj_idx)]
            else: 
                results_pos = compute(*tasks_pos)
                tasks_pos = []
                process_limit = config.system.process_limit

#        tasks_pos = [self.position(obj_idx) for obj_idx in self.obj_dyn]
#        results_pos = compute(*tasks_pos)
        self.progress = _update_status(f"{self.status_dir}", "/bake", self.progress + self.progress_ratio)

    def _rot(self):
        config = self.entity_manager.get('config')
        process_limit = config.system.process_limit
        tasks_rot = [] 
        for obj_idx in self.obj_dyn:
            if process_limit > 0:
                tasks_rot += [self.rotation(obj_idx)]
            else:
                results_rot = compute(*tasks_rot)
                tasks_rot = []
                process_limit = config.system.process_limit

#        tasks_rot = [self.rotation(obj_idx) for obj_idx in self.obj_dyn]
#        results_rot = compute(*tasks_rot)
        self.progress = _update_status(f"{self.status_dir}", "/bake", self.progress + self.progress_ratio)

    def _vertex(self):
        config = self.entity_manager.get('config')
        process_limit = config.system.process_limit
        tasks_vertex = []
        for obj_idx in self.obj_dyn:
            if process_limit > 0:
                tasks_vertex += [self.vertex(obj_idx)]
            else:
                results_vertex = compute(*tasks_vertex)
                tasks_vertex = []
                process_limit = config.system.process_limit

#        tasks_vertex = [self.vertex(obj_idx) for obj_idx in self.obj_dyn]
#        results_vertex = compute(*tasks_vertex)
        self.progress = _update_status(f"{self.status_dir}", "/bake", self.progress + self.progress_ratio)

    def _norm(self):
        config = self.entity_manager.get('config')
        process_limit = config.system.process_limit
        tasks_norm = []
        for obj_idx in self.obj_dyn:
            if process_limit > 0:
                tasks_norm += [self.normal(obj_idx)]
            else:
                results_norm = compute(*tasks_norm)
                tasks_norm = []
                process_limit = config.system.process_limit

#        tasks_norm = [self.normal(obj_idx) for obj_idx in self.obj_dyn]
#        results_norm = compute(*tasks_norm)
        self.progress = _update_status(f"{self.status_dir}", "/bake", self.progress + self.progress_ratio)

    def _traj(self):
        config = self.entity_manager.get('config')
        process_limit = config.system.process_limit
        tasks_traj = []
        for obj_idx in self.obj_dyn:
            if process_limit > 0:
                tasks_traj += [self.trajectory(obj_idx)]
            else:
                results_traj = compute(*tasks_traj)
                tasks_traj = []
                process_limit = config.system.process_limit

#        tasks_traj = [self.trajectory(obj_idx) for obj_idx in self.obj_dyn]
#        results_traj = compute(*tasks_traj)

        # Remove temporary trajectory data for this object
        for obj_idx in self.obj_dyn + self.obj_static:
            self._cleanup_tmp_trajectories(obj_idx)
        self.progress = _update_status(f"{self.status_dir}", "/bake", self.progress + self.progress_ratio)

    def _pp_traj(self):
        config = self.entity_manager.get('config')
        if config.system.enable_trajectory_postprocess:
            pass
#            from postProcess import TrajectoryPostProcessEngine
#            post_processor = TrajectoryPostProcessEngine(entity_manager=self.entity_manager)
#            post_processor.process_before_distance_solver()
        self.progress = _update_status(f"{self.status_dir}", "/bake", self.progress + self.progress_ratio)

    def _dists(self):
        config = self.entity_manager.get('config')
        process_limit = config.system.process_limit
        tasks_dists = []
        for obj_idx in self.obj_pairs:
            if process_limit > 0:
                tasks_dists += [self.distances(objs_idx)]
            else:
                results_dists = compute(*tasks_dists)
                tasks_dists = []
                process_limit = config.system.process_limit

#        tasks_dists = [self.distances(objs_idx) for objs_idx in self.obj_pairs]
#        results_dists = compute(*tasks_dists)

        # Save collision data
        self._save_data()
        self.progress = _update_status(f"{self.status_dir}", "/bake", self.progress + self.progress_ratio)

    def _force(self):
        config = self.entity_manager.get('config')
        collisions = self.entity_manager.get('collisions')
        obj_ids = []
        for collision_idx in collisions.keys():
            obj_ids.append(collisions[collision_idx].obj1_idx)
            obj_ids.append(collisions[collision_idx].obj2_idx)
        obj_ids = np.unique(obj_ids)
        debug_print(f'Starting processing of ForceDataSequence for {obj_ids}')

        # ToDo add obj_idx for other synth (e.g. eolian)
        process_limit = config.system.process_limit
        tasks_force = []
        for obj_idx in obj_ids:
            if process_limit > 0:
                tasks_force += [self.force(obj_idx)]
            else:
                results_force = compute(*tasks_force)
                tasks_force = []
                process_limit = config.system.process_limit

        # Save force data
        self._save_data()
        self.progress = _update_status(f"{self.status_dir}", "/bake", self.progress + self.progress_ratio)

    def _collision(self):
        config = self.entity_manager.get('config')
        process_limit = config.system.process_limit
        collisions = self.entity_manager.get('collisions')
        tasks_collision = []
        for collision_idx in collisions.keys():
            if process_limit > 0:
                tasks_collision += [self.collision(collisions[collision_idx])]
                process_limit -= 1
            else:
                results_collision = compute(*tasks_collision)
                tasks_collision = []
                process_limit = config.system.process_limit

#        tasks_collision = [self.collision(collisions[collision_idx]) for collision_idx in collisions.keys()]
#        results_collision = compute(*tasks_collision)

        # Save collision data
        self._save_data()
        self.progress = _update_status(f"{self.status_dir}", "/bake", self.progress + self.progress_ratio)

    def _force_synth(self):
        config = self.entity_manager.get('config')
        process_limit = config.system.process_limit
        collisions = self.entity_manager.get('collisions')
        tasks_force_synth = []
        for obj_idx in self.obj_dyn:
            if process_limit > 0:
                tasks_force_synth = [self.force_synth(obj_idx, self.storage_engine)]
                process_limit -= 1
            else:
                results_force_synth = compute(*tasks_force_synth)
                tasks_force_synth = []
                process_limit = config.system.process_limit

#        tasks_force_synth = [self.force_synth(obj_idx, self.storage_engine) for obj_idx in self.obj_dyn]
#        results_force_synth = compute(*tasks_force_synth)
        # Save data in EntityManager
        self._save_data()
        self.progress = _update_status(f"{self.status_dir}", "/bake", self.progress + self.progress_ratio)

    def _post_process(self):
        config = self.entity_manager.get('config')
        if config.system.enable_audio_forces_postprocess:
            pp = postProcess(self.entity_manager, self.storage_engine)
            pp.process()

    def _save_data(self):
        self.entity_manager.dump()      # delta flush
        # Optional: shrink hot cache between phases
        self.entity_manager._hot.clear()

        self.progress = _update_status(f"{self.status_dir}", "/bake", self.progress + self.progress_ratio)


    def _cleanup_tmp_trajectories(self, obj_idx: int):
        """Remove temporary trajectory data for the given object."""
        from pbrAudioCommon import KleptoEntityStore, tmpTrajectoryData

        trajectories = self.entity_manager.get('trajectories')
        if not trajectories:
            return

        # 1. Collect the keys of tmpTrajectoryData entries belonging to this object
        tmp_keys_to_remove = [
            key for key, traj in trajectories.items()
            if isinstance(traj, tmpTrajectoryData) and traj.obj_idx == obj_idx
        ]

        if not tmp_keys_to_remove:
            debug_print(f"No tmpTrajectoryData to clean up for obj_idx={obj_idx}")
            return

        # 2. Unregister them from the in-memory EntityManager
        for key in tmp_keys_to_remove:
            self.entity_manager.unregister('trajectories', key)

        # 3. Persist the deletions to the KleptoEntityStore so that
        #    a subsequent ResumeData.load_data() does not resurrect them.
        config = self.entity_manager.get('config')
        store = KleptoEntityStore(config)
        try:
            for key in tmp_keys_to_remove:
                store.delete('trajectories', key)
        finally:
            store.close()

        debug_print(f"Cleaned up {len(tmp_keys_to_remove)} tmpTrajectoryData entries for obj_idx={obj_idx}")

#    def _cleanup_tmp_trajectories(self, obj_idx: int):
#        """Remove temporary trajectory data for the given object."""
#        import copy
#        trajectories = self.entity_manager.get('trajectories')
#        tmp_trajectories = copy.deepcopy(trajectories)
#        for key in trajectories.keys():
#            if isinstance(tmp_trajectories[key], tmpTrajectoryData) and tmp_trajectories[key].obj_idx == obj_idx:
#                del tmp_trajectories[key]
#        self.entity_manager._trajectories = tmp_trajectories

    @delayed
    def proxy(self, obj_idx: int):
        pm = ProxyMesh(self.entity_manager)
        pm.compute(obj_idx)

    @delayed
    def position(self, obj_idx: int):
        ps = PositionSolver(self.entity_manager)
        ps.compute(obj_idx)

    @delayed
    def rotation(self, obj_idx: int):
        rs = RotationSolver(self.entity_manager)
        rs.compute(obj_idx)

    @delayed
    def vertex(self, obj_idx: int):
        vs = VertexSolver(self.entity_manager)
        vs.compute(obj_idx)

    @delayed
    def normal(self, obj_idx: int):
        ns = NormalSolver(self.entity_manager)
        ns.compute(obj_idx)

    @delayed
    def trajectory(self, obj_idx: int):
        fp = FlightPath(self.entity_manager)
        fp.compute(obj_idx)

    @delayed
    def static(self, obj_idx: int):
        fp = FlightPath(self.entity_manager)
        fp.compute(obj_idx)

    @delayed
    def distances(self, objs_idx: Tuple[int, int]):
        ds = DistanceSolver(self.entity_manager)
        ds.compute(objs_idx)

    @delayed
    def force(self, obj_idx: int):
        fs = ForceSolver(self.entity_manager)
        fs.compute(obj_idx)

    @delayed
    def force_synth(self, obj_idx: int, storage_engine: StorageEngine):
        fsy = ForceSynth(self.entity_manager, storage_engine)
        try:
            fsy.compute(obj_idx)
        finally:
            fsy.close()

    @delayed
    def collision(self, collision: CollisionData):
        cs = CollisionSolver(self.entity_manager)
        cs.compute(collision)

    @delayed
    def save_modal_vertices(self, modal_vertices: Any, filename: str):
        modal_vertices.save(f"{self.modalvertices_dir}/{filename}")

    @delayed
    def save_score_tracks(self, score_track: Any, filename: str):
        score_track.save(f"{self.scoretracks_dir}/{filename}")
