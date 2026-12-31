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

import os
import numpy as np
from typing import List, Tuple, Any, Dict
from dataclasses import dataclass, field
from dask import delayed, compute

# Configure Dask to use more threads
from dask import config as dask_config
#dask_config.set(num_workers=1024)
dask_config.set({'num_workers': 1024, 'optimization.fuse.active': True, 'optimization.fuse.max_depth': 10,})

from pbrAudioCommon import EntityManager, ScoreTrack, ForceDataSequence, ModalVertices, CollisionData, TrajectoryData
from pbrAudioCommon import _update_status
from pbrAudioCommon import debug_print, set_debug, set_debug_prefix
from pbrAudioCommon import get_shared_text_storage

from pbrAudioStorage import StorageEngine

from ellipsoidalProxy import Modal4Proxy, ProxySynth, ProxyEngine

from ..core.mesh2modal import Mesh2Modal
from ..core.modal_composer import ModalComposer
from ..core.modal_luthier import ModalLuthier
from ..core.modal_player import ModalPlayer
from ..core.modal_proxy_player import ModalProxyPlayer
from ..lib.sample_counter import SampleCounter
from ..lib.connected_buffer import ConnectedBuffer

@dataclass
class rigidBodyEngine:
    entity_manager: EntityManager
    storage_engine: StorageEngine = None
    obj_dyn: List[int] = field(default_factory=list)
    obj_static: List[int] = field(default_factory=list)
    obj_pairs: List[int] = field(default_factory=list)
    obj_modal: List[int] = field(default_factory=list)
    obj_proxy_synth: List[int] = field(default_factory=list)
    total_samples: int = 1

    def __post_init__(self):
        # Initialize StorageEngine
        self.storage_engine = StorageEngine(self.entity_manager)
        debug_print("StorageEngine initialized for rigidBodyEngine.")

        config = self.entity_manager.get('config')

        set_debug(config.system.debug)
        set_debug_prefix(self.__class__.__name__)

        self.physical_core = config.system.physical_core
        self.status_dir = f"{config.system.cache_path}/status/{__class__.__name__}"
        self.progress = 0

        # Ensure status directory exists
        os.makedirs(self.status_dir, exist_ok=True)

        obj_static, obj_dyn, obj_pairs, obj_modal, obj_proxy_synth = ([] for _ in range(5))
        for config_obj in config.objects:
            if not config_obj.static and not config_obj.idx in self.obj_dyn:
                self.obj_dyn.append(config_obj.idx)
            if config_obj.static and not config_obj.idx in self.obj_static:
                self.obj_static.append(config_obj.idx)
            if config_obj.proxy_type is False or config_obj.proxy_type in [3,4,5]:
                self.obj_modal.append(config_obj.idx)
            if config.system.enable_proxy_synth and config_obj.proxy_type is not False and config_obj.proxy_type in [0,1,2]:
                self.obj_proxy_synth.append(config_obj.idx)
        for i in range(len(config.objects)):
            for j in range(i + 1, len(config.objects)):
                self.obj_pairs.append([config.objects[i].idx, config.objects[j].idx])

#        trajectories = self.entity_manager.get('trajectories')
#        for t_idx in trajectories.keys():
#            if isinstance(trajectories[t_idx], TrajectoryData) and not trajectories[t_idx].static:
#                trajectory = trajectories[t_idx]
#                self.total_samples = int(trajectory.get_x()[-1])
#                break

        # Determine begin total samples
        fps = config.system.fps
        fps_base = config.system.fps_base
        subframes = config.system.subframes
        sample_rate = config.system.sample_rate
        self.sfps = ( fps / fps_base ) * subframes # subframes per seconds
        self.total_samples = int(config.system.total_frames * sample_rate / self.sfps)

        self._register_storage_schema()

    def _register_storage_schema(self):
        """
        Registers the data schema for raw modal synth tracks with the StorageEngine.
        This defines how the data is organized on the graph.
        """
        debug_print("Registering storage schema for modal synth tracks...")
        config = self.entity_manager.get('config')
        absolute_sample_idx = config.system.sample_rate * (config.system.start_frame - 1)/self.sfps
        track_names = ['rigidbody', 'resonance']
        if config.system.enable_noise_enhancement:
            track_names += ['sliding', 'scraping', 'rolling']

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
            'signal': 'mono'
            }
        self.storage_engine.register(
            collection=config.system.collection,
            objs_type="objects",
            engine=self.__class__.__name__,
            track_group="modal-displacement",
            track_names=track_names,
            signal_type="float32",
            total_samples=int(self.total_samples),
            absolute_sample_idx=absolute_sample_idx,
            sample_rate=int(config.system.sample_rate),
            bit_depth=config.system.bit_depth,
            subtype='FLOAT',
            metadata={'description': f'Final synthesized modal tracks from {self.__class__.__name__}'},
            default_behaviors=default_behaviors,
            default_kinds=default_kinds
        )

        self.progress = _update_status(f"{self.status_dir}", "/prebake", 5) # Update progress
        debug_print("Modal synth storage schema registered and materialized.")

    def prebake(self):
        step_done = []
        if os.path.exists(f"{self.status_dir}/step_done"):
            with open(f"{self.status_dir}/step_done", 'r') as file:
                step_done = file.read().split()

        if not len(self.obj_modal) == 0:
            if '_modal' not in step_done:
                self._modal()
            if '_proxy' not in step_done:
                self._proxy()
            if '_composer' not in step_done:
                self._composer()

        if '_all_frames' not in step_done:
            self._all_frames()

    def _modal(self):
        tasks_modal = [self.prebake_modal(obj_idx) for obj_idx in self.obj_modal]
        results_modal = compute(*tasks_modal)
        self._save_data()
        self.progress = _update_status(f"{self.status_dir}", "/prebake", 30)

    def _proxy(self):
        tasks_proxy = [self.prebake_proxy(obj_idx) for obj_idx in self.obj_dyn + self.obj_static]
        results_proxy = compute(*tasks_proxy)
        self._save_data()
        self.progress = _update_status(f"{self.status_dir}", "/prebake", 45)

    def _composer(self):
        # Purge per object final score track from previus execusion
        score_tracks = self.entity_manager.get('score_tracks').copy()
        for score_idx in score_tracks.keys():
            if score_tracks[score_idx].is_final:
                self.entity_manager.unregister('score_tracks', score_idx)
        
        # Init per object final score track
        config = self.entity_manager.get('config')
        for config_obj in config.objects:
            score_track_final = ScoreTrack(obj_idx=config_obj.idx, obj_name=config_obj.name, is_final=True, total_samples=self.total_samples)
            _ = self.entity_manager.register('score_tracks', score_track_final)

        obj_ids = self.obj_dyn + self.obj_static
        process_limit = min(config.system.process_limit, len(obj_ids)) - 1
        tasks_composer = []
        for obj_idx in obj_ids:
            if process_limit > 0 and not obj_idx == obj_ids[-1]:
                tasks_composer += [self.prebake_composer(obj_idx)]
                process_limit -= 1
            else:
                tasks_composer += [self.prebake_composer(obj_idx)]
                results_composer = compute(*tasks_composer)
                tasks_composer = []
                process_limit = min(config.system.process_limit, len(obj_ids)) - 1

#        tasks_composer = [self.prebake_composer(obj_idx) for obj_idx in self.obj_dyn + self.obj_static]
#        results_composer = compute(*tasks_composer)

        # Purge per object non-final score track
        score_tracks = self.entity_manager.get('score_tracks').copy()
        for score_idx in score_tracks.keys():
            if not score_tracks[score_idx].is_final:
                self.entity_manager.unregister('score_tracks', score_idx)

        self._save_data()
        self.progress = _update_status(f"{self.status_dir}", "/prebake", 90)

    def _save_data(self):
        self.entity_manager.dump()
        self.entity_manager._hot.clear()
#        self.progress = _update_status(f"{self.status_dir}", "/prebake", 99)

    def _all_frames(self):
        # Write to the SharedTextStorage the list of all frame and inter-frames @sample_rate
        config = self.entity_manager.get('config')

        # Initialize the Shared Text Storage
        shared_path = config.storage.shared_storage.shared_path
        sts = get_shared_text_storage(root=shared_path)

        # Get list of all frame and interframe @sample_rate
        trajectories = self.entity_manager.get('trajectories')
        frames = np.array([])
        for t_idx in trajectories.keys():
            self.frames = np.unique(np.sort(np.concatenate((trajectories[t_idx].get_x(), frames))))

        # write the list of all frame and inter-frame @ sample_rate for the acoustic render engine
        new_bytes = sts.write('AcousticRender', "frames@sample_rate", {'frames': self.frames.tolist()})

        del trajectories
        self.progress = _update_status(f"{self.status_dir}", "/bake", 5)

    def bake(self):
        config = self.entity_manager.get('config')

        step_done = []
        if os.path.exists(f"{self.status_dir}/step_done"):
            with open(f"{self.status_dir}/step_done", 'r') as file:
                step_done = file.read().split()

        modal_dyn_idx = list(set(self.obj_dyn) - set(self.obj_proxy_synth))
        proxy_dyn_idx = list(set(self.obj_proxy_synth) - set(self.obj_static))
        if not len(modal_dyn_idx) == 0 or not len(proxy_dyn_idx) == 0:
            self._connected_buffer()
            if '_modal_synth' not in step_done:
                self._modal_synth()
        if config.system.enable_proxy_synth and not len(self.obj_proxy_synth) == 0:
            if '_proxy_synth' not in step_done:
                self._proxy_synth()
        if config.system.enable_synth_postprocess:
            if '_post_process' not in step_done:
                self._post_process()

    def _modal_synth(self):
        modal_dyn_idx = list(set(self.obj_dyn) - set(self.obj_proxy_synth))
        step_done = []
        if os.path.exists(f"{self.status_dir}/step_done"):
            with open(f"{self.status_dir}/step_done", 'r') as file:
                step_done = file.read().split()

        if len(modal_dyn_idx) >= self.physical_core:
            if '_process_groups' not in step_done:
                self._process_groups()
        else:
            if '_luthier' not in step_done:
                self._luthier()
            if '_player' not in step_done:
                self._luthier()
                self._player()

    def _process_groups(self):
        print('rigidBodyEngine: Warning: cpu core are less than non-static objects.')
        print('rigidBodyEngine: Warning: fallback to groups synthesis: some events can be lost.')
        modal_dyn_idx = list(set(self.obj_dyn) - set(self.obj_proxy_synth))
        for x in range(self.physical_core):
            modal_groups = [modal_dyn_idx[i:i + self.physical_core] for i in range(0, len(modal_dyn_idx), self.physical_core)]
        players = []
        for modal_group in modal_groups:
            self._luthier_group()
            self._player_group(modal_group)
            self._reset_group()
        self.progress = _update_status(f"{self.status_dir}", "/bake", 92)

    def _connected_buffer(self):
        connected_buffer = ConnectedBuffer()
        _ = self.entity_manager.register('connected_buffer', connected_buffer)
        sample_counter = SampleCounter(status_dir=f"{self.status_dir}")
        sample_counter.set_total_samples(self.total_samples)
        _ = self.entity_manager.register('sample_counter', sample_counter)

    def _luthier_group(self):
        tasks_luthier = [self.bake_luthier(obj_idx) for obj_idx in self.obj_dyn + self.obj_static]
        results_luthier = compute(*tasks_luthier)

    def _player_group(self, modal_group: List[int]):
        modal_static_idx = list(set(self.obj_static) - set(self.obj_proxy_synth))
        proxy_dyn_idx = list(set(self.obj_proxy_synth) - set(self.obj_static))
        group_players = [ModalPlayer(self.entity_manager, obj_idx) for obj_idx in modal_group]
        if not len(modal_static_idx) == 0:
            group_players += [ModalPlayer(self.entity_manager, obj_idx) for obj_idx in modal_static_idx]
        if not len(proxy_dyn_idx) == 0:
            group_players += [ModalProxyPlayer(self.entity_manager, obj_idx) for obj_idx in proxy_dyn_idx]
        tasks_player = [self.bake_player(group_player) for group_player in group_players]
        results_player = compute(*tasks_player)

#        print('rigidBodyEngine: Save player')
#        tasks_save = [self.bake_save(group_player) for group_player in group_players]
#        results_save = compute(*tasks_save)

    def _reset_group(self):
        self.entity_manager.unregister('sample_counter')
        self.entity_manager.unregister('connected_buffer')

        connected_buffer = ConnectedBuffer()
        _ = self.entity_manager.register('connected_buffer', connected_buffer)
        sample_counter = SampleCounter(status_dir=f"{self.status_dir}")
        sample_counter.set_total_samples(self.total_samples)
        _ = self.entity_manager.register('sample_counter', sample_counter)

    def _luthier(self):
        tasks_luthier = [self.bake_luthier(obj_idx) for obj_idx in self.obj_dyn + self.obj_static]
        results_luthier = compute(*tasks_luthier)
        self.progress = _update_status(f"{self.status_dir}", "/bake", 10)

    def _player(self):
        modal_obj_idx = list(set(self.obj_dyn + self.obj_static) - set(self.obj_proxy_synth))
        proxy_dyn_idx = list(set(self.obj_proxy_synth) - set(self.obj_static))
        players = [ModalPlayer(self.entity_manager, obj_idx) for obj_idx in modal_obj_idx]
        if not len(proxy_dyn_idx) == 0:
            players += [ModalProxyPlayer(self.entity_manager, obj_idx) for obj_idx in proxy_dyn_idx]
        tasks_player = [self.bake_player(player) for player in players]
        results_player = compute(*tasks_player)

#        tasks_save = [self.bake_save(player) for player in players]
#        results_save = compute(*tasks_save)
#        self.progress = _update_status(f"{self.status_dir}", "/bake", 92)
#        print(f'rigidBodyEngine: Saved tracks for {len(players)} player')

    def _proxy_synth(self):
        # ProxySynth
        if not len(self.obj_proxy_synth) == 0:
            config = self.entity_manager.get('config')
            process_limit = min(config.system.process_limit, len(self.obj_proxy_synth)) - 1
            proxy_engine = ProxyEngine(self.entity_manager)
            tasks_proxy_synth = []
            for obj_idx in self.obj_proxy_synth:
                if process_limit > 0 and not obj_idx == self.obj_proxy_synth[-1]:
                    tasks_proxy_synth += [proxy_engine.compute(obj_idx, self.total_samples)]
                    process_limit -= 1
                else:
                    tasks_proxy_synth += [proxy_engine.compute(obj_idx, self.total_samples)]
                    results_proxy_synth = compute(*tasks_proxy_synth)
                    tasks_proxy_synth = []
                    process_limit = min(config.system.process_limit, len(self.obj_proxy_synth)) - 1

            # apply ProxySynth postProcess
            debug_print('Apply ProxySynth postProcess...')
            proxy_engine.post_process()

        self.progress = _update_status(f"{self.status_dir}", "/bake", 90)

    def _post_process(self):
        if not len(self.obj_modal) == 0:
            from ..lib.post_process import postProcess
            debug_print('Apply RigidBodySynth postProcess...')

            sp = postProcess(self.entity_manager, storage_engine=self.storage_engine)
            sp.apply()

        self.progress = _update_status(f"{self.status_dir}", "/bake", 99)

    @delayed
    def prebake_modal(self, obj_idx: int):
        mm = Mesh2Modal(self.entity_manager)
        mm.compute(obj_idx)

    @delayed
    def prebake_proxy(self, obj_idx: int):
        mp = Modal4Proxy(self.entity_manager)
        mp.compute(obj_idx)

    @delayed
    def prebake_composer(self, collision: CollisionData):
        mc = ModalComposer(self.entity_manager)
        mc.compute(collision)

    @delayed
    def save_modal_vertices(self, modal_vertices: Any, filename: str):
        modal_vertices.save(f"{self.modalvertices_dir}/{filename}")

    @delayed
    def bake_luthier(self, obj_idx: int):
        ml = ModalLuthier(self.entity_manager)
        ml.compute(obj_idx)

    @delayed
    def bake_player(self, player: Any):
        player.compute(self.storage_engine)

#    @delayed
#    def bake_save(self, player: Any):
#        player.save_synth_tracks()
