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
import json
import time
import numpy as np
#import soundfile as sf
from typing import Any, List, Tuple, Dict, Optional
from dataclasses import dataclass, field

from pbrAudioCommon import EntityManager
from pbrAudioCommon import _parse_lib
from pbrAudioCommon import debug_print, set_debug, set_debug_prefix
from pbrAudioCommon import get_shared_text_storage

from pbrAudioStorage import StorageEngine

@dataclass
class ModalProxyPlayer:
    """
    Dummy ModalPlayer for small proxy object to rigidBody object interaction
    """

    entity_manager: EntityManager
    obj_idx: int
    player_id: int = None

    def __post_init__(self):
        config = self.entity_manager.get('config')
        set_debug(config.system.debug)
        set_debug_prefix(self.__class__.__name__)

        debug_print('ModalProxyPlayer init: ', self.obj_idx)
        debug_print('ModalProxyPlayer sample_counter: ', self.obj_idx)

        # get the sample counter
        self.sample_counter = self.entity_manager.get('sample_counter')

        # Initialize the Shared Text Storage
        shared_path = config.storage.shared_storage.shared_path
        self.sts = get_shared_text_storage(root=shared_path)

        # read self.frames_at_sample_rate from the shared text storage
        frames_at_sample_rate = self.sts.read('AcousticRender', "frames@sample_rate")
        self.frames_at_sample_rate = frames_at_sample_rate['frames']

        fps = config.system.fps
        fps_base = config.system.fps_base
        subframes = config.system.subframes
        sample_rate = config.system.sample_rate
        sfps = ( fps / fps_base ) * subframes # subframes per seconds
        spsf = sample_rate / sfps # samples per subframe

        # Generate unique player ID if not provided
        if self.player_id is None:
            self.player_id = id(self)

        # Set polling and timeout for synchronization mechanism
        self.timeout = 600
        self.poll_interval = 0.001

        self.occluded_vertices = {}
        
        for conf_obj in config.objects:
            if conf_obj.idx == self.obj_idx:
                config_obj = conf_obj
                # Get modal model T60 times for both objects
                debug_print('Get modal model T60 times for both objects', self.obj_idx)
                t60_obj = self._get_modal_t60(config_obj)
                # Calculate samples based on T60 (reverberation time)
                # We want to capture the full decay of the modal response
                self.t60_samples = int(t60_obj * spsf)

                debug_print('ModalProxyPlayer get score_tracks: ', self.obj_idx)
                score_tracks = self.entity_manager.get('score_tracks')
                for idx in score_tracks.keys():
                    if score_tracks[idx].obj_idx == self.obj_idx and score_tracks[idx].is_final:
                        self.score = score_tracks[idx]

        # Register with sample counter
        debug_print('Register with sample counter', self.obj_idx)
        self.sample_counter.register_player(self.player_id)
        debug_print('ModalProxyPlayer init end: ', self.obj_idx)
        debug_print('ModalPlayer t60: ', self.t60_samples)

    def compute(self, storage_engine: StorageEngine) -> None:
        """Non-blocking version that works with Blender."""
        config = self.entity_manager.get('config')

        fps = config.system.fps
        fps_base = config.system.fps_base
        subframes = config.system.subframes
        sample_rate = config.system.sample_rate
        sfps = ( fps / fps_base ) * subframes # subframes per seconds

        self.connected_buffer = self.entity_manager.get('connected_buffer')

        for conf_obj in config.objects:
            if conf_obj.idx == self.obj_idx:
                config_obj = conf_obj

        coupling_strength = []
        if isinstance(config_obj.connected, np.ndarray):
            coupling_strength = config_obj.connected.tolist()

        fracture_frame, is_shard_frame = (None for _ in range(2))
        if not isinstance(config_obj.fractured, bool):
            fracture_frame = (config_obj.fractured - 1) * sample_rate / sfps
            debug_print('Object: ', config_obj.name, 'fracture at frame', fracture_frame)
        if not isinstance(config_obj.is_shard, bool):
            is_shard_frame = config_obj.is_shard * sample_rate / sfps
            debug_print('Object: ', config_obj.name, 'is shard from frame', is_shard_frame)

        debug_print('ModalProxyPlayer compute: ', self.obj_idx)
        old_sample_idx = 0
        sample_idx = self.sample_counter.get_current()
    
        # Register a callback that will be called when all players are ready
        def on_all_ready():
            """Called when all players have called ready() for the current sample."""
            nonlocal sample_idx, old_sample_idx

            # init var for the current sample
            coupling_buffers = [0 for _ in range(7)]
            coupling_force = [0 for _ in range(7)]
            self.coupling_signal = np.zeros(self.sample_counter.total_samples)
            for synth_type in range(7):
                coupling_buffers[synth_type] = self.connected_buffer.read_for_obj(self.obj_idx, synth_type)

            # Process events at current sample
            for event in self.score.events:
                other_obj_idx = None
                end_sample = min(event.stop_sample + self.t60_samples, self.sample_counter.total_samples - 1)
                if event.start_sample <= sample_idx and (is_shard_frame == None or is_shard_frame <= sample_idx) and (fracture_frame == None or sample_idx <= fracture_frame) and sample_idx <= end_sample:
                    # Process the current sample
                    synth_type, vertex_ids, input_force, contact_area, other_obj_idx, coupling_data = event.get_event_at_sample(sample_idx)
                    # Modal sound
                    if not input_force == 0:
                        if synth_type in [1,2,3,4]:
                            # ToDo: rewrite the audio forces for the small proxy object with coupling_buffers values (like int the input_signal)
                            self.coupling_signal[sample_idx] += input_force + coupling_buffers[synth_type]
#                            debug_print('sample_idx', sample_idx, 'in self.frames_at_sample_rate and not self.coupling_signal[sample_idx] ', self.coupling_signal[sample_idx], '== 0.0:')
                            if sample_idx in self.frames_at_sample_rate and not self.coupling_signal[sample_idx] == 0.0:
#                                debug_print('occluded_vertices', sample_idx, len(vertex_ids))
                                self.occluded_vertices[sample_idx] = list(dict.fromkeys(self.occluded_vertices.get(sample_idx, []) + vertex_ids))
                            coupling_force[synth_type] += coupling_data * input_force

                    if other_obj_idx is not None:
                        self.connected_buffer.write_to_obj(int(other_obj_idx), synth_type, coupling_force[synth_type])

                # Update sample indices for next iteration
                old_sample_idx = sample_idx
                sample_idx = self.sample_counter.get_next(self.player_id)
    
        # Register the callback
        self.sample_counter.register_ready_callback(on_all_ready)
    
        # Process samples in a loop (non-blocking)
        start_time = time.time()
        while sample_idx < self.sample_counter.total_samples - 1:
            # Call ready - this will either:
            # - Return True if all players are ready (sample was advanced and callback executed)
            # - Return False if we're still waiting for other players
#            debug_print(self.player_id, 'call ready')
            all_ready = self.sample_counter.ready(self.player_id)
        
            if all_ready:
                # The callback has already processed this sample
                # Get the next sample index
                start_time = time.time()
                sample_idx = self.sample_counter.get_next(self.player_id)
            else:
                if (time.time() - start_time) >= self.timeout:
                    raise TimeoutError(f"No new sample_idx for {self.timeout} seconds, object:{config_obj.name}, sample_idx:{sample_idx}")
                time.sleep(self.poll_interval)
            # Unregister when done
            if sample_idx >= self.sample_counter.total_samples - 1:
                self.sample_counter.unregister_player(self.player_id)
                debug_print(f"Player {self.player_id} finished processing")

        # After the loop, write the occluded vertices to the shared text storage
        new_bytes = self.sts.write(config_obj.hash, "OccludedVertices", self.occluded_vertices)

        # After the loop, write the final tracks to storage
        self.save_coupling_signal(storage_engine)

    def _get_modal_t60(self, config_obj: Any) -> float:
        """
        Get the modal model T60 (reverberation time) for an object.

        Parameters:
        -----------
        config_obj : ObjectConfig
            Object configuration

        Returns:
        --------
        float : Maximum T60 value from the modal model (in seconds)
        """
        # Get the path to the .lib file
        modal_path = self.entity_manager.get('config').system.modal_path
        lib_name = config_obj.hash
        if config_obj.proxy_type is not False:
            lib_name = f"{config_obj.hash}_proxy_{config_obj.proxy_type}"
        lib_file = f"{modal_path}/{lib_name}.lib"

        # Parse the .lib file to get modal data
        modal_data = _parse_lib(lib_file)

        # Get T60 values array
        t60s = modal_data['t60s']

        # Return the maximum T60 (longest decay time)
        return float(np.max(t60s))

    def save_coupling_signal(self, storage_engine: StorageEngine):
        """
        Save coupling_signal tracks to the StorageEngine for the small proxy object.
        """
        config = self.entity_manager.get('config')
        sample_rate = int(config.system.sample_rate)

        for conf_obj in config.objects:
            if conf_obj.idx == self.obj_idx:
                config_obj = conf_obj

        tracks_to_save = {'coupling_signal': self.coupling_signal}

        debug_print(f"Writing coupling_signal tracks for {config_obj.name} to storage...")
        for track_name, track_data in tracks_to_save.items():
            if not np.any(track_data):
                debug_print(f"Track {track_name} for {config_obj.name} is empty, skipping.")
                continue

            storage_engine.write(collection=config.system.collection, engine='physicsEngine', audio_data=track_data, obj_idx=self.obj_idx, track_name=track_name, sample_start=0, metadata={'format': 'RAW', 'sample_rate': sample_rate, 'subtype': 'FLOAT'})
            debug_print(f"Successfully wrote synth tracks {track_name} for {config_obj.name} to storage.")
