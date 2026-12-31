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
class ModalPlayer:
    entity_manager: EntityManager
    obj_idx: int
    player_id: int = None
#    score: List = field(default_factory=list)

    def __post_init__(self):
        config = self.entity_manager.get('config')

        set_debug(config.system.debug)
        set_debug_prefix(self.__class__.__name__)

        debug_print('ModalPlayer init: ', self.obj_idx)
        debug_print('ModalPlayer sample_counter: ', self.obj_idx)

        # get the sample counter
        self.sample_counter = self.entity_manager.get('sample_counter')

        # Initialize the Shared Text Storage
        shared_path = config.storage.shared_storage.shared_path
        self.sts = get_shared_text_storage(root=shared_path)

        # read self.frames_at_sample_rate from the shared text storage
        frames_at_sample_rate = self.sts.read('AcousticRender', "frames@sample_rate")
        self.frames_at_sample_rate = frames_at_sample_rate['frames']

#        self.score_path = f"{config.system.cache_path}/score"
#        self.output_dir = f"{config.system.cache_path}/modal_player"
#        os.makedirs(self.output_dir, exist_ok=True)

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
        
#        self.synth_track = np.zeros(self.sample_counter.total_samples)
        self.occluded_vertices = {}
        self.rigidbody_synth_track = np.zeros(self.sample_counter.total_samples)
        self.resonance_synth_track = np.zeros(self.sample_counter.total_samples)
        self.sliding_synth_track = np.zeros(self.sample_counter.total_samples)
        self.scraping_synth_track = np.zeros(self.sample_counter.total_samples)
        self.rolling_synth_track = np.zeros(self.sample_counter.total_samples)

        for conf_obj in config.objects:
            if conf_obj.idx == self.obj_idx:
                config_obj = conf_obj
                # Get modal model T60 times for both objects
                debug_print('Get modal model T60 times for both objects', self.obj_idx)
                t60_obj = self._get_modal_t60(config_obj)
                # Calculate samples based on T60 (reverberation time)
                # We want to capture the full decay of the modal response
                self.t60_samples = int(t60_obj * spsf)

                sample_indices = []
#                debug_print('ModalPlayer get rigidbody_synth: ', self.obj_idx)
                rigidbody_synth = self.entity_manager.get('rigidbody_synth')
#                debug_print('ModalPlayer get resonance_synth: ', self.obj_idx)
                resonance_synth = self.entity_manager.get('resonance_synth')
                for rb_key in rigidbody_synth.keys():
                    if rigidbody_synth[rb_key].obj_idx == self.obj_idx:
                        self.rigidbody_synth = rigidbody_synth[rb_key]
                        break
                for re_key in resonance_synth.keys():
                    if resonance_synth[re_key].obj_idx == self.obj_idx:
                        self.resonance_synth = resonance_synth[re_key]
                        break
#                debug_print('ModalPlayer get score_tracks: ', self.obj_idx)
                score_tracks = self.entity_manager.get('score_tracks')
                for idx in score_tracks.keys():
                    if score_tracks[idx].obj_idx == self.obj_idx and score_tracks[idx].is_final:
                        self.score = score_tracks[idx]

        # Register with sample counter
        debug_print('Register with sample counter', self.obj_idx)
        self.sample_counter.register_player(self.player_id)
        debug_print('ModalPlayer init end: ', self.obj_idx)
        debug_print('ModalPlayer t60: ', self.t60_samples)

    def compute(self, storage_engine: StorageEngine) -> None:
        """Non-blocking version that works with Blender."""
        config = self.entity_manager.get('config')

        fps = config.system.fps
        fps_base = config.system.fps_base
        subframes = config.system.subframes
        sample_rate = config.system.sample_rate
        sfps = ( fps / fps_base ) * subframes # subframes per seconds

        for conf_obj in config.objects:
            if conf_obj.idx == self.obj_idx:
                config_obj = conf_obj

#        sound_path = f"{config.system.cache_path}/audio_force"
        if config.system.enable_noise_enhancement:
#            self.sliding_sound, self.scraping_sound, self.rolling_sound = self._load_sound_tracks(sound_path, config_obj.name)
            self.sliding_sound, self.scraping_sound, self.rolling_sound = self._load_sound_tracks(storage_engine=storage_engine, config_obj=config_obj)
#            debug_print('self.sliding_sound', self.sliding_sound.shape, np.count_nonzero(self.sliding_sound), 'self.scraping_sound', self.scraping_sound.shape, np.count_nonzero(self.scraping_sound), 'self.rolling_sound', self.rolling_sound.shape, np.count_nonzero(self.rolling_sound))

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

        debug_print('ModalPlayer compute: ', self.obj_idx)
        t60_empty, old_sample_idx = (0 for _ in range(2))
        sample_idx = self.sample_counter.get_current()
    
        # Register a callback that will be called when all players are ready
        def on_all_ready():
            """Called when all players have called ready() for the current sample."""
            nonlocal sample_idx, old_sample_idx, t60_empty

            # init var for the current sample
            rigidbody_output, resonance_output = (0 for _ in range(2))
            if config.system.enable_noise_enhancement:
                sliding_output, scraping_output, rolling_output = (0 for _ in range(3))
            rigidbody_buffers = [0 for _ in range(7)]
            coupling_force = [0 for _ in range(7)]
            for synth_type in range(7):
                rigidbody_buffers[synth_type] = self.rigidbody_synth.connected_buffer.read_for_obj(self.obj_idx, synth_type)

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
                            if config_obj.resonance or isinstance(config_obj.connected, np.ndarray):
                                resonance_output += self.resonance_synth.process(synth_type, vertex_ids, input_force, contact_area, coupling_data)
                            input_signal = input_force + rigidbody_buffers[synth_type]
                            coupling_force[synth_type] += coupling_data * input_force
#                            debug_print('sample_idx', sample_idx, 'in self.frames_at_sample_rate and not input_signal', input_signal, '== 0.0:')
                            if sample_idx in self.frames_at_sample_rate and not input_signal == 0.0:
                                debug_print('occluded_vertices', sample_idx, len(vertex_ids), type(vertex_ids))
                                self.occluded_vertices[sample_idx] = list(dict.fromkeys(self.occluded_vertices.get(sample_idx, []) + vertex_ids))
                            rigidbody_output += self.rigidbody_synth.process(synth_type, vertex_ids, input_signal, contact_area, coupling_data)
#                     t60_empty = 0
                    # Sound decay
                    else:
#                        if t60_empty < self.t60_samples:
                        for event_type in [1,2,3,4]:
#                            value = self.rigidbody_synth.connected_buffer.objs_buffer[self.obj_idx][event_type]
#                            if not value == 0:
                            if not rigidbody_buffers[event_type] == 0:
                                input_signal = input_force + rigidbody_buffers[event_type]
                                if sample_idx in self.frames_at_sample_rate and not input_signal == 0.0:
                                    debug_print('occluded_vertices', sample_idx, len(vertex_ids), type(vertex_ids))
                                    self.occluded_vertices[sample_idx] = list(dict.fromkeys(self.occluded_vertices.get(sample_idx, []) + vertex_ids))
                                rigidbody_output += self.rigidbody_synth.process(event_type, vertex_ids, input_signal, contact_area, coupling_data)
                                if config_obj.resonance or isinstance(config_obj.connected, np.ndarray):
                                    value = self.resonance_synth.connected_buffer.objs_buffer[self.obj_idx][event_type]
                                    if not value == 0:
                                        resonance_output += self.resonance_synth.process(event_type, vertex_ids, input_force, contact_area, coupling_data)
#                                t60_empty += 1
                    # Noise
                    if not contact_area == 0 and config.system.enable_noise_enhancement:
                        if synth_type in [2,3] and config.system.enable_noise_enhancement:
                            scraping_output += self.scraping_sound[sample_idx] * contact_area
                            sliding_output += self.sliding_sound[sample_idx] * contact_area
                        if synth_type == 4 and config.system.enable_noise_enhancement:
                            rolling_output += self.rolling_sound[sample_idx] * contact_area
                    # Non-contact synthesis
                    elif synth_type in [0,6]: # ToDo: add non-contact sound synth for type == 0
                        for event_type in [1,2,3,4]:
#                            value = self.rigidbody_synth.connected_buffer.objs_buffer[self.obj_idx][event_type]
#                            if not value == 0:
                            if not rigidbody_buffers[event_type] == 0:
                                input_signal = input_force + rigidbody_buffers[event_type]
                                if sample_idx in self.frames_at_sample_rate and not input_signal == 0.0:
                                    debug_print('occluded_vertices', sample_idx, len(vertex_ids), type(vertex_ids))
                                    self.occluded_vertices[sample_idx] = list(dict.fromkeys(self.occluded_vertices.get(sample_idx, []) + vertex_ids))
                                rigidbody_output += self.rigidbody_synth.process(event_type, vertex_ids, input_signal, contact_area, coupling_data)
                                if config_obj.resonance or isinstance(config_obj.connected, np.ndarray):
                                    value = self.resonance_synth.connected_buffer.objs_buffer[self.obj_idx][event_type]
                                    if not value == 0:
                                        resonance_output += self.resonance_synth.process(event_type, vertex_ids, input_force, contact_area, coupling_data)

                    if other_obj_idx is not None:
                        self.rigidbody_synth.connected_buffer.write_to_obj(int(other_obj_idx), synth_type, coupling_force[synth_type])

                    self.rigidbody_synth_track[sample_idx] += rigidbody_output if not np.isnan(rigidbody_output) else 0
                    self.resonance_synth_track[sample_idx] += resonance_output if not np.isnan(resonance_output) else 0
                    if config.system.enable_noise_enhancement:
                        self.sliding_synth_track[sample_idx] += sliding_output if not np.isnan(sliding_output) else 0
                        self.scraping_synth_track[sample_idx] += scraping_output if not np.isnan(scraping_output) else 0
                        self.rolling_synth_track[sample_idx] += rolling_output if not np.isnan(rolling_output) else 0
        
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
        self.save_synth_tracks(storage_engine)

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

    def save_synth_tracks(self, storage_engine: StorageEngine):
        """
        Save individual tracks to the StorageEngine.
        """
        config = self.entity_manager.get('config')
        sample_rate = int(config.system.sample_rate)

        for conf_obj in config.objects:
            if conf_obj.idx == self.obj_idx:
                config_obj = conf_obj

        tracks_to_save = {
            'rigidbody': self.rigidbody_synth_track,
            'resonance': self.resonance_synth_track,
        }

        if config.system.enable_noise_enhancement:
            tracks_to_save.update({
                'sliding': self.sliding_synth_track,
                'scraping': self.scraping_synth_track,
                'rolling': self.rolling_synth_track,
            })

        debug_print(f"Writing synth tracks for {config_obj.name} to storage...")
        for track_name, track_data in tracks_to_save.items():
            if not np.any(track_data):
                debug_print(f"Track {track_name} for {config_obj.name} is empty, skipping.")
                continue
            
            storage_engine.write(collection=config.system.collection, engine='rigidBodyEngine', audio_data=track_data, obj_idx=self.obj_idx, track_name=track_name, sample_start=0, metadata={'format': 'RAW', 'sample_rate': sample_rate, 'subtype': 'FLOAT'})
            debug_print(f"Successfully wrote synth tracks {track_name} for {config_obj.name} to storage.")

    def _load_sound_tracks(self, storage_engine: StorageEngine, config_obj: Any):
        """
        Load sound tracks from the StorageEngine.
        """
        config = self.entity_manager.get('config')
        total_samples = self.sample_counter.total_samples
        collection = config.system.collection

        sliding_sound = np.zeros(total_samples, dtype=np.float32)
        scraping_sound = np.zeros(total_samples, dtype=np.float32)
        rolling_sound = np.zeros(total_samples, dtype=np.float32)

        try:
            sliding_sound_track = storage_engine.read(collection=collection, engine='physicsEngine', obj_idx=config_obj.idx, track_name='sliding_sound')
            if sliding_sound_track is not None:
                sliding_sound = sliding_sound_track.flatten()
        except Exception as e:
            debug_print(f"Could not load sliding_sound for {config_obj.name}: {e}")

        try:
            scraping_sound_track = storage_engine.read(collection=collection, engine='physicsEngine', obj_idx=config_obj.idx, track_name='scraping_sound')
            if scraping_sound_track is not None:
                scraping_sound = scraping_sound_track.flatten()
        except Exception as e:
            debug_print(f"Could not load scraping_sound for {config_obj.name}: {e}")

        try:
            rolling_sound_track = storage_engine.read(collection=collection, engine='physicsEngine', obj_idx=config_obj.idx, track_name='rolling_sound')
            if rolling_sound_track is not None:
                rolling_sound = rolling_sound_track.flatten()
        except Exception as e:
            debug_print(f"Could not load rolling_sound for {config_obj.name}: {e}")

        return sliding_sound, scraping_sound, rolling_sound

#    def save_synth_tracks(self):
#        config = self.entity_manager.get('config')
#        set_debug_prefix(self.__class__.__name__)
#        self.save_synth_track(self.rigidbody_synth_track, 'rigidbody')
#        self.save_synth_track(self.resonance_synth_track, 'resonance')
#        self.save_synth_track(self.sliding_synth_track, 'sliding')
#        self.save_synth_track(self.scraping_synth_track, 'scraping')
#        self.save_synth_track(self.rolling_synth_track, 'rolling')
#
#    def save_synth_track(self, track: np.ndarray, suffix: str):
#        """
#        Save individual tracks as WAV files.
#        Create a json multitrack project file (e.g., for Reaper, Ardour).
#        """
#        config = self.entity_manager.get('config')
#        for conf_obj in config.objects:
#            if conf_obj.idx == self.obj_idx:
#                config_obj = conf_obj
#
#        # skip if track is all zeros
#        if not np.any(track):
#            debug_print(f"Track {suffix} synth track for {config_obj.name} is empty, skipping")
#            return
#
##        # Maximize a normalized track from (-1.0, +1.0) to (float32.max and float32.min)
##        dtype_max = np.finfo(np.float32).max
##        track *= dtype_max
#
##        bit_depth = int(config.system.bit_depth)
##        file_format = config.system.file_format
#
#        sample_rate = int(config.system.sample_rate)
#        file_format = 'RAW'
#        subtype = 'FLOAT'
#        track_name = config_obj.name
#        track_file = f"{track_name}_{suffix}.raw"
#        wave_file = f"{self.output_dir}/{track_file}"
#        json_file = f"{self.output_dir}/{config_obj.name}_{suffix}.json"
#
#        # Find new_min new_max
#        new_max = np.max(track)
#        new_min = np.min(track)
#
#        # Load saved data and track from other groups
#        old_max, old_min = (0 for _ in range(2))
#        if os.path.exists(wave_file):
#            old_track, _ = sf.read(wave_file, channels=1, samplerate=sample_rate, subtype=subtype)
#            if suffix == 'rigidbody':
#                with open(json_file, 'r') as f:
#                    old_data = json.load(f)
#                    old_max = old_data['track_max']
#                    old_min = old_data['track_min']
#                # Normalize track to between -1.0 and +1.0
#                track /= np.max(abs(track))
#                # old_track - new_track ratio
#                max_ratio = new_max / old_max
#                min_ratio = new_min / old_min
#                track = (track - np.min(track)) / (np.max(track) - np.min(track)) * (max_ratio - min_ratio) + min_ratio
#            track += old_track
#            
#        project_data = {
#            'object_name': config_obj.name,
#            'sample_rate': sample_rate,
#            'file_format': file_format,
#            'bit_depth': subtype,
#            'duration': track.shape[0] / sample_rate,
#            'track_name': suffix,
#            'track_max': new_max if new_max > old_max else old_max,
#            'track_min': new_min if new_min < old_min else old_min,
#            'vertices': self.rigidbody_vertices if suffix == 'rigidbody' else [],
#            'channels': 1,
#            'position': 0.0
#        }
#
#        # Normalize track to between -1.0 and +1.0
#        if suffix == 'rigidbody':
#            track /= np.max(abs(track))
#
##        if file_format == 'RAW':
##            track_file = f"{track_name}_{suffix}.raw"
##        elif file_format == 'FLAC':
##            track_file = f"{track_name}_{suffix}.raw"
##        else:
##            track_file = f"{track_name}_{suffix}.wav"
##
##        if file_format == 'FLAC' and bit_depth in ['FLOAT', 'DOUBLE', '32']:
##            subtype = 'PCM_24'
##        elif file_format == 'FLAC' and bit_depth in ['24', '16']:
##            subtype = 'PCM_'
##            subtype += bit_depth
##        elif bit_depth in ['FLOAT', 'DOUBLE']:
##            subtype = bit_depth
##        elif bit_depth in ['32', '24', '16']:
##            subtype = 'PCM_'
##            subtype += bit_depth
#
##        # Normalize between -1.0 and 1.0 for PCM_
##        if bit_depth in ['32', '24', '16']:
##            track /= np.max(abs(track))
##            track *= int((2**int(bit_depth))/2) - 1
#            
#        sf.write(wave_file, track, sample_rate, subtype=subtype)
#        debug_print(f"Saved {track_name} tracks to {self.output_dir}")
#
#        # Save project file
#        with open(json_file, 'w') as f:
#            json.dump(project_data, f, indent=2)
#
#        debug_print(f"Created {suffix} synth track project: {json_file}")
#
#    def _load_sound_tracks(self, sound_path: str, obj_name: str):
#        sliding_sound = np.zeros(self.sample_counter.total_samples, dtype=np.float32)
#        scraping_sound = np.zeros(self.sample_counter.total_samples, dtype=np.float32)
#        rolling_sound = np.zeros(self.sample_counter.total_samples, dtype=np.float32)
#
#        if os.path.exists(f"{sound_path}/{obj_name}_sliding_sound.raw"):
#            sliding_sound += np.fromfile(f"{sound_path}/{obj_name}_sliding_sound.raw", dtype=np.float32)
#        if os.path.exists(f"{sound_path}/{obj_name}_scraping_sound.raw"):
#            scraping_sound += np.fromfile(f"{sound_path}/{obj_name}_scraping_sound.raw", dtype=np.float32)
#        if os.path.exists(f"{sound_path}/{obj_name}_rolling_sound.raw"):
#            rolling_sound += np.fromfile(f"{sound_path}/{obj_name}_rolling_sound.raw", dtype=np.float32)
#
#        return sliding_sound, scraping_sound, rolling_sound
