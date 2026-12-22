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

import numpy as np
from typing import Any, List, Tuple, Dict, Optional
from dataclasses import dataclass, field 

from pbrAudioCommon import EntityManager
from pbrAudioCommon import get_shared_text_storage
from pbrAudioCommon import ScoreEvent, ScoreTrack
from pbrAudioCommon import debug_print, set_debug, set_debug_prefix

@dataclass
class SharedDataUploader:
    entity_manager: EntityManager

    def __post_init__(self):
        config = self.entity_manager.get('config')

        set_debug(config.system.debug)
        set_debug_prefix(self.__class__.__name__)

        # Get list of all frame and interframe @sample_rate
        trajectories = self.entity_manager.get('trajectories')
        frames = np.array([])
        for t_idx in trajectories.keys():
            self.frames = np.unique(np.sort(np.concatenate((trajectories[t_idx].get_x(), frames))))

        # Initialize the Shared Text Storage
        shared_path = config.storage.shared_storage.shared_path
        self.sts = get_shared_text_storage(root=shared_path)

    def occluded_vertices(self, obj_idx = int):
        # Get per-object occluded verices list
        config = self.entity_manager.get('config')
        for conf_obj in config.objects:
            if conf_obj.idx == obj_idx:
                break

        score_tracks = self.entity_manager.get('score_tracks')
        task_list = []
        for idx in score_tracks.keys():
            if score_tracks[idx].obj_idx == obj_idx and score_tracks[idx].is_final:
                debug_print('_collect_occluded_vertices_for_object', 'obj_idx', obj_idx, 'conf_obj.hash', conf_obj.hash)
                self._collect_occluded_vertices_for_object(conf_obj.hash, score_tracks[idx])

    def _collect_occluded_vertices_for_object(self, obj_hash, score_track):
        occluded_vertices = {}
        for event in score_track.events:
            for frame_idx in self.frames:
                frame_idx = int(frame_idx)
                event_type, occluded_vertex, input_force, _, _, _ = event.get_event_at_sample(frame_idx)
                debug_print('event.get_event_at_sample', 'frame_idx', frame_idx, 'event_type', event_type, 'input_force', input_force)
                if event_type in [1,2,3,4]:
                    if frame_idx in occluded_vertices.keys():
                        occluded_vertices[frame_idx] += occluded_vertex
                    else:
                        occluded_vertices[frame_idx] = occluded_vertex
        new_bytes = self.sts.write(obj_hash, "OccludedVertices", occluded_vertices)

    def modal_model(self):
        # Upload modal model
        pass
