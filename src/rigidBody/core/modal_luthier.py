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
from typing import Any, List, Tuple, Dict, Optional
from dataclasses import dataclass, field

from pbrAudioCommon import EntityManager
from pbrAudioCommon import debug_print, set_debug, set_debug_prefix

from ..lib.rigidbody_synth import RigidBodySynth
from ..lib.resonance_synth import ResonanceSynth

@dataclass
class ModalLuthier:
    entity_manager: EntityManager

    def __post_init__(self):
        config = self.entity_manager.get('config')

        set_debug(config.system.debug)
        set_debug_prefix(self.__class__.__name__)

        self.connected_buffer = self.entity_manager.get('connected_buffer')
        self.modal_path = config.system.modal_path

    def compute(self, obj_idx: int) -> None:
        config = self.entity_manager.get('config')
        sample_rate = config.system.sample_rate

        self.connected_buffer.add_obj(obj_idx)

        for conf_obj in config.objects:
            if conf_obj.idx == obj_idx:
                config_obj = conf_obj

        obj_name = config_obj.name
        obj_hash = config_obj.hash
        if config_obj.proxy_type is not False:
            if config_obj.proxy_type in [0,1,2] and config.system.enable_proxy_synth:
                debug_print(obj_name, 'use small proxy synth, skipping...')
                return
            else:
                obj_name = f"{obj_hash}_proxy_{config_obj.proxy_type}"

        modal_vertices = self.entity_manager.get('modal_vertices')
        vertex_list = np.array([])
        connected_area = 0
        for idx in modal_vertices.keys():
            if modal_vertices[idx].obj_idx == obj_idx:
                vertex_list = modal_vertices[idx].get_vertices()
                if isinstance(config_obj.connected, np.ndarray):
                    connected_area = modal_vertices[idx].connected_area

        debug_print('ModalLuthier: init ', obj_name, 'RigidBodySynth')
        rigidbody_synth = RigidBodySynth(entity_manager=self.entity_manager, obj_idx=obj_idx, modal_lib=f"{self.modal_path}/{obj_hash}.lib", vertex_list=vertex_list, sample_rate=sample_rate)
        self.entity_manager.register('rigidbody_synth', rigidbody_synth)
        debug_print('ModalLuthier: ', obj_name, 'RigidBodySynth registered')

        debug_print('ModalLuthier: init ', obj_name, 'ResonanceSynth')
        if not connected_area == 0:
            contact_area_scale = connected_area * len(vertex_list)
            resonance_synth = ResonanceSynth(entity_manager=self.entity_manager, obj_idx=obj_idx, modal_lib=f"{self.modal_path}/{obj_hash}.lib", sample_rate=sample_rate, contact_area_scale=contact_area_scale)
            self.entity_manager.register('resonance_synth', resonance_synth)
            debug_print('ModalLuthier: ', obj_name, 'Connected ResonanceSynth registered')
        elif config_obj.resonance:
            resonance_synth = ResonanceSynth(entity_manager=self.entity_manager, obj_idx=obj_idx, modal_lib=f"{self.modal_path}/{obj_hash}_resonance.lib", sample_rate=sample_rate)
            self.entity_manager.register('resonance_synth', resonance_synth)
            debug_print('ModalLuthier: ', obj_name, 'ResonanceSynth registered')

