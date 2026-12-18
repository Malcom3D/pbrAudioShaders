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

import os, sys
import re
import stat
import numpy as np
from typing import List, Tuple, Optional, Any
from dataclasses import dataclass

#from ..lib.approx2faust import Approx2Faust
from pbrAudioCommon import Approx2Faust

from pbrAudioCommon import EntityManager
from pbrAudioCommon import _load_mesh, _mesh_to_obj, _compute_rayleigh_damping, _parse_lib, _generate_stochastic_lib, _generate_physical_lib
from pbrAudioCommon import debug_print, set_debug, set_debug_prefix

@dataclass
class Pym2f:
    entity_manager: EntityManager
    mesh2faust: str = "mesh2faust"
    
    # Fallback parameters
    use_fallback: bool = True
    fallback_min_confidence: float = 0.3  # Minimum confidence to use fallback
    max_fallback_attempts: int = 6

    def __post_init__(self):
        self.config = self.entity_manager.get('config')

        set_debug(self.config.system.debug)
        set_debug_prefix(self.__class__.__name__)

        bin_dir = f"{os.path.dirname(os.path.abspath(sys.modules[Pym2f.__module__].__file__))}/../bin"
        os.environ['LD_LIBRARY_PATH'] = bin_dir
        self.mesh2faust = f"{bin_dir}/{self.mesh2faust}"
        if not os.access(self.mesh2faust, os.X_OK):
            os.chmod(self.mesh2faust, stat.S_IXUSR)
        self.cache_path = f"{self.config.system.cache_path}"
        self.modal_path = f"{self.config.system.modal_path}"
        os.makedirs(f"{self.cache_path}/obj", exist_ok=True)
        os.makedirs(f"{self.modal_path}", exist_ok=True)
        
        # Initialize fallback components
        self.approx2faust = Approx2Faust()

    def compute(self, obj_idx: int, expos: List[int] = None, n_modes: int = None) -> None:
        """
        Compute modal model with fallback mechanism.
        
        Tries mesh2faust first, then falls back to approximate modal model
        if the result is invalid or fails.
        """
        # Extract object configuration
        config_obj = None
        vertices = None
        normals = None
        faces = None
        
        for config_obj_item in self.config.objects:
            if config_obj_item.idx == obj_idx:
                config_obj = config_obj_item
                vertices, normals, faces = _load_mesh(config_obj, 0)
                items = os.listdir(config_obj.obj_path)
                filenames = sorted(items)
                for filename in filenames:
                    if filename.endswith('.npz'):
                        obj_file = f"{self.cache_path}/obj/{filename.removesuffix('npz') + 'obj'}"
                        mesh_obj = _mesh_to_obj(vertices, normals, faces, obj_file, config_obj.resonance)
                        break

                young_modulus = config_obj.acoustic_shader.young_modulus
                poisson_ratio = config_obj.acoustic_shader.poisson_ratio
                density = config_obj.acoustic_shader.density
                damping = config_obj.acoustic_shader.damping if not config_obj.acoustic_shader.damping == None else 0.02
                minmode = config_obj.acoustic_shader.low_frequency
                maxmode = config_obj.acoustic_shader.high_frequency
                expos = expos if expos is not None else [n for n in range(vertices.shape[0])]
                output_name = f"{config_obj.hash}"

        n_modes = n_modes or self.config.system.modal_modes
        success = False
        file_names = []
        
        for attempt in range(self.max_fallback_attempts + 1):
            # Early exit if modal lib exist
            early_exit = False
            debug_print(f"Pym2f: Searching modal_lib for {config_obj.name} modal model")
            success, file_names = self._try_modal_lib_exist(config_obj, n_modes)
            if success:
                early_exit = True
                break

            if attempt == 0:
                # First attempt: use mesh2faust
                debug_print(f"Pym2f: Attempting mesh2faust for {config_obj.name} (attempt {attempt})")
                success, file_names = self._try_mesh2faust(config_obj, vertices, normals, faces, obj_file, young_modulus, poisson_ratio, density, damping, minmode, maxmode, expos, n_modes, output_name)
            elif attempt == 1:
                try:
                    # Second attempt: use mesh2faust without min max modal frequency 
                    debug_print(f"Pym2f: Attempting mesh2faust for {config_obj.name} without min-max modal frequency limit (attempt {attempt})")
                    minmode = self.config.system.lowest_frequency
                    maxmode = self.config.system.higher_frequency
                    success, file_names = self._try_mesh2faust(config_obj, vertices, normals, faces, obj_file, young_modulus, poisson_ratio, density, damping, minmode, maxmode, expos, n_modes, output_name)
                except:
                    success = False
            elif attempt == 2 and not config_obj.static:
                try:
                    # Third attempt: use mesh2faust with obj from random frame
                    debug_print(f"Pym2f: Attempting mesh2faust on random frame for {config_obj.name} (attempt {attempt})")
                    minmode = config_obj.acoustic_shader.low_frequency
                    maxmode = config_obj.acoustic_shader.high_frequency
                    rand_frame = np.random.randint(1,int(re.findall(r'\d+', filenames[-2])[-1]))
                    rand_vertices, rand_normals, rand_faces = _load_mesh(config_obj, rand_frame)
                    mesh_obj = _mesh_to_obj(rand_vertices, rand_normals, rand_faces, obj_file, config_obj.resonance)
                    success, file_names = self._try_mesh2faust(config_obj, rand_vertices, rand_normals, rand_faces, obj_file, young_modulus, poisson_ratio, density, damping, minmode, maxmode, expos, n_modes, output_name)
                except:
                    success = False
            elif attempt == 3 and not config_obj.static:
                try:
                    # Fourth attempt: use mesh2faust with obj from random frame without min max modal frequency
                    debug_print(f"Pym2f: Attempting mesh2faust on random frame for {config_obj.name} without min-max modal frequency limit (attempt {attempt})")
                    rand_frame = np.random.randint(1,int(re.findall(r'\d+', filenames[-2])[-1]))
                    rand_vertices, rand_normals, rand_faces = _load_mesh(config_obj, rand_frame)
                    mesh_obj = _mesh_to_obj(rand_vertices, rand_normals, rand_faces, obj_file, config_obj.resonance)
                    minmode = self.config.system.lowest_frequency
                    maxmode = self.config.system.higher_frequency
                    success, file_names = self._try_mesh2faust(config_obj, rand_vertices, rand_normals, rand_faces, obj_file, young_modulus, poisson_ratio, density, damping, minmode, maxmode, expos, n_modes, output_name)
                except:
                    success = False
            else:
                # Fallback: use approximate model from approx2faust
                if self.use_fallback:
                    debug_print(f"Pym2f: Attempting Approx2Faust fallback for {config_obj.name} (attempt {attempt})")
                    minmode = config_obj.acoustic_shader.low_frequency
                    maxmode = config_obj.acoustic_shader.high_frequency
                    success, file_names = self._try_fallback(config_obj, vertices, faces, obj_file, young_modulus, poisson_ratio, density, damping, minmode, maxmode, expos, n_modes, output_name)
                    if not success:
                        debug_print(f"Pym2f: Attempting Approx2Faust fallback for {config_obj.name} without min-max modal frequency limit (attempt {attempt})")
                        minmode = self.config.system.lowest_frequency
                        maxmode = self.config.system.higher_frequency
                        success, file_names = self._try_fallback(config_obj, vertices, faces, obj_file, young_modulus, poisson_ratio, density, damping, minmode, maxmode, expos, n_modes, output_name)
                        if not success:
                            debug_print(f"Pym2f: Attempting Analytical Approximation fallback for {config_obj.name} (attempt {attempt})")
                            minmode = config_obj.acoustic_shader.low_frequency
                            maxmode = config_obj.acoustic_shader.high_frequency
                            success, file_names = self._mid_fallback(config_obj, vertices, faces, obj_file, young_modulus, poisson_ratio, density, damping, minmode, maxmode, expos, n_modes, output_name)
                            if not success:
                                debug_print(f"Pym2f: Attempting Stochastic Approximation modal model as end fallback for {config_obj.name} (attempt {attempt})")
                                # End fallback to stochastic lib generation
                                minmode = config_obj.acoustic_shader.low_frequency
                                maxmode = config_obj.acoustic_shader.high_frequency
                                success, file_names = self._end_fallback(config_obj=config_obj, output_name=output_name, minmode=minmode, maxmode=maxmode, n_vertex=vertices.shape[0], n_modes=n_modes, young_modulus=young_modulus, poisson_ratio=poisson_ratio, density=density, damping=damping, resonance=config_obj.resonance)

            if success:
                break
        
        if not success:
            raise RuntimeError(f"Pym2f: Failed to generate modal model for {config_obj.name} after {self.max_fallback_attempts + 1} attempts")
        
        # Post-process generated files
        if not early_exit:
            self._post_process_files(file_names, output_name, config_obj)

    def _try_modal_lib_exist(self, config_obj: Any, n_modes: int = None):
        """
        Try to find modal model in modal_lib.

        Returns:
            (success, file_names)
        """
        filenames = [f for f in os.listdir(self.modal_path) if f.startswith(config_obj.hash)]
        if len(filenames) == 0:
            return False, []

        # do not validate modal model in modal_lib
        if f"{config_obj.hash}.lib" in filenames:
            file_names = [f"{config_obj.hash}.lib"]
            if config_obj.resonance:
                if f"{config_obj.hash}_resonance.lib" in filenames:
                    debug_print(f"Pym2f modal_lib search: modal and resonance file found for {config_obj.name}, skipping modal model generation.")
                    file_names += [f"{config_obj.hash}_resonance.lib"]
                    return True, file_names
                else:
                    debug_print(f"Pym2f modal_lib search: resonance file not found for {config_obj.name}, attempting generation.")
                    return False, []
            else:
                debug_print(f"Pym2f modal_lib search: modal file found for {config_obj.name}, skipping modal model generation.")
                return True, file_names
        debug_print(f"Pym2f modal_lib search: modal files not found for {config_obj.name}, attempting generation.")
        return False, []

#        if f"{config_obj.hash}.lib" in filenames:
#            if self._validate_lib_file(f"{self.modal_path}/{config_obj.hash}.lib"):
#                file_names = [f"{config_obj.hash}.lib"]
#                if config_obj.resonance:
#                    if f"{config_obj.hash}_resonance.lib" in filenames:
#                        if self._validate_lib_file(f"{self.modal_path}/{config_obj.hash}_resonance.lib"):
#                            debug_print(f"Pym2f modal_lib search: modal and resonance file found for {config_obj.name}, skipping modal model generation.")
#                            file_names += [f"{config_obj.hash}_resonance.lib"]
#                            return True, file_names
#                        else:
#                            return False, []
#                            debug_print(f"Pym2f modal_lib search: resonance file validation failed for {config_obj.name} resonance, attempting generation.")
#                    else:
#                        debug_print(f"Pym2f modal_lib search: resonance file not found for {config_obj.name}, attempting generation.")
#                        return False, []
#                else:
#                    debug_print(f"Pym2f modal_lib search: modal file found for {config_obj.name}, skipping modal model generation.")
#                    return True, file_names
#            else:
#                debug_print(f"Pym2f modal_lib search: modal file validation failed for {config_obj.name}, attempting generation.")
#                return False, []
#        else:
#            debug_print(f"Pym2f modal_lib search: modal file not found for {config_obj.name}, attempting generation.")
#            return False, []

    def _try_mesh2faust(self, config_obj, vertices, normals, faces, obj_file, young_modulus, poisson_ratio, density, damping, minmode, maxmode, expos, n_modes, output_name) -> Tuple[bool, List[str]]:
        """
        Try to generate modal model using mesh2faust.
        
        Returns:
            (success, file_names)
        """
        cmd = f"{self.mesh2faust} "
        
        if not young_modulus == None and not poisson_ratio == None and not density == None:
            alpha_rayleigh, beta_rayleigh = _compute_rayleigh_damping(minmode, maxmode, damping)
            cmd += f"--material {young_modulus} {poisson_ratio} {density} {alpha_rayleigh} {beta_rayleigh} "
        
        if not minmode == None:
            cmd += f"--minmode {minmode} "
        if not maxmode == None:
            cmd += f"--maxmode {maxmode} "
        if not expos == None:
            verts = ''
            for pos in expos:
                verts += f"{pos} "
            cmd += f"--expos {verts} "

        cmd += f"--showfreqs"
        exit_code = os.system(f"{cmd} --name {output_name} --nsynthmodes {n_modes} --infile {obj_file}")
        
        file_names = []
        if exit_code == 0:
            file_names.append(f"{output_name}.lib")
            
            # Validate the generated lib file
            if self._validate_lib_file(f"{output_name}.lib"):
                # Handle resonance
                if config_obj.resonance:
                    resonance_obj_file = f"{obj_file.removesuffix('.obj')}_resonance.obj"
                    if os.path.exists(resonance_obj_file):
                        exit_code = os.system(f"{cmd} --name {output_name}_resonance --nsynthmodes {config_obj.resonance_modes} --infile {resonance_obj_file}")
                    if not exit_code == 0 or not os.path.exists(resonance_obj_file):
                        exit_code = os.system(f"{cmd} --name {output_name}_resonance --nsynthmodes {config_obj.resonance_modes} --infile {obj_file}")
                    if exit_code == 0:
                        file_names.append(f"{output_name}_resonance.lib")
                    else:
                        debug_print(f"Pym2f: Warning - - resonance model generation failed for {output_name}")
                
                return True, file_names
        
        # Clean up failed output
        for fn in [f"{output_name}.lib", f"{output_name}_resonance.lib"]:
            if os.path.exists(fn):
                os.remove(fn)
        
        return False, []

    def _try_fallback(self, config_obj, vertices, faces, obj_file, young_modulus, poisson_ratio, density, damping, minmode, maxmode, expos, n_modes, output_name) -> Tuple[bool, List[str]]:
        """
        Generate modal model using approximated voxel mesh geometry.
        
        Returns:
            (success, file_names)
        """
        # Estimate voxel size from extents
        min_coords = np.min(vertices, axis=0)
        max_coords = np.max(vertices, axis=0)
        extents = max_coords - min_coords
        # Use 1/20 of the largest extent with a floor of 0.001 if larger than voxel_size else voxel_size
        extents_max = float(np.max(extents))
        voxel_size = max(extents_max / 20.0, 0.001)
        voxel_size = float(max(voxel_size, self.config.system.voxel_size))
        
        modal_params = self.approx2faust.compute(
            vertices=vertices,
            faces=faces,
            young_modulus=young_modulus if young_modulus else 1e9,
            poisson_ratio=poisson_ratio if poisson_ratio else 0.3,
            density=density if density else 1000.0,
            damping=damping if damping else 0.02,
            min_freq=minmode if minmode else 20.0,
            max_freq=maxmode if maxmode else 20000.0,
            system_min_freq=self.config.system.lowest_frequency,
            system_max_freq=self.config.system.higher_frequency,
            n_modes=n_modes,
            voxel_size=voxel_size
        )
        
        # Generate Faust .lib file
        lib_content = self.approx2faust.to_faust_lib(obj_name=config_obj.name, modal_params=modal_params, output_name=output_name, min_freq=minmode if minmode else 20.0, max_freq=maxmode if maxmode else 20000.0)

        if lib_content is None:
            return False, []
        
        # Save the .lib file
        lib_file = f"{output_name}.lib"
        with open(lib_file, 'w') as f:
            f.write(lib_content)
        
        file_names = [lib_file]
        
        # Validate the generated file
        if not self._validate_lib_file(lib_file):
            debug_print(f"Pym2f fallback: Generated lib file validation failed for {config_obj.name}")
            os.remove(lib_file)
            return False, []
        
        # Handle resonance if requested
        if config_obj.resonance:
            resonance_params = self.approx2faust.compute(
                vertices=vertices,
                faces=faces,
                young_modulus=young_modulus if young_modulus else 1e9,
                poisson_ratio=poisson_ratio if poisson_ratio else 0.3,
                density=density if density else 1000.0,
                damping=damping if damping else 0.02,
                min_freq=minmode if minmode else 20.0,
                max_freq=maxmode if maxmode else 20000.0,
                system_min_freq=self.config.system.lowest_frequency,
                system_max_freq=self.config.system.higher_frequency,
                n_modes=config_obj.resonance_modes,
                voxel_size=voxel_size
            )
            
            resonance_content = self.approx2faust.to_faust_lib(
                obj_name=config_obj.name,
                modal_params=resonance_params,
                output_name=f"{output_name}_resonance",
                min_freq=minmode if minmode else 5.0,
                max_freq=maxmode if maxmode else 24000.0
            )
            
            resonance_file = f"{output_name}_resonance.lib"
            with open(resonance_file, 'w') as f:
                f.write(resonance_content)
            
            file_names.append(resonance_file)
        
        debug_print(f"Pym2f fallback: Successfully generated approximate modal model for {config_obj.name}")
        return True, file_names

    def _mid_fallback(self, config_obj, vertices, faces, obj_file, young_modulus, poisson_ratio, density, damping, minmode, maxmode, expos, n_modes, output_name) -> Tuple[bool, List[str]]:
        """ 
        Generate modal model using analytical approximations .
            
        Returns:
            (success, file_names)
        """
        lib_content = _generate_physical_lib(config_obj.name, vertices, faces, obj_file, young_modulus, poisson_ratio, density, damping, minmode, maxmode, expos, output_name, n_modes)
        lib_file = f"{output_name}.lib"
        with open(lib_file, 'w') as f:
            f.write(lib_content)

        file_names = [lib_file]

        # Validate the generated file
        if not self._validate_lib_file(lib_file):
            debug_print(f"Pym2f MidFallback: Generated lib file validation failed for {config_obj.name}")
            os.remove(lib_file)
            return False, []

        # Handle resonance if requested
        if config_obj.resonance:
            n_modes = config_obj.resonance_modes
            resonance_file = f"{output_name}_resonance.lib"
            resonance_content = _generate_physical_lib(config_obj.name, vertices, faces, obj_file, young_modulus, poisson_ratio, density, damping, minmode, maxmode, expos, output_name, n_modes)
            with open(resonance_file, 'w') as f:
                f.write(resonance_content)

            file_names.append(resonance_file)

        debug_print(f"Pym2f MidFallback: Successfully generated analytical approximate modal model for {config_obj.name}")
        return True, file_names


    def _end_fallback(self, config_obj: Any, output_name: str, minmode: float, maxmode: float, n_vertex: int = None, n_modes: int = None, young_modulus: float = None, poisson_ratio: float = None, density: float = None, damping: float = None, resonance: bool = False) -> Tuple[bool, List[str]]:
        """
        Generate modal model using stochastic approximations.

        Returns:
            (success, file_names)
        """
        lib_content = _generate_stochastic_lib(obj_name=config_obj.name, output_name=output_name, min_freq=minmode, max_freq=maxmode, n_expos=n_vertex, n_modes=n_modes, young_modulus=young_modulus, poisson_ratio=poisson_ratio, density=density, damping=damping)
        lib_file = f"{output_name}.lib"
        with open(lib_file, 'w') as f:
            f.write(lib_content)

        file_names = [lib_file]

        # Validate the generated file
        if not self._validate_lib_file(lib_file):
            debug_print(f"Pym2f EndFallback: Generated lib file validation failed for {config_obj.name}")
            os.remove(lib_file)
            return False, []

        # Handle resonance if requested
        if resonance:
            resonance_file = f"{output_name}_resonance.lib"
            with open(resonance_file, 'w') as f:
                f.write(lib_content)
            
            file_names.append(resonance_file)

        debug_print(f"Pym2f EndFallback: Successfully generated stochastic approximate modal model for {config_obj.name}")
        return True, file_names

    def _validate_lib_file(self, lib_file: str) -> bool:
        """
        Validate modal data in generated .lib file.
        
        Checks:
        - File exists and is non-empty
        - Contains modeFreqsUnscaled with valid values
        - Contains modesGains waveform with valid values
        - No NaN or Inf values
        - Reasonable frequency range
        """
        if not os.path.exists(lib_file):
            debug_print(f"Pym2f validation: File {lib_file} does not exist")
            return False
        
        file_size = os.path.getsize(lib_file)
        if file_size == 0:
            debug_print(f"Pym2f validation: File {lib_file} is empty")
            return False
        
        try:
            with open(lib_file, 'r') as f:
                content = f.read()
        except Exception as e:
            debug_print(f"Pym2f validation: Cannot read {lib_file}: {e}")
            return False
        
        # Check for essential content
        if 'modeFreqsUnscaled' not in content:
            debug_print(f"Pym2f validation: {lib_file} missing modeFreqsUnscaled")
            return False
        
        if 'modesT60s' not in content:
            debug_print(f"Pym2f validation: {lib_file} missing modesT60s")
            return False
        
        if 'modesGains' not in content:
            debug_print(f"Pym2f validation: {lib_file} missing modesGains")
            return False
        
        # Check for NaN or Inf in the content
        if 'nan' in content.lower() or '-nan' in content.lower() or 'inf' in content.lower():
            debug_print(f"Pym2f validation: {lib_file} contains NaN or Inf values")
            return False
        
        # Extract and validate frequencies
        freq_validated, gains_validated = (False for _ in range(2))

        try:
            modal_data = _parse_lib(lib_file)
        except Exception as e:
            return (freq_validated and gains_validated)

        # Check for reasonable frequency range
        if len(modal_data['frequencies']) == 0:
            debug_print(f"Pym2f validation: {lib_file} has zero modal frequencies")
            freq_validated = False
        elif max(modal_data['frequencies']) < 1.0 or min(modal_data['frequencies']) < 0:
            debug_print(f"Pym2f validation: {lib_file} has unreasonable frequencies")
            freq_validated = False
        else:
            freq_validated = True

        # Check for reasonable gains
        if len(modal_data['gains']) == 0:
            debug_print(f"Pym2f validation: {lib_file} has zero modal gains")
            gains_validated = False
        elif np.any(np.isnan(modal_data['gains'])) or np.any(np.isinf(modal_data['gains'])):
            debug_print(f"Pym2f validation: {lib_file} has unreasonable gains")
            gains_validated = False
        else:
            gains_validated = True
        
        return (freq_validated and gains_validated)

    def _post_process_files(self, file_names: List[str], output_name: str, config_obj) -> None:
        """
        Post-process generated .lib files.
        
        - quality filtering and fixing mode frequencies and T60 value
        - Remove import(stdfaust.lib) statements
        - Move files to cache directory
        """
        for file_name in file_names:
            if not os.path.exists(file_name):
                debug_print(f"Pym2f: Warning - {file_name} not found for post-processing")
                continue
            
            with open(file_name, 'r') as file:
                data = file.read()
            
            # Remove import statements to avoid dependency issues
            data = data.replace('import(', '//import(')

            # Replace object hash for object name
            data = data.replace(config_obj.hash, config_obj.name)
            
            dest_path = f"{self.modal_path}/{file_name}"
            with open(dest_path, 'w') as file:
                file.write(data)

            debug_print(f"Pym2f: Saved {file_name} to {dest_path}")

