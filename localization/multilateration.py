import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from scipy.optimize import least_squares
from typing import Tuple, Optional
from config.config import SPEED_OF_SOUND, REFERENCE_MIC_INDEX

# Calculates actual position of sound source using timing differences between microphones.
class MultilaterationCalculator:
    # Set up the calculator with microphone positions.
    def __init__(self, mic_positions: np.ndarray, reference_mic: int = REFERENCE_MIC_INDEX,
                 speed_of_sound: float = SPEED_OF_SOUND,
                 search_margin_factor: float = 3.0,
                 tdoa_unit: str = 'seconds',
                 sample_rate: Optional[float] = None):
        self.mic_positions = np.array(mic_positions) # Microphone positions 
        self.reference_mic = reference_mic # Reference microphone index
        self.speed_of_sound = speed_of_sound # Speed of sound
        self.num_mics = len(mic_positions) # Number of microphones
        self.search_margin_factor = float(search_margin_factor) # Search margin factor
        self.tdoa_unit = str(tdoa_unit) # TDOA unit
        self.sample_rate = sample_rate # Sample rate
        
        # Need at least 3 mics for 2D positioning
        if self.num_mics < 3:
            raise ValueError("Need at least 3 mics for 2D positioning")
    
    # Calculate 2D position of sound source from timing differences between microphones.
    def calculate_position_2d(self, tdoas: np.ndarray, 
                             initial_guess: np.ndarray = None) -> Tuple[float, float, dict]:
        
        # Get reference mic position
        ref_pos = self.mic_positions[self.reference_mic]
        
        # Get positions of other microphones
        other_mics = [i for i in range(self.num_mics) if i != self.reference_mic]
        other_positions = self.mic_positions[other_mics]
        
        # Align TDOAs to match the order of other_mics and convert to range differences
        if len(tdoas) == self.num_mics:
            # Provided per-mic values (could be absolute TOAs or mixed); --> relative to reference
            tdoas = np.asarray(tdoas, dtype=float)
            tdoas_rel = tdoas - tdoas[self.reference_mic]
            tdoas_aligned = np.array([tdoas_rel[i] for i in other_mics], dtype=float) # --> relative to reference
        elif len(tdoas) == self.num_mics - 1:
            # Already relative to reference; assume ordering corresponds to other_mics
            tdoas_aligned = np.asarray(tdoas, dtype=float)
        else:
            raise ValueError(
                f"tdoas length {len(tdoas)} does not match expected N ({self.num_mics}) or N-1"
            )
        # Ensure TDOAs are in seconds
        if self.tdoa_unit == 'samples':
            if self.sample_rate is None or self.sample_rate <= 0:
                raise ValueError("sample_rate must be provided when tdoa_unit='samples'")
            tdoas_aligned = tdoas_aligned / float(self.sample_rate)
        elif self.tdoa_unit == 'seconds':
            pass
        else:
            raise ValueError("tdoa_unit must be either 'seconds' or 'samples'")
        range_differences = tdoas_aligned * self.speed_of_sound
        
        # Calculate error between predicted and measured distance differences.
        def residuals(pos):
            x, y = pos
            errors = []
            
            # Distance from source to reference microphone
            ref_dist = np.sqrt((x - ref_pos[0])**2 + (y - ref_pos[1])**2)
            
            # For each other mic, compare predicted vs measured distance difference
            for i, other_pos in enumerate(other_positions):
                other_dist = np.sqrt((x - other_pos[0])**2 + (y - other_pos[1])**2)
                predicted_diff = other_dist - ref_dist
                measured_diff = range_differences[i]
                errors.append(predicted_diff - measured_diff)
            
            return errors
        
        # Set initial guess (center of microphone array if not provided)
        if initial_guess is None:
            initial_guess = np.mean(self.mic_positions[:, :2], axis=0)
        
        # Constrain the search to a physically reasonable region around the array to avoid far-field drift
        xy_min = np.min(self.mic_positions[:, :2], axis=0)
        xy_max = np.max(self.mic_positions[:, :2], axis=0)
        # Margin based on array span --> fallback to 10m if degenerate
        span = float(np.max(xy_max - xy_min))
        margin = self.search_margin_factor * (span if span > 0 else 1.0)
        lower_bounds = (xy_min - margin).astype(float)
        upper_bounds = (xy_max + margin).astype(float)
        
        # Solve using bounded least squares optimization
        result = least_squares(
            residuals,
            initial_guess,
            method='trf',
            bounds=(lower_bounds, upper_bounds),
        )
        
        x, y = result.x
        
        # Gather optimization info
        info = {
            'success': result.success,
            'cost': result.cost,  # Final error
            'optimality': result.optimality,  # How close to optimal
            'num_iterations': result.nfev,  # Function evaluations
            'residuals': result.fun  # Final residuals
        }
        
        return x, y, info
    
    # Calculate 3D position of sound source from timing differences between microphones.
    def calculate_position_3d(self, tdoas: np.ndarray, 
                             initial_guess: np.ndarray = None) -> Tuple[float, float, float, dict]:
        
        # Find (x, y, z) coordinates of sound source from timing differences.
        # Get reference mic position
        ref_pos = self.mic_positions[self.reference_mic]
        
        # Get positions of other microphones
        other_mics = [i for i in range(self.num_mics) if i != self.reference_mic]
        other_positions = self.mic_positions[other_mics]
        
        # Align TDOAs to match the order of other_mics and convert to range differences
        if len(tdoas) == self.num_mics:
            tdoas = np.asarray(tdoas, dtype=float)
            tdoas_rel = tdoas - tdoas[self.reference_mic]
            tdoas_aligned = np.array([tdoas_rel[i] for i in other_mics], dtype=float)
        elif len(tdoas) == self.num_mics - 1:
            tdoas_aligned = np.asarray(tdoas, dtype=float)
        else:
            raise ValueError(
                f"tdoas length {len(tdoas)} does not match expected N ({self.num_mics}) or N-1"
            )
        # Ensure TDOAs are in seconds
        if self.tdoa_unit == 'samples':
            if self.sample_rate is None or self.sample_rate <= 0:
                raise ValueError("sample_rate must be provided when tdoa_unit='samples'")
            tdoas_aligned = tdoas_aligned / float(self.sample_rate)
        elif self.tdoa_unit == 'seconds':
            pass
        else:
            raise ValueError("tdoa_unit must be either 'seconds' or 'samples'")
        range_differences = tdoas_aligned * self.speed_of_sound
        
        # Calculate error between predicted and measured distance differences.
        def residuals(pos):
            x, y, z = pos
            errors = []
            
            # Distance from source to reference mic
            ref_dist = np.sqrt((x - ref_pos[0])**2 + (y - ref_pos[1])**2 + (z - ref_pos[2])**2)
            
            # For each other mic, compare predicted vs measured distance difference
            for i, other_pos in enumerate(other_positions):
                other_dist = np.sqrt((x - other_pos[0])**2 + (y - other_pos[1])**2 + (z - other_pos[2])**2)
                predicted_diff = other_dist - ref_dist
                measured_diff = range_differences[i]
                errors.append(predicted_diff - measured_diff)
            
            return errors
        
        # Set initial guess (center of microphone array with z=1m if not provided)
        if initial_guess is None:
            initial_guess = np.mean(self.mic_positions, axis=0)
            if initial_guess[2] == 0:  # If all mics at ground level
                initial_guess[2] = 1.0  # Assume source is 1m above ground
        
        # Constrain the search in 3D similarly
        xyz_min = np.min(self.mic_positions, axis=0)
        xyz_max = np.max(self.mic_positions, axis=0)
        span_xy = float(np.max(self.mic_positions[:, :2].max(axis=0) - self.mic_positions[:, :2].min(axis=0)))
        margin3d = self.search_margin_factor * (span_xy if span_xy > 0 else 1.0)
        lower_bounds_3d = (xyz_min - margin3d).astype(float)
        upper_bounds_3d = (xyz_max + margin3d).astype(float)
        
        # Solve using bounded least squares optimization
        result = least_squares(
            residuals,
            initial_guess,
            method='trf',
            bounds=(lower_bounds_3d, upper_bounds_3d),
        )
        
        x, y, z = result.x
        
        # Gather optimization info
        info = {
            'success': result.success,
            'cost': result.cost,
            'optimality': result.optimality,
            'num_iterations': result.nfev,
            'residuals': result.fun
        }
        
        return x, y, z, info
    
    # Return a string representation of the multilateration calculator.
    def __repr__(self):
        return f"Multilateration Calculator: {self.num_mics} mics, reference mic #{self.reference_mic}"

