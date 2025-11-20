import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from localization.tdoa import TDOACalculator
from localization.tdoa_enhanced import EnhancedTDOACalculator
from typing import Union, Optional, Mapping


def create_tdoa_calculator(
    mode: str = 'standard',
    sample_rate: int = 16000,
    reference_mic: int = 0,
    use_gcc_phat: bool = True,
    apply_bandpass: bool = True,
    bandpass_freq: tuple = (200, 4000),
    max_lag_seconds: Optional[float] = None,
    calibration_bias_seconds: Optional[Mapping[int, float]] = None,
    drone_mode: bool = True
) -> Union[TDOACalculator, EnhancedTDOACalculator]:
    
    if mode.lower() == 'standard':
        return TDOACalculator(
            sample_rate=sample_rate,
            reference_mic=reference_mic,
            use_gcc_phat=use_gcc_phat,
            max_lag_seconds=max_lag_seconds,
            calibration_bias_seconds=calibration_bias_seconds,
            apply_bandpass=apply_bandpass,
            bandpass_freq=bandpass_freq
        )
    
    elif mode.lower() in ('enhanced', 'drone', 'drone_enhanced'):
        return EnhancedTDOACalculator(
            sample_rate=sample_rate,
            reference_mic=reference_mic,
            use_gcc_phat=use_gcc_phat,
            max_lag_seconds=max_lag_seconds,
            calibration_bias_seconds=calibration_bias_seconds,
            drone_mode=drone_mode
        )
    
    else:
        raise ValueError(f"Unknown TDOA mode: {mode}. Use 'standard', 'enhanced', or 'drone'")


__all__ = ['create_tdoa_calculator', 'TDOACalculator', 'EnhancedTDOACalculator']

