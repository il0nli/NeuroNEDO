"""hh-cortex-lm: Biophysically faithful 2-compartment Hodgkin-Huxley cortical language model."""

from .neurons import PYR_PARAMS, PV_PARAMS, SYN_PARAMS, build_hh_lut

__all__ = ["PYR_PARAMS", "PV_PARAMS", "SYN_PARAMS", "build_hh_lut"]
