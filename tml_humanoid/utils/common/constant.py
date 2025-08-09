#!/usr/bin/env python3
"""
The Utility functions for parsing arguments.

Author: @Zi-ang-Cao, @Ericcsr, @xupei0610
Date: Jan 2025
"""

import os
import tml_humanoid

HUMANOID_HOME_DIR = os.path.dirname(tml_humanoid.__file__)

G1_MJC_XML_DIR = os.path.join(HUMANOID_HOME_DIR, "resources/robots/g1")

from pathlib import Path

_G1_MJC_XML_DIR = Path(G1_MJC_XML_DIR)

_G1_29DOF = _G1_MJC_XML_DIR / "dof29"
_G1_29DOF_NO_FEET = _G1_29DOF / "no_feet"
_G1_29DOF_NO_FEET_MJC_XML = _G1_29DOF_NO_FEET / "g1_29dof_rev_1_0.xml"
_G1_29DOF_NO_FEET_MJC_URDF = _G1_29DOF_NO_FEET / "g1_29dof_rev_1_0.urdf"
_G1_29DOF_NO_FEET_ISAAC_XML = _G1_29DOF_NO_FEET / "g1_29dof_rev_1_0_track_low_pd.xml"
_G1_29DOF_WITH_FEET = _G1_29DOF / "with_feet"
_G1_29DOF_WITH_FEET_MJC_XML = _G1_29DOF_WITH_FEET / "g1_29dof_rev_1_0.xml"
_G1_29DOF_WITH_FEET_ISAAC_XML = _G1_29DOF_WITH_FEET / "g1_29dof_rev_1_0_track.xml"


_G1_27DOF = _G1_MJC_XML_DIR / "dof27"
_G1_27DOF_NO_FEET = _G1_27DOF / "no_feet"
_G1_27DOF_NO_FEET_MJC_XML = _G1_27DOF_NO_FEET / "g1_27dof_rev_1_0.xml"
_G1_27DOF_NO_FEET_ISAAC_XML = _G1_27DOF_NO_FEET / "g1_27dof_rev_1_0_track.xml"
_G1_27DOF_NO_FEET_ISAAC_SVL_XML = _G1_27DOF_NO_FEET / "g1_27dof_rev_1_0_track_svl_pd.xml"
_G1_27DOF_WITH_FEET = _G1_27DOF / "with_feet"
_G1_27DOF_WITH_FEET_MJC_XML = _G1_27DOF_WITH_FEET / "g1_27dof_rev_1_0.xml"
_G1_27DOF_WITH_FEET_ISAAC_XML = _G1_27DOF_WITH_FEET / "g1_27dof_rev_1_0_track.xml"
