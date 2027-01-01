from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

Preset = Literal["veryfast", "fast", "base", "slow", "veryslow"]
Nl4dPreset = Literal["base"]
ChannelPlane = Literal["luma", "chroma"]
ChannelModeName = Literal["luma", "chroma", "luma,chroma"]
ChannelMode = ChannelModeName | Sequence[ChannelPlane]
Tune = Literal["auto", "cached", "off"]
Accelerators = Literal["vulkan", "metal"]
WienerStrengthName = Literal["off", "verylow", "low", "medium", "high", "veryhigh"]
WienerStrengthLevel = Literal[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
WienerStrengthNumericStr = Literal["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"]
WienerStrength = WienerStrengthName | WienerStrengthLevel | WienerStrengthNumericStr
StabilizeStrengthName = Literal["off", "verylow", "low", "medium", "high", "veryhigh"]
StabilizeStrengthLevel = Literal[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
StabilizeStrengthNumericStr = Literal["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"]
StabilizeStrength = StabilizeStrengthName | StabilizeStrengthLevel | StabilizeStrengthNumericStr
StabilizeSmoothingName = Literal["off", "verylow", "low", "medium", "high", "veryhigh"]
StabilizeSmoothingLevel = Literal[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
StabilizeSmoothingNumericStr = Literal["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10"]
StabilizeSmoothing = StabilizeSmoothingName | StabilizeSmoothingLevel | StabilizeSmoothingNumericStr
