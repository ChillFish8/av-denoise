from __future__ import annotations

from typing import Literal

Preset = Literal["veryfast", "fast", "base", "slow", "veryslow"]
Nl4dPreset = Literal["base"]
ChannelMode = Literal["luma", "chroma", "lumachroma"]
Tune = Literal["auto", "cached", "off"]
Accelerators = Literal["vulkan", "metal"]
StabilizeStrengthName = Literal["off", "verylow", "low", "medium", "high", "veryhigh"]
StabilizeStrengthLevel = Literal[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
StabilizeStrengthNumericStr = Literal["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"]
StabilizeStrength = StabilizeStrengthName | StabilizeStrengthLevel | StabilizeStrengthNumericStr
