use super::WienerStrength;

/// Per-preset parameters for frequency-domain residual Wiener filtering.
#[derive(Debug, Copy, Clone, PartialEq)]
pub(crate) struct WienerPreset {
    pub th_gate: f32,
    pub sigma_ac: f32,
    pub ac_damp: f32,
}

const PRESETS: [WienerPreset; 10] = [
    WienerPreset {
        th_gate: 75.0 / 16_320.0,
        sigma_ac: 48.0 / 16_320.0,
        ac_damp: 0.30,
    },
    WienerPreset {
        th_gate: 106.25 / 16_320.0,
        sigma_ac: 68.0 / 16_320.0,
        ac_damp: 0.40,
    },
    WienerPreset {
        th_gate: 137.5 / 16_320.0,
        sigma_ac: 88.0 / 16_320.0,
        ac_damp: 0.50,
    },
    WienerPreset {
        th_gate: 175.0 / 16_320.0,
        sigma_ac: 112.0 / 16_320.0,
        ac_damp: 0.60,
    },
    WienerPreset {
        th_gate: 212.5 / 16_320.0,
        sigma_ac: 136.0 / 16_320.0,
        ac_damp: 0.70,
    },
    WienerPreset {
        th_gate: 250.0 / 16_320.0,
        sigma_ac: 160.0 / 16_320.0,
        ac_damp: 0.78,
    },
    WienerPreset {
        th_gate: 306.25 / 16_320.0,
        sigma_ac: 196.0 / 16_320.0,
        ac_damp: 0.84,
    },
    WienerPreset {
        th_gate: 368.75 / 16_320.0,
        sigma_ac: 236.0 / 16_320.0,
        ac_damp: 0.90,
    },
    WienerPreset {
        th_gate: 443.75 / 16_320.0,
        sigma_ac: 284.0 / 16_320.0,
        ac_damp: 0.95,
    },
    WienerPreset {
        th_gate: 525.0 / 16_320.0,
        sigma_ac: 336.0 / 16_320.0,
        ac_damp: 1.00,
    },
];

impl WienerStrength {
    /// Returns the Wiener filter parameters for this preset.
    pub(crate) fn preset(self) -> WienerPreset {
        PRESETS[(self.0 - 1) as usize]
    }
}
