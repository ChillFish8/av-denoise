#[cfg(feature = "vulkan")]
use ash::vk;

use crate::gpu::SubgroupSizes;
#[cfg(feature = "vulkan")]
use crate::gpu::vulkan::SubgroupControl;

/// The subgroup sizes of a device that runs wave32 and wave64.
const WAVE32_AND_64: SubgroupSizes = SubgroupSizes {
    min: 32,
    max: 64,
    full_subgroups: true,
};

/// The subgroup control of a device that runs wave32 and wave64.
#[cfg(feature = "vulkan")]
const WAVE32_AND_64_CONTROL: SubgroupControl = SubgroupControl {
    size_control: true,
    full_subgroups: true,
    stages: vk::ShaderStageFlags::COMPUTE,
    min: 32,
    max: 64,
};

#[test]
fn a_size_inside_the_range_is_pinned() {
    let narrow = SubgroupSizes::pinned(Some(WAVE32_AND_64), Some(32));
    let wide = SubgroupSizes::pinned(Some(WAVE32_AND_64), Some(64));

    assert_eq!(narrow, Some(32));
    assert_eq!(wide, Some(64));
}

#[test]
fn a_size_outside_the_range_is_left_unpinned() {
    let below = SubgroupSizes::pinned(Some(WAVE32_AND_64), Some(16));
    let above = SubgroupSizes::pinned(Some(WAVE32_AND_64), Some(128));

    assert_eq!(below, None);
    assert_eq!(above, None);
}

#[test]
fn a_size_that_is_not_a_power_of_two_is_left_unpinned() {
    let sizes = SubgroupSizes {
        min: 16,
        max: 64,
        full_subgroups: true,
    };

    let pinned = SubgroupSizes::pinned(Some(sizes), Some(48));

    assert_eq!(pinned, None);
}

#[test]
fn a_device_without_size_control_leaves_every_size_unpinned() {
    let pinned = SubgroupSizes::pinned(None, Some(32));

    assert_eq!(pinned, None);
}

#[test]
fn an_entry_without_a_size_is_left_unpinned() {
    let pinned = SubgroupSizes::pinned(Some(WAVE32_AND_64), None);

    assert_eq!(pinned, None);
}

#[test]
fn a_workgroup_that_is_a_multiple_of_the_size_fills_its_subgroups() {
    let narrow = SubgroupSizes::fills_subgroups(Some(WAVE32_AND_64), Some(32), 32);
    let wide = SubgroupSizes::fills_subgroups(Some(WAVE32_AND_64), Some(64), 128);

    assert!(narrow);
    assert!(wide);
}

#[test]
fn a_workgroup_narrower_than_the_size_does_not_fill_its_subgroups() {
    let fills = SubgroupSizes::fills_subgroups(Some(WAVE32_AND_64), Some(64), 32);

    assert!(!fills);
}

#[test]
fn an_unpinned_pipeline_does_not_require_full_subgroups() {
    let fills = SubgroupSizes::fills_subgroups(Some(WAVE32_AND_64), None, 64);

    assert!(!fills);
}

#[test]
fn a_device_without_full_subgroups_does_not_require_them() {
    let sizes = SubgroupSizes {
        full_subgroups: false,
        ..WAVE32_AND_64
    };

    let fills = SubgroupSizes::fills_subgroups(Some(sizes), Some(32), 32);

    assert!(!fills);
}

#[cfg(feature = "vulkan")]
#[test]
fn a_device_with_size_control_on_compute_can_pin() {
    let sizes = WAVE32_AND_64_CONTROL.pinnable_sizes();

    assert_eq!(sizes, Some(WAVE32_AND_64));
}

#[cfg(feature = "vulkan")]
#[test]
fn a_device_without_size_control_cannot_pin() {
    let control = SubgroupControl {
        size_control: false,
        ..WAVE32_AND_64_CONTROL
    };

    let sizes = control.pinnable_sizes();

    assert_eq!(sizes, None);
}

#[cfg(feature = "vulkan")]
#[test]
fn a_device_without_compute_size_control_cannot_pin() {
    let control = SubgroupControl {
        stages: vk::ShaderStageFlags::FRAGMENT,
        ..WAVE32_AND_64_CONTROL
    };

    let sizes = control.pinnable_sizes();

    assert_eq!(sizes, None);
}
