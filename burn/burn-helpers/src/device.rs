use burn::prelude::*;

#[cfg(target_os = "macos")]
pub fn get_device() -> Device {
        Device::wgpu(DeviceKind::DefaultDevice)
}

#[cfg(not(target_os = "macos"))]
pub fn get_device() -> Device {
        Device::flex()
}
