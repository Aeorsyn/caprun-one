use serde::Serialize;
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::process::Command;

#[derive(Clone, Debug, Serialize)]
pub struct PciDevice {
    pub slot: String,
    pub vendor_id: String,
    pub vendor_name: String,
    pub device_id: String,
    pub class_code: String,
    pub class_name: String,
    pub driver: Option<String>,
    pub status: String, // "BOUND" | "MISSING_DRIVER"
}

#[derive(Clone, Debug, Serialize)]
pub struct UsbDevice {
    pub bus_id: String,
    pub vendor_id: String,
    pub product_id: String,
    pub name: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct DriverPlan {
    pub category: String,
    pub hardware: String,
    pub packages: Vec<String>,
    pub reason: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct HardwareReport {
    pub machine_model: String,
    pub cpu_model: String,
    pub kernel_release: String,
    pub pci_total: usize,
    pub pci_unbound: usize,
    pub pci_devices: Vec<PciDevice>,
    pub usb_devices: Vec<UsbDevice>,
    pub recommended_packages: Vec<String>,
    pub driver_plans: Vec<DriverPlan>,
}

pub fn scan_hardware() -> HardwareReport {
    let machine_model = read_trim("/sys/class/dmi/id/product_name")
        .or_else(|| read_trim("/sys/class/dmi/id/board_name"))
        .unwrap_or_else(|| "Generic x86_64 / ARM64 System".into());

    let cpu_model = fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("model name") || l.starts_with("Model"))
                .and_then(|l| l.split_once(':'))
                .map(|(_, v)| v.trim().to_string())
        })
        .unwrap_or_else(|| "Unknown CPU".into());

    let kernel_release = read_trim("/proc/sys/kernel/osrelease").unwrap_or_else(|| "unknown".into());

    let pci_devices = scan_pci();
    let usb_devices = scan_usb();
    let pci_unbound = pci_devices.iter().filter(|d| d.driver.is_none()).count();
    let (driver_plans, recommended_packages) = build_driver_plans(&pci_devices);

    HardwareReport {
        machine_model,
        cpu_model,
        kernel_release,
        pci_total: pci_devices.len(),
        pci_unbound,
        pci_devices,
        usb_devices,
        recommended_packages,
        driver_plans,
    }
}

fn scan_pci() -> Vec<PciDevice> {
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir("/sys/bus/pci/devices") else { return out };

    for entry in entries.flatten() {
        let p = entry.path();
        let slot = entry.file_name().to_string_lossy().to_string();
        let vendor_id = read_trim(p.join("vendor")).unwrap_or_else(|| "0x0000".into());
        let device_id = read_trim(p.join("device")).unwrap_or_else(|| "0x0000".into());
        let class_code = read_trim(p.join("class")).unwrap_or_else(|| "0x000000".into());
        let driver = fs::read_link(p.join("driver"))
            .ok()
            .and_then(|t| t.file_name().map(|n| n.to_string_lossy().to_string()));

        let status = if driver.is_some() { "BOUND" } else { "MISSING_DRIVER" }.into();
        out.push(PciDevice {
            slot,
            vendor_name: vendor_name(&vendor_id).into(),
            vendor_id,
            device_id,
            class_name: pci_class_name(&class_code).into(),
            class_code,
            driver,
            status,
        });
    }
    out.sort_by(|a, b| a.slot.cmp(&b.slot));
    out
}

fn scan_usb() -> Vec<UsbDevice> {
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir("/sys/bus/usb/devices") else { return out };

    for entry in entries.flatten() {
        let bus_id = entry.file_name().to_string_lossy().to_string();
        if bus_id.contains(':') { continue; } // Skip sub-interfaces
        let p = entry.path();
        let Some(vendor_id) = read_trim(p.join("idVendor")) else { continue };
        let product_id = read_trim(p.join("idProduct")).unwrap_or_default();
        let mfg = read_trim(p.join("manufacturer")).unwrap_or_default();
        let prod = read_trim(p.join("product")).unwrap_or_else(|| "USB Device".into());
        let name = if mfg.is_empty() { prod } else { format!("{mfg} {prod}") };
        out.push(UsbDevice { bus_id, vendor_id, product_id, name });
    }
    out.sort_by(|a, b| a.bus_id.cmp(&b.bus_id));
    out
}

fn build_driver_plans(pci: &[PciDevice]) -> (Vec<DriverPlan>, Vec<String>) {
    let mut plans = Vec::new();
    let mut pkg_set = BTreeSet::new();
    let mut add = |cat: &str, hw: &str, pkgs: &[&str], reason: &str| {
        for &p in pkgs { pkg_set.insert(p.to_string()); }
        plans.push(DriverPlan {
            category: cat.into(),
            hardware: hw.into(),
            packages: pkgs.iter().map(|s| s.to_string()).collect(),
            reason: reason.into(),
        });
    };

    let mut seen_gpu = BTreeSet::new();
    let mut seen_net = BTreeSet::new();
    let mut seen_audio = false;

    for d in pci {
        let cls = d.class_code.trim_start_matches("0x");
        // Display / GPU (03xxxx)
        if cls.starts_with("03") && seen_gpu.insert(d.vendor_id.clone()) {
            match d.vendor_id.as_str() {
                "0x8086" => add("GPU", "Intel Graphics (Iris Xe / Arc / UHD)", &["mesa-vulkan-drivers", "intel-media-va-driver", "linux-firmware"], "Hardware Vulkan, VA-API decode, and GuC/HuC firmware"),
                "0x1002" => add("GPU", "AMD Radeon Graphics", &["mesa-vulkan-drivers", "mesa-va-drivers", "linux-firmware"], "RADV Vulkan and AMDGPU firmware"),
                "0x10de" => add("GPU", "NVIDIA GPU", &["ubuntu-drivers-common", "mesa-vulkan-drivers"], "Auto-select optimal NVIDIA proprietary or open kernel driver"),
                _ => add("GPU", &format!("{} GPU", d.vendor_name), &["mesa-vulkan-drivers", "linux-firmware"], "Standard Mesa Vulkan & firmware stack"),
            }
        }
        // Network / Wi-Fi (02xxxx)
        if cls.starts_with("02") && seen_net.insert(d.vendor_id.clone()) {
            match d.vendor_id.as_str() {
                "0x8086" => add("Network", "Intel Wi-Fi / Ethernet", &["linux-firmware", "network-manager"], "iwlwifi / e1000e microcode"),
                "0x10ec" => add("Network", "Realtek Wi-Fi / Ethernet", &["linux-firmware", "network-manager"], "rtw88/rtw89/r8169 firmware"),
                "0x14e4" => add("Network", "Broadcom Wireless", &["linux-firmware", "broadcom-sta-dkms"], "Broadcom STA/brcmfmac wireless driver"),
                "0x17cb" | "0x168c" => add("Network", "Qualcomm / Atheros Wireless", &["linux-firmware", "network-manager"], "ath10k/ath11k/ath12k firmware"),
                "0x14c3" => add("Network", "MediaTek Wireless", &["linux-firmware", "network-manager"], "mt7921/mt7925 firmware"),
                _ => add("Network", &format!("{} Network", d.vendor_name), &["linux-firmware", "network-manager"], "Generic network firmware"),
            }
        }
        // Audio (0403xx / 0401xx)
        if cls.starts_with("0403") && !seen_audio {
            seen_audio = true;
            add("Audio", &format!("{} HD Audio / SOF DSP", d.vendor_name), &["pipewire-audio", "wireplumber", "firmware-sof-signed"], "Low-latency PipeWire + Intel/AMD Sound Open Firmware");
        }
    }

    (plans, pkg_set.into_iter().collect())
}

/// Installs the detected driver/firmware packages via apt-get (--no-install-recommends).
pub fn provision_drivers(packages: &[String]) -> Result<String, String> {
    if packages.is_empty() {
        return Ok("No additional driver packages needed.".into());
    }
    for p in packages {
        if !p.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')) {
            return Err(format!("Rejected unsafe package name '{p}'"));
        }
    }
    let mut args = vec!["apt-get", "install", "-y", "--no-install-recommends"];
    for p in packages { args.push(p.as_str()); }
    let out = Command::new("sudo")
        .args(&args)
        .output()
        .map_err(|e| format!("Failed to invoke apt-get: {e}"))?;
    if out.status.success() {
        Ok(String::from_utf8_lossy(&out.stdout).to_string())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).to_string())
    }
}

fn read_trim<P: AsRef<Path>>(p: P) -> Option<String> {
    fs::read_to_string(p).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

fn vendor_name(id: &str) -> &'static str {
    match id {
        "0x8086" => "Intel",
        "0x1022" => "AMD",
        "0x1002" => "AMD/ATI",
        "0x10de" => "NVIDIA",
        "0x10ec" => "Realtek",
        "0x14e4" => "Broadcom",
        "0x17cb" | "0x168c" => "Qualcomm/Atheros",
        "0x14c3" => "MediaTek",
        "0x1af4" => "Red Hat / VirtIO (QEMU)",
        "0x144d" => "Samsung",
        "0x15b7" => "Sandisk/WD",
        "0xc0a9" => "Micron/Crucial",
        _ => "PCI Vendor",
    }
}

fn pci_class_name(code: &str) -> &'static str {
    let c = code.trim_start_matches("0x");
    if c.starts_with("0300") || c.starts_with("0302") { "GPU / Display Controller" }
    else if c.starts_with("0280") { "Wi-Fi / Wireless Controller" }
    else if c.starts_with("0200") { "Ethernet Controller" }
    else if c.starts_with("0403") { "Audio / DSP Controller" }
    else if c.starts_with("0108") { "NVMe Storage Controller" }
    else if c.starts_with("0106") { "SATA Storage Controller" }
    else if c.starts_with("0c03") { "USB Host Controller" }
    else if c.starts_with("06") { "PCI Bridge / Host" }
    else if c.starts_with("0d11") { "Bluetooth Controller" }
    else { "System Peripheral" }
}
