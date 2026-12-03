use caprun_core::vault::HashVault;
use caprun_hw::{provision_drivers, scan_hardware};
use std::path::PathBuf;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let rep = scan_hardware();

    if args.iter().any(|a| a == "--provision") {
        let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
        let vault = HashVault::open(&PathBuf::from(home).join(".local/share/caprun-one/vault.db"));
        println!("Provisioning {} recommended driver/firmware packages: {:?}", rep.recommended_packages.len(), rep.recommended_packages);
        match provision_drivers(&rep.recommended_packages) {
            Ok(out) => {
                let h = vault.append("HW", "DRIVER_PROVISION_OK", &format!("Installed {:?}", rep.recommended_packages));
                println!("{out}\n[Vault Sealed: {h}]");
            }
            Err(e) => {
                vault.append("HW", "DRIVER_PROVISION_FAIL", &e);
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
    } else {
        println!("{}", serde_json::to_string_pretty(&rep).unwrap());
    }
}
