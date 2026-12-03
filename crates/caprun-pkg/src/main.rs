use caprun_core::vault::HashVault;
use caprun_pkg::{audit_recipe, build_from_recipe, install_apt_binary, sample_recipe_toml};
use std::fs;
use std::path::PathBuf;

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
    let vault = HashVault::open(&PathBuf::from(home).join(".local/share/caprun-one/vault.db"));

    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        println!(
            "caprun-pkg — Hybrid Pacman / Yaourt / Portage / APT Engine\n\
             Usage:\n\
               caprun-pkg -S <pkg>                        Fast Ubuntu binary install + Vault seal\n\
               caprun-pkg -Sa <recipe.toml>               Airlock audit a community TOML recipe\n\
               caprun-pkg --build <recipe.toml> [--use=]  Zero-network Portage sandbox compile & install\n\
               caprun-pkg --sample-recipe                 Print a starter Caprun TOML recipe\n\
               caprun-pkg --history                       Show Vault-chained package transactions"
        );
        return;
    }

    let use_flags: Vec<String> = args
        .iter()
        .filter_map(|a| a.strip_prefix("--use="))
        .flat_map(|s| s.split(',').map(|x| x.to_string()))
        .collect();

    match args[0].as_str() {
        "--sample-recipe" => println!("{}", sample_recipe_toml()),
        "--history" => {
            for e in vault.recent(30).into_iter().filter(|e| e.tier == "PKG") {
                println!("[{}] {} — {} ({})", e.ts, e.action, e.detail, &e.chain_hash[..14]);
            }
        }
        "-S" => {
            let Some(pkg) = args.get(1) else {
                eprintln!("Usage: caprun-pkg -S <package>");
                std::process::exit(1);
            };
            match install_apt_binary(pkg) {
                Ok(msg) => {
                    let h = vault.append("PKG", "INSTALL_BIN", &format!("apt binary: {pkg}"));
                    println!("{msg}\n[Vault Sealed: {h}]");
                }
                Err(e) => {
                    vault.append("PKG", "INSTALL_FAIL", &format!("{pkg}: {e}"));
                    eprintln!("{e}");
                    std::process::exit(1);
                }
            }
        }
        "-Sa" => {
            let Some(path) = args.get(1) else {
                eprintln!("Usage: caprun-pkg -Sa <recipe.toml> [--use=+avx2]");
                std::process::exit(1);
            };
            let raw = fs::read_to_string(path).unwrap_or_else(|e| {
                eprintln!("Failed to read {path}: {e}");
                std::process::exit(1);
            });
            match audit_recipe(&raw, &use_flags) {
                Ok((recipe, audit)) => {
                    let h = vault.append(
                        "PKG",
                        &format!("RECIPE_AUDIT_{}", audit.verdict),
                        &format!("{} {} (sha256={})", recipe.package.name, recipe.package.version, &audit.recipe_sha256[..12]),
                    );
                    println!("{}", serde_json::to_string_pretty(&serde_json::json!({
                        "package": recipe.package,
                        "capabilities": recipe.capabilities,
                        "audit": audit,
                        "vault_chain_hash": h
                    })).unwrap());
                }
                Err(e) => {
                    eprintln!("{e}");
                    std::process::exit(1);
                }
            }
        }
        "--build" => {
            let Some(path) = args.get(1) else {
                eprintln!("Usage: caprun-pkg --build <recipe.toml> [--use=+avx2]");
                std::process::exit(1);
            };
            let raw = fs::read_to_string(path).unwrap_or_else(|e| {
                eprintln!("Failed to read {path}: {e}");
                std::process::exit(1);
            });
            match build_from_recipe(&raw, &use_flags).await {
                Ok(rep) => {
                    let h = vault.append(
                        "PKG",
                        "SANDBOX_BUILD_OK",
                        &format!(
                            "{} {} via {} (bin_sha={})",
                            rep.package,
                            rep.version,
                            rep.sandbox_mode,
                            rep.binary_sha256.as_deref().unwrap_or("none")
                        ),
                    );
                    println!("{}", serde_json::to_string_pretty(&serde_json::json!({
                        "report": rep,
                        "vault_chain_hash": h
                    })).unwrap());
                }
                Err(e) => {
                    vault.append("PKG", "SANDBOX_BUILD_FAIL", &format!("{path}: {e}"));
                    eprintln!("{e}");
                    std::process::exit(1);
                }
            }
        }
        other => {
            eprintln!("Unknown flag '{other}'. Run 'caprun-pkg --help'.");
            std::process::exit(1);
        }
    }
}
