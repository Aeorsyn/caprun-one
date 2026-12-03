use caprun_core::{redactor, vault::sha256_hex};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CaprunRecipe {
    pub package: PkgMeta,
    pub source: PkgSource,
    #[serde(default)]
    pub use_flags: BTreeMap<String, String>,
    #[serde(default)]
    pub capabilities: PkgCapabilities,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PkgMeta {
    pub name: String,
    pub version: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub apt_fallback: Option<String>,
    #[serde(default)]
    pub bin_path: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PkgSource {
    pub url: String,
    pub sha256: String,
    pub build_cmd: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PkgCapabilities {
    #[serde(default = "default_net")]
    pub net: String,
    #[serde(default)]
    pub fs: Vec<String>,
    #[serde(default)]
    pub gpu: bool,
}
fn default_net() -> String { "none".into() }

#[derive(Clone, Debug, Serialize)]
pub struct RecipeAudit {
    pub verdict: String, // "GREEN" | "YELLOW" | "RED"
    pub recipe_sha256: String,
    pub findings: Vec<String>,
    pub resolved_flags: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct SandboxBuildReport {
    pub package: String,
    pub version: String,
    pub sandbox_mode: String,
    pub source_sha256: String,
    pub resolved_use: Vec<String>,
    pub installed_to: Option<String>,
    pub binary_sha256: Option<String>,
}

pub fn sample_recipe_toml() -> &'static str {
    r#"[package]
name = "ripgrep-native"
version = "14.1.1"
description = "Fast regex search compiled with -march=native and AVX2"
apt_fallback = "ripgrep"
bin_path = "target/release/rg"

[source]
url = "https://github.com/BurntSushi/ripgrep/archive/refs/tags/14.1.1.tar.gz"
sha256 = "4cf9f2741e6c465ffdb7c26f38056a59e2a2544b51f7cc128ef28337eeae4d8e"
build_cmd = "cargo build --release --offline"

[use_flags]
avx2 = "RUSTFLAGS=-C target-cpu=native"
pcre2 = "--features pcre2"

[capabilities]
net = "none"
fs = ["~/Projects:ro"]
gpu = false
"#
}

/// Tier-0 Airlock static audit for community TOML recipes before any code executes.
pub fn audit_recipe(toml_src: &str, requested_use: &[String]) -> Result<(CaprunRecipe, RecipeAudit), String> {
    let recipe: CaprunRecipe = toml::from_str(toml_src).map_err(|e| format!("Invalid recipe TOML: {e}"))?;
    let recipe_sha256 = sha256_hex(toml_src.as_bytes());
    let mut findings = Vec::new();
    let cmd_low = recipe.source.build_cmd.to_ascii_lowercase();

    if !recipe.source.url.starts_with("https://") {
        findings.push("Source URL is not HTTPS.".into());
    }
    if recipe.source.sha256.len() != 64 || !recipe.source.sha256.chars().all(|c| c.is_ascii_hexdigit()) {
        findings.push("Missing or malformed 64-char SHA-256 source checksum.".into());
    }
    for (pat, msg) in [
        ("curl ", "Build command invokes curl (network access during compile is forbidden)."),
        ("wget ", "Build command invokes wget (network access during compile is forbidden)."),
        ("| sh", "Piped shell execution detected in build_cmd."),
        ("| bash", "Piped bash execution detected in build_cmd."),
        ("rm -rf /", "Destructive root filesystem command detected."),
        ("chmod 777", "World-writable permission escalation in build_cmd."),
        ("/etc/shadow", "Attempts to access /etc/shadow."),
        ("~/.ssh", "Attempts to access user SSH keys."),
    ] {
        if cmd_low.contains(pat) {
            findings.push(msg.into());
        }
    }
    if let Some(cf) = redactor::detect_clickfix(&recipe.source.build_cmd) {
        findings.push(format!("ClickFix/obfuscated shell pattern detected: {cf}"));
    }

    let mut resolved_flags = Vec::new();
    for flag in requested_use {
        let clean = flag.trim_start_matches('+');
        if let Some(val) = recipe.use_flags.get(clean) {
            resolved_flags.push(format!("+{clean} => {val}"));
        } else if flag.starts_with('-') {
            resolved_flags.push(format!("{flag} (disabled)"));
        }
    }

    let is_red = findings.iter().any(|f| {
        f.contains("forbidden")
            || f.contains("Piped")
            || f.contains("Destructive")
            || f.contains("ClickFix")
            || f.contains("SSH")
            || f.contains("shadow")
    });
    let verdict = if is_red {
        "RED"
    } else if !findings.is_empty() {
        "YELLOW"
    } else {
        "GREEN"
    };

    Ok((
        recipe,
        RecipeAudit {
            verdict: verdict.into(),
            recipe_sha256,
            findings,
            resolved_flags,
        },
    ))
}

/// Real Portage-style sandboxed source build:
/// 1) Airlock audit  2) HTTPS fetch + SHA-256 verify  3) Isolated staging extract
/// 4) Zero-network compile (`unshare -rn` or `systemd-run PrivateNetwork=yes`)  5) Hash & install.
pub async fn build_from_recipe(toml_src: &str, requested_use: &[String]) -> Result<SandboxBuildReport, String> {
    let (recipe, audit) = audit_recipe(toml_src, requested_use)?;
    if audit.verdict == "RED" {
        return Err(format!(
            "Airlock blocked build of '{}': {:?}",
            recipe.package.name, audit.findings
        ));
    }

    // 1. Fetch source tarball over HTTPS in pure Rust (before severing network)
    let client = reqwest::Client::builder()
        .user_agent("caprun-pkg/0.1 (Bare-Metal Source Sandbox)")
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;

    let resp = client
        .get(&recipe.source.url)
        .send()
        .await
        .map_err(|e| format!("Failed to fetch {}: {e}", recipe.source.url))?;
    if !resp.status().is_success() {
        return Err(format!("Source download returned HTTP {}", resp.status()));
    }
    let bytes = resp.bytes().await.map_err(|e| format!("Download read error: {e}"))?;

    // 2. Cryptographic SHA-256 verification before touching `tar`
    let actual_sha = sha256_hex(&bytes);
    if !actual_sha.eq_ignore_ascii_case(&recipe.source.sha256) {
        return Err(format!(
            "SHA-256 MISMATCH for {}!\n  expected: {}\n  actual:   {}",
            recipe.package.name, recipe.source.sha256, actual_sha
        ));
    }

    // 3. Create isolated staging directory & extract tarball
    let ts = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let stage_dir = PathBuf::from(format!("/tmp/caprun-build-{}-{}", recipe.package.name, ts));
    let src_dir = stage_dir.join("src");
    fs::create_dir_all(&src_dir).map_err(|e| format!("mkdir stage: {e}"))?;

    let tarball_path = stage_dir.join("source.tar.gz");
    fs::write(&tarball_path, &bytes).map_err(|e| format!("write tarball: {e}"))?;

    let tar_status = Command::new("tar")
        .args(["-xf", tarball_path.to_str().unwrap(), "--strip-components=1", "-C", src_dir.to_str().unwrap()])
        .status()
        .map_err(|e| format!("tar failed: {e}"))?;
    if !tar_status.success() {
        let _ = fs::remove_dir_all(&stage_dir);
        return Err("Failed to extract source archive.".into());
    }

    // 4. Resolve Portage USE flags into env vars vs CLI build args
    let mut env_vars: Vec<(String, String)> = Vec::new();
    let mut extra_args: Vec<String> = Vec::new();
    for flag in requested_use {
        if let Some(clean) = flag.strip_prefix('+').or(Some(flag.as_str())) {
            if flag.starts_with('-') { continue; }
            if let Some(val) = recipe.use_flags.get(clean) {
                if let Some((k, v)) = val.split_once('=') {
                    let clean_v = v.trim_matches('\'').trim_matches('"').to_string();
                    env_vars.push((k.trim().to_string(), clean_v));
                } else {
                    extra_args.push(val.clone());
                }
            }
        }
    }
    let full_cmd = if extra_args.is_empty() {
        recipe.source.build_cmd.clone()
    } else {
        format!("{} {}", recipe.source.build_cmd, extra_args.join(" "))
    };

    // 5. Execute compile inside a zero-network sandbox
    let (sandbox_mode, status) = run_in_network_sandbox(&src_dir, &full_cmd, &env_vars)?;
    if !status {
        return Err(format!(
            "Sandboxed build failed inside {} (stage preserved for inspection at {})",
            sandbox_mode,
            stage_dir.display()
        ));
    }

    // 6. Hash and install resulting binary into ~/.local/bin/<name>
    let mut installed_to = None;
    let mut binary_sha256 = None;
    if let Some(rel_bin) = &recipe.package.bin_path {
        let built_bin = src_dir.join(rel_bin);
        if !built_bin.is_file() {
            return Err(format!("Build succeeded but bin_path '{}' not found.", built_bin.display()));
        }
        let bin_bytes = fs::read(&built_bin).map_err(|e| format!("read built bin: {e}"))?;
        binary_sha256 = Some(sha256_hex(&bin_bytes));

        let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
        let dest_dir = PathBuf::from(home).join(".local/bin");
        fs::create_dir_all(&dest_dir).map_err(|e| format!("mkdir ~/.local/bin: {e}"))?;
        let dest_bin = dest_dir.join(&recipe.package.name);
        fs::copy(&built_bin, &dest_bin).map_err(|e| format!("install bin: {e}"))?;
        let _ = Command::new("chmod").args(["0755", dest_bin.to_str().unwrap()]).status();
        installed_to = Some(dest_bin.display().to_string());
    }

    let _ = fs::remove_dir_all(&stage_dir);

    Ok(SandboxBuildReport {
        package: recipe.package.name,
        version: recipe.package.version,
        sandbox_mode,
        source_sha256: actual_sha,
        resolved_use: audit.resolved_flags,
        installed_to,
        binary_sha256,
    })
}

fn run_in_network_sandbox(
    workdir: &Path,
    cmd: &str,
    env_vars: &[(String, String)],
) -> Result<(String, bool), String> {
    // Probe 1: Unprivileged Linux network + user namespace (`unshare -rn`)
    let can_unshare = Command::new("unshare")
        .args(["-rn", "true"])
        .status()
        .map(|s| s.success())
        .unwrap_or(false);

    if can_unshare {
        let mut c = Command::new("unshare");
        c.args(["-rn", "--", "/bin/sh", "-c", cmd]).current_dir(workdir);
        for (k, v) in env_vars { c.env(k, v); }
        let ok = c.status().map_err(|e| format!("unshare exec: {e}"))?.success();
        return Ok(("linux-unshare-netns (zero-network)".into(), ok));
    }

    // Probe 2: Ubuntu 26.04 fallback — systemd-run PrivateNetwork=yes + ProtectSystem=strict
    let mut c = Command::new("sudo");
    c.args([
        "systemd-run", "--wait", "--pipe", "--quiet",
        "-p", "PrivateNetwork=yes",
        "-p", "NoNewPrivileges=yes",
        "-p", "ProtectSystem=strict",
        "-p", &format!("ReadWritePaths={}", workdir.display()),
        "-p", &format!("WorkingDirectory={}", workdir.display()),
    ]);
    if let Ok(user) = std::env::var("USER") {
        c.args(["-p", &format!("User={user}")]);
    }
    for (k, v) in env_vars {
        c.args(["-E", &format!("{k}={v}")]);
    }
    c.args(["/bin/sh", "-c", cmd]);

    let ok = c.status().map_err(|e| format!("systemd-run sandbox failed: {e}"))?.success();
    Ok(("systemd-run PrivateNetwork=yes (Ubuntu 26.04 AppArmor-safe)".into(), ok))
}

/// Fast binary install via Ubuntu apt-get (--no-install-recommends) with output capture.
pub fn install_apt_binary(pkg: &str) -> Result<String, String> {
    if !pkg.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '+')) {
        return Err("Invalid package name characters.".into());
    }
    let out = Command::new("sudo")
        .args(["apt-get", "install", "-y", "--no-install-recommends", pkg])
        .output()
        .map_err(|e| format!("Failed to launch apt-get: {e}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    if out.status.success() {
        Ok(format!("Installed binary '{pkg}'.\n{stdout}"))
    } else {
        Err(format!("apt-get failed for '{pkg}':\n{stderr}"))
    }
}
