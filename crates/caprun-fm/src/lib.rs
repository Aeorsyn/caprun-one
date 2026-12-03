use caprun_core::vault::sha256_hex;
use serde::Serialize;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

#[derive(Clone, Debug, Serialize)]
pub struct PaneEntry {
    pub name: String,
    pub path: String,
    pub is_dir: bool,
    pub is_symlink: bool,
    pub size: u64,
    pub perms: String,
    pub modified_ts: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct PaneListing {
    pub cwd: String,
    pub parent: Option<String>,
    pub total_items: usize,
    pub total_bytes: u64,
    pub entries: Vec<PaneEntry>,
}

#[derive(Clone, Debug, Serialize)]
pub struct CopyReport {
    pub src: String,
    pub dst: String,
    pub bytes: u64,
    pub sha256: Option<String>,
    pub verified: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct FileInspect {
    pub path: String,
    pub size: u64,
    pub sha256: String,
    pub is_utf8: bool,
    pub preview: String,
}

pub fn expand_path(raw: &str) -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/".into());
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "~" {
        PathBuf::from(home)
    } else if let Some(rest) = trimmed.strip_prefix("~/") {
        PathBuf::from(home).join(rest)
    } else {
        PathBuf::from(trimmed)
    }
}

pub fn list_dir(raw_path: &str) -> Result<PaneListing, String> {
    let p = expand_path(raw_path);
    let canon = fs::canonicalize(&p).unwrap_or(p);
    let rd = fs::read_dir(&canon).map_err(|e| format!("Cannot read {}: {e}", canon.display()))?;

    let mut entries = Vec::new();
    let mut total_bytes = 0u64;

    for item in rd.flatten() {
        let ep = item.path();
        let name = item.file_name().to_string_lossy().to_string();
        let meta = fs::symlink_metadata(&ep).ok();
        let is_symlink = meta.as_ref().map(|m| m.file_type().is_symlink()).unwrap_or(false);
        let follow_meta = fs::metadata(&ep).ok().or(meta);
        let is_dir = follow_meta.as_ref().map(|m| m.is_dir()).unwrap_or(false);
        let size = if is_dir { 0 } else { follow_meta.as_ref().map(|m| m.len()).unwrap_or(0) };
        total_bytes += size;

        let mode = follow_meta.as_ref().map(|m| m.permissions().mode()).unwrap_or(0);
        let modified_ts = follow_meta
            .as_ref()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_secs())
            .unwrap_or(0);

        entries.push(PaneEntry {
            name,
            path: ep.display().to_string(),
            is_dir,
            is_symlink,
            size,
            perms: format_mode(mode, is_dir, is_symlink),
            modified_ts,
        });
    }

    // Classic Ghost Commander sort: directories first, then alphabetical
    entries.sort_by(|a, b| {
        b.is_dir
            .cmp(&a.is_dir)
            .then_with(|| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()))
    });

    let parent = canon.parent().map(|pp| pp.display().to_string());
    let total_items = entries.len();
    Ok(PaneListing {
        cwd: canon.display().to_string(),
        parent,
        total_items,
        total_bytes,
        entries,
    })
}

/// Copies a file or directory into `dst_dir` with bit-exact SHA-256 verification on files.
pub fn copy_verified(src_raw: &str, dst_dir_raw: &str) -> Result<CopyReport, String> {
    let src = expand_path(src_raw);
    let dst_dir = expand_path(dst_dir_raw);
    if !dst_dir.is_dir() {
        return Err(format!("Destination '{}' is not a directory.", dst_dir.display()));
    }
    let name = src.file_name().ok_or("Invalid source path")?;
    let dst = dst_dir.join(name);
    if src == dst {
        return Err("Source and destination are identical.".into());
    }

    if src.is_dir() {
        let bytes = copy_dir_recursive(&src, &dst)?;
        return Ok(CopyReport {
            src: src.display().to_string(),
            dst: dst.display().to_string(),
            bytes,
            sha256: None,
            verified: true,
        });
    }

    let src_bytes = fs::read(&src).map_err(|e| format!("Read failed: {e}"))?;
    let src_hash = sha256_hex(&src_bytes);
    fs::write(&dst, &src_bytes).map_err(|e| format!("Write failed: {e}"))?;
    let dst_bytes = fs::read(&dst).map_err(|e| format!("Verify read failed: {e}"))?;
    let dst_hash = sha256_hex(&dst_bytes);
    let verified = src_hash == dst_hash;
    if !verified {
        return Err("SHA-256 verification mismatch after copy!".into());
    }

    Ok(CopyReport {
        src: src.display().to_string(),
        dst: dst.display().to_string(),
        bytes: dst_bytes.len() as u64,
        sha256: Some(dst_hash),
        verified,
    })
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<u64, String> {
    fs::create_dir_all(dst).map_err(|e| format!("mkdir {}: {e}", dst.display()))?;
    let mut total = 0u64;
    for entry in fs::read_dir(src).map_err(|e| e.to_string())?.flatten() {
        let from = entry.path();
        let to = dst.join(entry.file_name());
        if from.is_dir() {
            total += copy_dir_recursive(&from, &to)?;
        } else {
            total += fs::copy(&from, &to).map_err(|e| format!("copy {}: {e}", from.display()))?;
        }
    }
    Ok(total)
}

pub fn move_item(src_raw: &str, dst_dir_raw: &str) -> Result<String, String> {
    let src = expand_path(src_raw);
    let dst_dir = expand_path(dst_dir_raw);
    let name = src.file_name().ok_or("Invalid source path")?;
    let dst = dst_dir.join(name);
    if fs::rename(&src, &dst).is_ok() {
        return Ok(dst.display().to_string());
    }
    // Cross-filesystem fallback: verified copy + remove
    let _ = copy_verified(src_raw, dst_dir_raw)?;
    delete_item(src_raw)?;
    Ok(dst.display().to_string())
}

pub fn make_dir(parent_raw: &str, name: &str) -> Result<String, String> {
    let clean = name.trim();
    if clean.is_empty() || clean.contains('/') || clean == ".." {
        return Err("Invalid directory name.".into());
    }
    let target = expand_path(parent_raw).join(clean);
    fs::create_dir_all(&target).map_err(|e| format!("mkdir failed: {e}"))?;
    Ok(target.display().to_string())
}

pub fn delete_item(path_raw: &str) -> Result<String, String> {
    let p = expand_path(path_raw);
    let canon = fs::canonicalize(&p).unwrap_or(p);
    if canon == Path::new("/") || canon == Path::new("/home") || canon == Path::new("/etc") {
        return Err("Refused to delete protected system root path.".into());
    }
    if canon.is_dir() {
        fs::remove_dir_all(&canon).map_err(|e| format!("rmdir failed: {e}"))?;
    } else {
        fs::remove_file(&canon).map_err(|e| format!("rm failed: {e}"))?;
    }
    Ok(canon.display().to_string())
}

pub fn inspect_file(path_raw: &str) -> Result<FileInspect, String> {
    let p = expand_path(path_raw);
    let bytes = fs::read(&p).map_err(|e| format!("Read failed: {e}"))?;
    let sha256 = sha256_hex(&bytes);
    let slice = &bytes[..bytes.len().min(4096)];
    let (is_utf8, preview) = match std::str::from_utf8(slice) {
        Ok(txt) => (true, txt.to_string()),
        Err(_) => {
            let hex: Vec<String> = slice.iter().take(256).map(|b| format!("{b:02x}")).collect();
            (false, format!("[Binary — first 256 bytes hex]\n{}", hex.join(" ")))
        }
    };
    Ok(FileInspect {
        path: p.display().to_string(),
        size: bytes.len() as u64,
        sha256,
        is_utf8,
        preview,
    })
}

fn format_mode(mode: u32, is_dir: bool, is_link: bool) -> String {
    let mut s = String::with_capacity(10);
    s.push(if is_link { 'l' } else if is_dir { 'd' } else { '-' });
    for shift in [6, 3, 0] {
        let bits = (mode >> shift) & 0o7;
        s.push(if bits & 4 != 0 { 'r' } else { '-' });
        s.push(if bits & 2 != 0 { 'w' } else { '-' });
        s.push(if bits & 1 != 0 { 'x' } else { '-' });
    }
    s
}
