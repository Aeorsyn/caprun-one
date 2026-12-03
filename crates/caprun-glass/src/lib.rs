use caprun_core::{redactor, vault::sha256_hex};
use reqwest::Url;
use serde::Serialize;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[derive(Clone, Debug, Serialize)]
pub struct GlassPage {
    pub url: String,
    pub final_url: String,
    pub domain: String,
    pub http_status: u16,
    pub title: String,
    pub verdict: String, // "GREEN" | "YELLOW" | "RED"
    pub warnings: Vec<String>,
    pub domain_age_days: Option<i64>,
    pub scripts_stripped: usize,
    pub pixels_stripped: usize,
    pub raw_bytes: usize,
    pub raw_sha256: String,
    pub safe_html: String,
    pub plain_text: String,
    pub tos_flags: Vec<String>,
    pub extractive_summary: Vec<String>,
}

#[derive(Clone)]
pub struct GlassEngine {
    client: reqwest::Client,
}

impl Default for GlassEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl GlassEngine {
    pub fn new() -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(8))
            .timeout(Duration::from_secs(15))
            .redirect(reqwest::redirect::Policy::limited(6))
            .user_agent("caprun-glass/0.1 (Zero-JS Bare-Metal Reader)")
            .build()
            .expect("reqwest client");
        Self { client }
    }

    pub async fn browse(&self, raw_url: &str) -> Result<GlassPage, String> {
        let norm = normalize_url(raw_url);
        let parsed = Url::parse(&norm).map_err(|_| "Enter a valid http:// or https:// URL.".to_string())?;
        if parsed.scheme() != "http" && parsed.scheme() != "https" {
            return Err("Only http:// and https:// URLs are allowed in Gear 1.".into());
        }

        let host = parsed.host_str().unwrap_or("").to_ascii_lowercase();
        let dom = base_domain(&host);
        if is_blocked_tracker_host(&host) {
            return Err(format!("Muzzle blocked known tracker/ad host '{host}' before connecting."));
        }

        // Run Zero-JS HTTP fetch and RDAP domain-age lookup concurrently
        let fetch_fut = self.client.get(parsed.as_str()).send();
        let rdap_fut = lookup_rdap_age_days(&self.client, &dom);
        let (resp_res, domain_age_days) = tokio::join!(fetch_fut, rdap_fut);

        let resp = resp_res.map_err(|e| format!("Fetch failed: {e}"))?;
        let http_status = resp.status().as_u16();
        let final_url = resp.url().to_string();
        let final_parsed = resp.url().clone();

        let bytes = resp.bytes().await.map_err(|e| format!("Read error: {e}"))?;
        let raw_bytes = bytes.len();
        let raw_sha256 = sha256_hex(&bytes);
        let html = String::from_utf8_lossy(&bytes);

        let title = extract_title(&html).unwrap_or_else(|| dom.clone());
        let (safe_html, plain_text, scripts_stripped, pixels_stripped) =
            sanitize_zero_js(&html, &final_parsed);

        let mut warnings = Vec::new();
        if let Some(days) = domain_age_days {
            if days <= 30 {
                warnings.push(format!("Newly registered domain: '{dom}' is only {days} day(s) old."));
            }
        }
        if let Some(clickfix) = redactor::detect_clickfix(&plain_text) {
            warnings.push(format!("ClickFix shell lure detected in page text: {clickfix}"));
        }
        if parsed.scheme() == "http" && !final_url.starts_with("https://") {
            warnings.push("Unencrypted HTTP connection (no TLS).".into());
        }
        if scripts_stripped > 0 {
            warnings.push(format!(
                "Neutralized {scripts_stripped} <script>/<iframe> block(s) — zero JS executed."
            ));
        }

        let tos_flags = detect_tos_red_flags(&plain_text);
        let extractive_summary = extractive_summarize(&plain_text, 4);

        let is_red = warnings.iter().any(|w| w.contains("ClickFix") || w.contains("Newly registered"));
        let is_yellow = !is_red && (warnings.iter().any(|w| w.contains("Unencrypted")) || !tos_flags.is_empty());
        let verdict = if is_red {
            "RED"
        } else if is_yellow {
            "YELLOW"
        } else {
            "GREEN"
        };

        Ok(GlassPage {
            url: norm,
            final_url,
            domain: dom,
            http_status,
            title,
            verdict: verdict.into(),
            warnings,
            domain_age_days,
            scripts_stripped,
            pixels_stripped,
            raw_bytes,
            raw_sha256,
            safe_html,
            plain_text,
            tos_flags,
            extractive_summary,
        })
    }
}

/// Pure-Rust Zero-JS HTML sanitizer & link rewriter.
/// Strips script/style/iframe/object/svg blocks, blocks tracking pixels, and rewrites links
/// to `data-glass-url` so every click stays inside Gear 1.
fn sanitize_zero_js(html: &str, base: &Url) -> (String, String, usize, usize) {
    let low = html.to_ascii_lowercase();
    let bytes = html.as_bytes();
    let mut safe = String::with_capacity(html.len().min(64 * 1024));
    let mut plain = String::with_capacity(html.len().min(32 * 1024));
    let mut scripts_stripped = 0usize;
    let mut pixels_stripped = 0usize;

    let mut i = 0usize;
    let mut skip_until: Option<&str> = None;

    while i < bytes.len() && safe.len() < 180_000 {
        if let Some(end_tag) = skip_until {
            if let Some(rel) = low[i..].find(end_tag) {
                i += rel + end_tag.len();
                skip_until = None;
                continue;
            } else {
                break;
            }
        }

        if bytes[i] == b'<' {
            let Some(gt_rel) = html[i..].find('>') else { break };
            let tag_raw = &html[i..=i + gt_rel];
            let tag_low = &low[i..=i + gt_rel];
            i += gt_rel + 1;

            // Skip comments & doctype
            if tag_low.starts_with("<!--") || tag_low.starts_with("<!") {
                continue;
            }

            // Drop active / non-content containers completely
            for (open, close, count_as_script) in [
                ("<script", "</script>", true),
                ("<iframe", "</iframe>", true),
                ("<object", "</object>", true),
                ("<style", "</style>", false),
                ("<svg", "</svg>", false),
                ("<noscript", "</noscript>", false),
            ] {
                if tag_low.starts_with(open) {
                    if count_as_script {
                        scripts_stripped += 1;
                    }
                    if !tag_low.ends_with("/>") {
                        skip_until = Some(close);
                    }
                    break;
                }
            }
            if skip_until.is_some() {
                continue;
            }

            // Tracking pixel & image check
            if tag_low.starts_with("<img") {
                let is_pixel = tag_low.contains("width=\"1\"")
                    || tag_low.contains("width='1'")
                    || tag_low.contains("height=\"1\"")
                    || tag_low.contains("/track")
                    || tag_low.contains("/pixel")
                    || tag_low.contains("beacon")
                    || tag_low.contains("open.gif");
                if is_pixel {
                    pixels_stripped += 1;
                }
                continue;
            }

            // Allow clean semantic tags only (zero inline event handlers or styles)
            let name = extract_tag_name(tag_low);
            match name {
                "h1" | "h2" | "h3" | "h4" | "p" | "ul" | "ol" | "li" | "blockquote" | "pre"
                | "code" | "strong" | "b" | "em" | "i" | "br" | "hr" => {
                    if tag_low.starts_with("</") {
                        safe.push_str(&format!("</{name}>"));
                        plain.push('\n');
                    } else if name == "br" || name == "hr" {
                        safe.push_str(&format!("<{name}>"));
                        plain.push('\n');
                    } else {
                        safe.push_str(&format!("<{name}>"));
                    }
                }
                "a" => {
                    if tag_low.starts_with("</") {
                        safe.push_str("</a>");
                    } else if let Some(href) = extract_attr(tag_raw, "href") {
                        if let Ok(resolved) = base.join(&href) {
                            if resolved.scheme() == "http" || resolved.scheme() == "https" {
                                let esc = escape_html(resolved.as_str());
                                safe.push_str(&format!(
                                    "<a href=\"#\" class=\"glass-link\" data-glass-url=\"{esc}\">"
                                ));
                            }
                        }
                    }
                }
                "div" | "section" | "article" | "tr" => {
                    if tag_low.starts_with("</") {
                        plain.push('\n');
                    }
                }
                _ => {}
            }
            continue;
        }

        // Plain text node
        let next_lt = html[i..].find('<').unwrap_or(html.len() - i);
        let chunk = &html[i..i + next_lt];
        i += next_lt;
        let decoded = decode_basic_entities(chunk);
        let trimmed = decoded.split_whitespace().collect::<Vec<_>>().join(" ");
        if !trimmed.is_empty() {
            safe.push_str(&escape_html(&trimmed));
            safe.push(' ');
            plain.push_str(&trimmed);
            plain.push(' ');
        }
    }

    let clean_plain = plain
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join("\n");

    (safe, clean_plain, scripts_stripped, pixels_stripped)
}

fn detect_tos_red_flags(text: &str) -> Vec<String> {
    let low = text.to_ascii_lowercase();
    let checks = [
        ("binding arbitration", "Mandatory binding arbitration clause detected."),
        ("class action waiver", "Class action waiver language detected."),
        ("waive any right to a jury", "Jury trial waiver detected."),
        ("sell your personal", "Mentions selling personal information."),
        ("automatically renew", "Auto-renewal billing terms detected."),
        ("non-refundable", "Non-refundable payment clause detected."),
        ("share your data with third", "Third-party data sharing clause detected."),
    ];
    checks
        .iter()
        .filter(|(needle, _)| low.contains(needle))
        .map(|(_, msg)| (*msg).to_string())
        .collect()
}

fn extractive_summarize(text: &str, max_sentences: usize) -> Vec<String> {
    let mut out = Vec::new();
    for line in text.lines() {
        for sent in line.split(". ") {
            let s = sent.trim();
            if s.len() >= 45 && s.len() <= 260 && !s.starts_with("http") {
                let with_dot = if s.ends_with('.') || s.ends_with('?') || s.ends_with('!') {
                    s.to_string()
                } else {
                    format!("{s}.")
                };
                out.push(with_dot);
                if out.len() >= max_sentences {
                    return out;
                }
            }
        }
    }
    out
}

fn is_blocked_tracker_host(host: &str) -> bool {
    const BLOCKED: &[&str] = &[
        "doubleclick.net",
        "googlesyndication.com",
        "google-analytics.com",
        "scorecardresearch.com",
        "adservice.google.com",
        "facebook.net",
        "taboola.com",
        "outbrain.com",
    ];
    BLOCKED.iter().any(|b| host == *b || host.ends_with(&format!(".{b}")))
}

async fn lookup_rdap_age_days(client: &reqwest::Client, domain: &str) -> Option<i64> {
    if domain.is_empty() || domain == "localhost" || domain.parse::<std::net::IpAddr>().is_ok() {
        return None;
    }
    let resp = client
        .get(format!("https://rdap.org/domain/{domain}"))
        .timeout(Duration::from_secs(3))
        .send()
        .await
        .ok()?;
    let v: serde_json::Value = resp.json().await.ok()?;
    for ev in v.get("events")?.as_array()? {
        if ev.get("eventAction")?.as_str()?.eq_ignore_ascii_case("registration") {
            let ymd = ev.get("eventDate")?.as_str()?.get(0..10)?;
            let mut p = ymd.split('-');
            let (y, m, d): (i64, i64, i64) = (p.next()?.parse().ok()?, p.next()?.parse().ok()?, p.next()?.parse().ok()?);
            let y2 = if m <= 2 { y - 1 } else { y };
            let era = if y2 >= 0 { y2 } else { y2 - 399 } / 400;
            let yoe = y2 - era * 400;
            let mp = if m > 2 { m - 3 } else { m + 9 };
            let doy = (153 * mp + 2) / 5 + d - 1;
            let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
            let reg_days = era * 146097 + doe - 719468;
            let now_days = (SystemTime::now().duration_since(UNIX_EPOCH).ok()?.as_secs() / 86400) as i64;
            return Some((now_days - reg_days).max(0));
        }
    }
    None
}

fn extract_title(html: &str) -> Option<String> {
    let low = html.to_ascii_lowercase();
    let s = low.find("<title")?;
    let after = &html[s..];
    let gt = after.find('>')?;
    let body = &after[gt + 1..];
    let end = body.to_ascii_lowercase().find("</title>")?;
    let title = decode_basic_entities(&body[..end]).split_whitespace().collect::<Vec<_>>().join(" ");
    if title.is_empty() { None } else { Some(title) }
}

fn extract_tag_name(tag_low: &str) -> &str {
    let trimmed = tag_low.trim_start_matches('<').trim_start_matches('/');
    trimmed
        .split(|c: char| c.is_whitespace() || c == '>' || c == '/')
        .next()
        .unwrap_or("")
}

fn extract_attr(tag: &str, attr: &str) -> Option<String> {
    let low = tag.to_ascii_lowercase();
    let needle = format!("{attr}=");
    let pos = low.find(&needle)? + needle.len();
    let rest = tag[pos..].trim_start();
    if let Some(q) = rest.chars().next() {
        if q == '"' || q == '\'' {
            let inner = &rest[1..];
            let end = inner.find(q)?;
            return Some(inner[..end].to_string());
        }
    }
    let end = rest.find(|c: char| c.is_whitespace() || c == '>').unwrap_or(rest.len());
    Some(rest[..end].to_string())
}

fn decode_basic_entities(s: &str) -> String {
    s.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&nbsp;", " ")
}

fn escape_html(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn normalize_url(raw: &str) -> String {
    let s = raw.trim();
    if s.starts_with("http://") || s.starts_with("https://") {
        s.to_string()
    } else {
        format!("https://{s}")
    }
}

fn base_domain(host: &str) -> String {
    let h = host.trim().trim_end_matches('.').to_ascii_lowercase();
    let parts: Vec<&str> = h.split('.').collect();
    if parts.len() <= 2 {
        h
    } else {
        format!("{}.{}", parts[parts.len() - 2], parts[parts.len() - 1])
    }
}

// ==================== GEAR 2: CAPABILITY-GATED INTERACTIVE SANDBOX ====================

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct OriginCapability {
    pub origin: String,
    pub allow_scripts: bool,
    pub allow_forms: bool,
    pub allow_same_origin: bool,
    pub allow_popups: bool,
    pub granted_at: u64,
}

impl OriginCapability {
    pub fn sandbox_attr(&self) -> String {
        let mut tokens = Vec::new();
        if self.allow_scripts { tokens.push("allow-scripts"); }
        if self.allow_forms { tokens.push("allow-forms"); }
        if self.allow_same_origin { tokens.push("allow-same-origin"); }
        if self.allow_popups { tokens.push("allow-popups"); }
        tokens.join(" ")
    }
}

#[derive(Clone, Default)]
pub struct Gear2Registry {
    grants: std::sync::Arc<std::sync::Mutex<std::collections::BTreeMap<String, OriginCapability>>>,
}

impl Gear2Registry {
    pub fn grant(&self, cap: OriginCapability) -> OriginCapability {
        let mut map = self.grants.lock().unwrap();
        map.insert(cap.origin.clone(), cap.clone());
        cap
    }

    pub fn revoke(&self, origin: &str) -> bool {
        let mut map = self.grants.lock().unwrap();
        map.remove(origin).is_some()
    }

    pub fn list(&self) -> Vec<OriginCapability> {
        let map = self.grants.lock().unwrap();
        map.values().cloned().collect()
    }

    pub fn get(&self, origin: &str) -> Option<OriginCapability> {
        let map = self.grants.lock().unwrap();
        map.get(origin).cloned()
    }
}
