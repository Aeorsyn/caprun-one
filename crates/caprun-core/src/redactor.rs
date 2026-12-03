use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub struct ScrubReport {
    pub scrubbed: String,
    pub findings: Vec<String>,
}

/// Pre-tokenization privacy wall: strips PEM keys, API keys, SSNs, and Luhn-valid cards locally.
pub fn scrub_text(input: &str) -> ScrubReport {
    let mut findings = Vec::new();
    let mut s = redact_pem(input, &mut findings);
    s = redact_api_keys(&s, &mut findings);
    s = redact_ssns(&s, &mut findings);
    s = redact_cards(&s, &mut findings);
    ScrubReport { scrubbed: s, findings }
}

pub fn detect_clickfix(input: &str) -> Option<&'static str> {
    let low = input.to_ascii_lowercase();
    for (a, b, lbl) in [
        ("curl ", "| sh", "ClickFix curl|sh lure"),
        ("curl ", "| bash", "ClickFix curl|bash lure"),
        ("wget ", "| sh", "ClickFix wget|sh lure"),
        ("powershell", "-enc", "Encoded PowerShell payload"),
        ("iwr ", "| iex", "PowerShell IWR|IEX dropper"),
        ("bash -i >&", "/dev/tcp/", "Reverse shell payload"),
    ] {
        if low.contains(a) && low.contains(b) {
            return Some(lbl);
        }
    }
    None
}

fn redact_pem(input: &str, findings: &mut Vec<String>) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(start) = rest.find("-----BEGIN ") {
        out.push_str(&rest[..start]);
        let after = &rest[start..];
        if let Some(end_rel) = after.find("-----END ") {
            let tail = after[end_rel + 9..]
                .find("-----")
                .map(|k| end_rel + 9 + k + 5)
                .unwrap_or(after.len());
            findings.push("PRIVATE_KEY".into());
            out.push_str("[REDACTED_PRIVATE_KEY]");
            rest = &after[tail..];
            continue;
        }
        out.push_str("-----BEGIN ");
        rest = &rest[start + 11..];
    }
    out.push_str(rest);
    out
}

fn redact_api_keys(input: &str, findings: &mut Vec<String>) -> String {
    let prefixes = [
        ("sk_live_", "STRIPE_KEY"),
        ("sk_test_", "STRIPE_KEY"),
        ("sk-proj-", "OPENAI_KEY"),
        ("sk-", "API_KEY"),
        ("ghp_", "GITHUB_TOKEN"),
        ("AKIA", "AWS_KEY"),
        ("AIza", "GOOGLE_KEY"),
    ];
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let mut hit = false;
        for (pfx, label) in prefixes {
            if input[i..].starts_with(pfx) {
                let mut end = i + pfx.len();
                while end < bytes.len()
                    && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_' || bytes[end] == b'-')
                {
                    end += 1;
                }
                if end - i >= 16 {
                    findings.push((*label).into());
                    out.push_str(&format!("[REDACTED_{label}]"));
                    i = end;
                    hit = true;
                    break;
                }
            }
        }
        if !hit {
            if let Some(ch) = input[i..].chars().next() {
                out.push(ch);
                i += ch.len_utf8();
            } else {
                break;
            }
        }
    }
    out
}

fn redact_ssns(input: &str, findings: &mut Vec<String>) -> String {
    let b = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < b.len() {
        let prev_ok = i == 0 || !b[i - 1].is_ascii_digit();
        if prev_ok
            && i + 11 <= b.len()
            && b[i].is_ascii_digit()
            && b[i + 1].is_ascii_digit()
            && b[i + 2].is_ascii_digit()
            && b[i + 3] == b'-'
            && b[i + 4].is_ascii_digit()
            && b[i + 5].is_ascii_digit()
            && b[i + 6] == b'-'
            && b[i + 7].is_ascii_digit()
            && b[i + 8].is_ascii_digit()
            && b[i + 9].is_ascii_digit()
            && b[i + 10].is_ascii_digit()
            && (i + 11 == b.len() || !b[i + 11].is_ascii_digit())
        {
            findings.push("SSN".into());
            out.push_str("[REDACTED_SSN]");
            i += 11;
            continue;
        }
        if let Some(ch) = input[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

fn redact_cards(input: &str, findings: &mut Vec<String>) -> String {
    let b = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < b.len() {
        let prev_ok = i == 0 || !b[i - 1].is_ascii_digit();
        if prev_ok && b[i].is_ascii_digit() {
            let mut end = i;
            let mut digits = Vec::new();
            while end < b.len() && digits.len() <= 19 {
                if b[end].is_ascii_digit() {
                    digits.push(b[end] - b'0');
                    end += 1;
                } else if (b[end] == b' ' || b[end] == b'-')
                    && end + 1 < b.len()
                    && b[end + 1].is_ascii_digit()
                {
                    end += 1;
                } else {
                    break;
                }
            }
            let next_ok = end == b.len() || !b[end].is_ascii_digit();
            if next_ok && (13..=19).contains(&digits.len()) && luhn_valid(&digits) {
                findings.push("CREDIT_CARD".into());
                out.push_str("[REDACTED_CARD]");
                i = end;
                continue;
            }
        }
        if let Some(ch) = input[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

fn luhn_valid(digits: &[u8]) -> bool {
    let mut sum = 0u32;
    let mut dbl = false;
    for &d in digits.iter().rev() {
        let mut v = d as u32;
        if dbl {
            v *= 2;
            if v > 9 {
                v -= 9;
            }
        }
        sum += v;
        dbl = !dbl;
    }
    sum % 10 == 0
}
