use crate::gguf::MappedGguf;
use serde::Serialize;
use std::collections::HashMap;
use std::time::Instant;

const MAX_SEQ: usize = 512;

#[derive(Clone, Debug, Serialize)]
pub struct GenerateReport {
    pub prompt: String,
    pub output: String,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub elapsed_ms: f64,
    pub tokens_per_sec: f64,
    pub rss_mb_after: f64,
}

pub fn generate_bitnet(model: &MappedGguf, prompt: &str, max_new_tokens: usize) -> Result<GenerateReport, String> {
    let dim = model.meta.embedding_length.ok_or("Missing embedding_length in GGUF")? as usize;
    let n_layers = model.meta.block_count.ok_or("Missing block_count in GGUF")? as usize;
    let n_heads = model.meta.head_count.ok_or("Missing head_count in GGUF")? as usize;
    let n_kv_heads = model.meta.head_count_kv.unwrap_or(n_heads as u64) as usize;
    let embd = model
        .tensor_by_name("token_embd.weight")
        .ok_or("Full model missing 'token_embd.weight' (demo GGUF has 1 tensor only)")?;
    let lm_head = model.tensor_by_name("output.weight").unwrap_or(embd);

    let ffn_gate0 = model
        .tensor_by_name("blk.0.ffn_gate.weight")
        .ok_or("Missing 'blk.0.ffn_gate.weight'")?;
    let hidden_dim = ffn_gate0.dims[1] as usize;
    let head_dim = dim / n_heads;
    let kv_dim = n_kv_heads * head_dim;
    let vocab_size = lm_head.dims[1] as usize;

    let mut prompt_ids = encode_greedy(&model.vocab, prompt, model.meta.bos_token_id);
    if prompt_ids.len() > MAX_SEQ - 8 {
        prompt_ids.truncate(MAX_SEQ - 8);
    }
    let prompt_tokens = prompt_ids.len();

    let mut k_cache = vec![0.0f32; n_layers * MAX_SEQ * kv_dim];
    let mut v_cache = vec![0.0f32; n_layers * MAX_SEQ * kv_dim];

    let mut x = vec![0.0f32; dim];
    let mut xb = vec![0.0f32; dim];
    let mut xb2 = vec![0.0f32; dim];
    let mut q = vec![0.0f32; dim];
    let mut k = vec![0.0f32; kv_dim];
    let mut v = vec![0.0f32; kv_dim];
    let mut att = vec![0.0f32; MAX_SEQ];
    let mut gate = vec![0.0f32; hidden_dim];
    let mut up = vec![0.0f32; hidden_dim];
    let mut hb = vec![0.0f32; hidden_dim];
    let mut q_in_dim = vec![0i8; dim];
    let mut q_in_hid = vec![0i8; hidden_dim];
    let mut logits = vec![0.0f32; vocab_size];

    let eps = model.meta.rms_eps;
    let rope_base = model.meta.rope_freq_base;
    let out_norm_w = model.read_1d_f32("output_norm.weight")?;
    let eot_id = model
        .vocab
        .iter()
        .position(|t| t == "<|eot_id|>" || t == "<|end_of_text|>")
        .map(|i| i as u32)
        .unwrap_or(128009);

    let t0 = Instant::now();
    let mut generated_ids: Vec<u32> = Vec::new();
    let mut next_tok = prompt_ids[0];
    let mut rng_state: u64 = 0xD1B5_4A32_D192_ED03 ^ (prompt.len() as u64);
    let total_steps = (prompt_tokens + max_new_tokens).min(MAX_SEQ);

    for pos in 0..total_steps {
        model.embed_row(embd, next_tok as usize, &mut x)?;

        for l in 0..n_layers {
            let anorm = model.read_1d_f32(&format!("blk.{l}.attn_norm.weight"))?;
            rmsnorm(&mut xb, &x, &anorm, eps);

            let act_s = quantize_absmax_i8(&xb, &mut q_in_dim);
            bitlinear(model, &format!("blk.{l}.attn_q.weight"), &q_in_dim, act_s, &mut q)?;
            bitlinear(model, &format!("blk.{l}.attn_k.weight"), &q_in_dim, act_s, &mut k)?;
            bitlinear(model, &format!("blk.{l}.attn_v.weight"), &q_in_dim, act_s, &mut v)?;

            apply_rope(&mut q, n_heads, head_dim, pos, rope_base);
            apply_rope(&mut k, n_kv_heads, head_dim, pos, rope_base);

            let kv_off = (l * MAX_SEQ + pos) * kv_dim;
            k_cache[kv_off..kv_off + kv_dim].copy_from_slice(&k);
            v_cache[kv_off..kv_off + kv_dim].copy_from_slice(&v);

            let kv_mul = n_heads / n_kv_heads;
            let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
            xb.fill(0.0);
            for h in 0..n_heads {
                let qh = &q[h * head_dim..(h + 1) * head_dim];
                let kvh = h / kv_mul;
                for t in 0..=pos {
                    let koff = (l * MAX_SEQ + t) * kv_dim + kvh * head_dim;
                    let kh = &k_cache[koff..koff + head_dim];
                    let mut score = 0.0f32;
                    for d in 0..head_dim {
                        score += qh[d] * kh[d];
                    }
                    att[t] = score * inv_sqrt_d;
                }
                softmax(&mut att[..=pos]);
                let out_h = &mut xb[h * head_dim..(h + 1) * head_dim];
                for t in 0..=pos {
                    let a = att[t];
                    let voff = (l * MAX_SEQ + t) * kv_dim + kvh * head_dim;
                    let vh = &v_cache[voff..voff + head_dim];
                    for d in 0..head_dim {
                        out_h[d] += a * vh[d];
                    }
                }
            }

            if let Ok(sub_w) = model.read_1d_f32(&format!("blk.{l}.attn_sub_norm.weight")) {
                rmsnorm(&mut xb2, &xb, &sub_w, eps);
                xb.copy_from_slice(&xb2);
            }
            let o_s = quantize_absmax_i8(&xb, &mut q_in_dim);
            bitlinear(model, &format!("blk.{l}.attn_output.weight"), &q_in_dim, o_s, &mut xb2)?;
            for i in 0..dim {
                x[i] += xb2[i];
            }

            let fnorm = model.read_1d_f32(&format!("blk.{l}.ffn_norm.weight"))?;
            rmsnorm(&mut xb, &x, &fnorm, eps);
            let f_s = quantize_absmax_i8(&xb, &mut q_in_dim);
            bitlinear(model, &format!("blk.{l}.ffn_gate.weight"), &q_in_dim, f_s, &mut gate)?;
            bitlinear(model, &format!("blk.{l}.ffn_up.weight"), &q_in_dim, f_s, &mut up)?;

            for i in 0..hidden_dim {
                let g = gate[i].max(0.0);
                hb[i] = (g * g) * up[i];
            }
            if let Ok(fsub) = model.read_1d_f32(&format!("blk.{l}.ffn_sub_norm.weight")) {
                rmsnorm_inplace(&mut hb, &fsub, eps);
            }
            let d_s = quantize_absmax_i8(&hb, &mut q_in_hid);
            bitlinear(model, &format!("blk.{l}.ffn_down.weight"), &q_in_hid, d_s, &mut xb2)?;
            for i in 0..dim {
                x[i] += xb2[i];
            }
        }

        if pos + 1 < prompt_tokens {
            next_tok = prompt_ids[pos + 1];
            continue;
        }

        rmsnorm(&mut xb, &x, &out_norm_w, eps);
        model.matvec_dense_f32(lm_head, &xb, &mut logits)?;

        // Repetition penalty (1.12) across recently generated tokens
        for &prev_id in generated_ids.iter().rev().take(48) {
            let idx = prev_id as usize;
            if idx < logits.len() {
                if logits[idx] > 0.0 {
                    logits[idx] /= 1.12;
                } else {
                    logits[idx] *= 1.12;
                }
            }
        }

        // Tuned sampling: temperature=0.45, top_p=0.88 for crisp, non-repetitive output
        next_tok = sample_top_p(&mut logits, 0.45, 0.88, &mut rng_state) as u32;
        if next_tok == model.meta.eos_token_id || next_tok == eot_id {
            break;
        }
        generated_ids.push(next_tok);
    }

    let elapsed = t0.elapsed();
    let elapsed_ms = (elapsed.as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
    let gen_n = generated_ids.len();
    let tps = ((gen_n as f64 / elapsed.as_secs_f64().max(1e-6)) * 100.0).round() / 100.0;
    let output = decode_tokens(&model.vocab, &generated_ids);

    Ok(GenerateReport {
        prompt: prompt.to_string(),
        output,
        prompt_tokens,
        generated_tokens: gen_n,
        elapsed_ms,
        tokens_per_sec: tps,
        rss_mb_after: crate::read_process_rss_mb(),
    })
}

fn sample_top_p(logits: &mut [f32], temp: f32, top_p: f32, rng: &mut u64) -> usize {
    if temp <= 0.01 {
        return logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0);
    }
    let inv_t = 1.0 / temp;
    let mut max_v = f32::NEG_INFINITY;
    for v in logits.iter_mut() {
        *v *= inv_t;
        if *v > max_v { max_v = *v; }
    }
    // Keep top-40 candidates before nucleus cutoff to stay microsecond-fast
    let mut top: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .filter(|(_, &v)| v > max_v - 12.0)
        .map(|(i, &v)| (i, (v - max_v).exp()))
        .collect();
    top.sort_by(|a, b| b.1.total_cmp(&a.1));
    top.truncate(40);

    let sum: f32 = top.iter().map(|(_, p)| *p).sum::<f32>().max(1e-9);
    let mut cum = 0.0f32;
    let mut cut = top.len();
    for (idx, (_, p)) in top.iter().enumerate() {
        cum += *p / sum;
        if cum >= top_p {
            cut = idx + 1;
            break;
        }
    }
    let nucleus = &top[..cut];
    let n_sum: f32 = nucleus.iter().map(|(_, p)| *p).sum::<f32>().max(1e-9);

    *rng ^= *rng << 13;
    *rng ^= *rng >> 7;
    *rng ^= *rng << 17;
    let r = ((*rng & 0xFFFF_FFFF) as f32 / (u32::MAX as f32)) * n_sum;
    let mut acc = 0.0f32;
    for &(id, p) in nucleus {
        acc += p;
        if acc >= r {
            return id;
        }
    }
    nucleus[0].0
}

fn bitlinear(model: &MappedGguf, name: &str, q_in: &[i8], act_scale: f32, out: &mut [f32]) -> Result<(), String> {
    let t = model
        .tensor_by_name(name)
        .ok_or_else(|| format!("Missing BitLinear tensor '{name}'"))?;
    let _ = model.matvec_ternary_i8(t, q_in, out)?;
    if (act_scale - 1.0).abs() > 1e-7 {
        for v in out.iter_mut() {
            *v *= act_scale;
        }
    }
    Ok(())
}

fn quantize_absmax_i8(x: &[f32], out: &mut [i8]) -> f32 {
    let mut amax = 0.0f32;
    for &v in x {
        let a = v.abs();
        if a > amax { amax = a; }
    }
    let scale = (amax / 127.0).max(1e-8);
    let inv = 1.0 / scale;
    for (o, &v) in out.iter_mut().zip(x.iter()) {
        *o = (v * inv).round().clamp(-127.0, 127.0) as i8;
    }
    scale
}

fn rmsnorm(out: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0 / ((ss / x.len() as f32) + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * w[i];
    }
}

fn rmsnorm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0 / ((ss / x.len() as f32) + eps).sqrt();
    for i in 0..x.len() {
        x[i] = x[i] * inv * w[i];
    }
}

fn apply_rope(vec: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, base: f32) {
    let half = head_dim / 2;
    for h in 0..n_heads {
        let slice = &mut vec[h * head_dim..(h + 1) * head_dim];
        for i in 0..half {
            let freq = 1.0 / base.powf((2 * i) as f32 / head_dim as f32);
            let angle = (pos as f32) * freq;
            let (sin_a, cos_a) = angle.sin_cos();
            let v0 = slice[2 * i];
            let v1 = slice[2 * i + 1];
            slice[2 * i] = v0 * cos_a - v1 * sin_a;
            slice[2 * i + 1] = v0 * sin_a + v1 * cos_a;
        }
    }
}

fn softmax(x: &mut [f32]) {
    let mut max_v = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > max_v { max_v = v; }
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max_v).exp();
        sum += *v;
    }
    let inv = 1.0 / sum.max(1e-9);
    for v in x.iter_mut() {
        *v *= inv;
    }
}

fn encode_greedy(vocab: &[String], text: &str, bos_id: u32) -> Vec<u32> {
    let mut ids = vec![bos_id];
    if vocab.is_empty() {
        return ids;
    }
    let mut map: HashMap<&str, u32> = HashMap::with_capacity(vocab.len());
    for (i, tok) in vocab.iter().enumerate() {
        map.entry(tok.as_str()).or_insert(i as u32);
    }
    let uses_g = map.contains_key("Ġthe") || map.contains_key("Ġ");
    let norm = if uses_g {
        text.replace(' ', "Ġ").replace('\n', "Ċ")
    } else {
        text.replace(' ', "▁")
    };

    let bytes = norm.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let max_len = (bytes.len() - i).min(32);
        let mut matched = false;
        for len in (1..=max_len).rev() {
            if norm.is_char_boundary(i + len) {
                if let Some(&id) = map.get(&norm[i..i + len]) {
                    ids.push(id);
                    i += len;
                    matched = true;
                    break;
                }
            }
        }
        if !matched {
            i += 1;
        }
    }
    ids
}

fn decode_tokens(vocab: &[String], ids: &[u32]) -> String {
    let mut raw = String::new();
    for &id in ids {
        if let Some(tok) = vocab.get(id as usize) {
            raw.push_str(tok);
        }
    }
    raw.replace('Ġ', " ").replace('▁', " ").replace('Ċ', "\n")
}
