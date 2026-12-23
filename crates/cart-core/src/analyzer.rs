use std::collections::BTreeSet;

use anyhow::{Context, Result};
use regex::Regex;
use serde::{Deserialize, Serialize};

pub const MAX_BLOCKERS: usize = 3;

#[derive(Debug, Clone, Deserialize)]
pub struct ProtocolDslPack {
    pub schema: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub rules: Vec<ProtocolDslRule>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ProtocolDslRule {
    pub id: String,
    pub kind: String,
    pub severity: String,
    pub description: String,
    #[serde(default)]
    pub path_regex: String,
    #[serde(default)]
    pub fn_regex: String,
    #[serde(default)]
    pub guard_regex: String,
    #[serde(default)]
    pub sink_regex: String,
    #[serde(default)]
    pub field_regex: String,
    #[serde(default)]
    pub required_call_regex: String,
}

#[derive(Debug, Clone)]
pub struct DiffLine {
    pub new_line: usize,
    pub text: String,
}

#[derive(Debug, Clone)]
pub struct DiffHunk {
    pub file: String,
    pub header_fn: String,
    pub added_lines: Vec<DiffLine>,
    pub full_lines: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Finding {
    pub rule_id: String,
    pub source: String,
    pub severity: String,
    pub file: String,
    pub line: usize,
    pub title: String,
    pub detail: String,
    pub fix: String,
    pub snippet: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct AnalysisSummary {
    pub detected_archetype: String,
    pub files_scanned: usize,
    pub added_lines: usize,
    pub dsl_rules_loaded: usize,
    pub verdict: String,
    pub findings: Vec<Finding>,
    pub feature_vector_l1: f32,
}

pub fn parse_protocol_dsl(yaml_bytes: &[u8]) -> Result<ProtocolDslPack> {
    serde_yaml::from_slice(yaml_bytes).context("failed to parse invariants.dsl.yaml")
}

pub fn parse_unified_diff(diff_text: &str) -> Vec<DiffHunk> {
    let mut hunks = Vec::new();
    let mut current_file = String::new();
    let mut current_hunk: Option<DiffHunk> = None;
    let mut cur_new_line: usize = 0;

    let re_hunk = Regex::new(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@(.*)$").unwrap();

    for raw_line in diff_text.lines() {
        let line = raw_line.trim_end_matches('\r');
        if let Some(rest) = line.strip_prefix("+++ ") {
            if let Some(h) = current_hunk.take() {
                hunks.push(h);
            }
            let path = rest.trim().trim_start_matches("b/");
            if path != "/dev/null" {
                current_file = path.to_string();
            }
            continue;
        }
        if let Some(caps) = re_hunk.captures(line) {
            if let Some(h) = current_hunk.take() {
                hunks.push(h);
            }
            cur_new_line = caps[1].parse::<usize>().unwrap_or(1);
            let header_fn = caps[2].trim().to_string();
            current_hunk = Some(DiffHunk {
                file: current_file.clone(),
                header_fn,
                added_lines: Vec::new(),
                full_lines: Vec::new(),
            });
            continue;
        }
        if let Some(h) = current_hunk.as_mut() {
            if let Some(added) = line.strip_prefix('+') {
                if !line.starts_with("+++") {
                    h.added_lines.push(DiffLine {
                        new_line: cur_new_line,
                        text: added.to_string(),
                    });
                    h.full_lines.push(added.to_string());
                    cur_new_line += 1;
                }
            } else if line.starts_with('-') && !line.starts_with("---") {
                // Removed line does not advance new_line
            } else if let Some(ctx) = line.strip_prefix(' ') {
                h.full_lines.push(ctx.to_string());
                cur_new_line += 1;
            }
        }
    }
    if let Some(h) = current_hunk.take() {
        hunks.push(h);
    }
    hunks
}

pub fn infer_local_archetype(hunks: &[DiffHunk], repo_hint: Option<&str>) -> String {
    let mut joined = String::new();
    if let Some(r) = repo_hint {
        joined.push_str(&r.to_lowercase());
        joined.push(' ');
    }
    for h in hunks {
        joined.push_str(&h.file.to_lowercase());
        joined.push(' ');
    }
    if joined.contains("bridge") || joined.contains("vault") || joined.contains("wormhole") {
        return "bridge_escrow".to_string();
    }
    if joined.contains("cosmos")
        || joined.contains("ibc")
        || joined.contains("keeper")
        || joined.contains(".go")
    {
        return "go_cosmos_chain".to_string();
    }
    if joined.contains("reth")
        || joined.contains("optimism")
        || joined.contains("base/")
        || joined.contains("prune")
        || joined.contains("state")
    {
        return "rust_l1_execution".to_string();
    }
    if joined.contains(".rs") {
        return "L1_CONSENSUS_CLIENT".to_string();
    }
    "GENERIC_RUST_C".to_string()
}

pub fn build_diff_feature_vector(hunks: &[DiffHunk], findings: &[Finding]) -> [f32; 64] {
    let mut feat = [0.0f32; 64];
    for (idx, h) in hunks.iter().enumerate() {
        let bucket = idx & 31;
        feat[bucket] += (h.added_lines.len() as f32).min(20.0) / 20.0;
        let f_low = h.file.to_lowercase();
        if f_low.ends_with(".rs") {
            feat[32] += 1.0;
        }
        if f_low.ends_with(".go") {
            feat[33] += 1.0;
        }
        if f_low.contains("bridge") || f_low.contains("vault") {
            feat[34] += 1.0;
        }
        if f_low.contains("state") || f_low.contains("prune") || f_low.contains("trie") {
            feat[35] += 1.0;
        }
        if f_low.contains("keeper") || f_low.contains("settlement") {
            feat[36] += 1.0;
        }
        for l in &h.added_lines {
            let hash = l.text.bytes().fold(0usize, |acc, b| {
                acc.wrapping_mul(31).wrapping_add(b as usize)
            });
            feat[37 + (hash % 20)] += 0.1;
        }
    }
    feat[60] = findings.len() as f32;
    feat[61] = findings
        .iter()
        .filter(|f| f.severity.eq_ignore_ascii_case("CRITICAL"))
        .count() as f32;
    feat[62] = findings
        .iter()
        .filter(|f| f.source.starts_with("cart-dsl"))
        .count() as f32;
    feat[63] = 1.0;
    feat
}

fn evaluate_dsl_rules(hunks: &[DiffHunk], dsl: &ProtocolDslPack) -> Vec<Finding> {
    let mut out = Vec::new();
    let re_mut = Regex::new(r"\.(?:retain|remove|insert|clear|push|pop|drain)\(|=").unwrap();
    for rule in &dsl.rules {
        let re_path = if rule.path_regex.is_empty() {
            None
        } else {
            Regex::new(&rule.path_regex).ok()
        };
        let re_fn = if rule.fn_regex.is_empty() {
            None
        } else {
            Regex::new(&rule.fn_regex).ok()
        };

        for hunk in hunks {
            let full_text = hunk.full_lines.join("\n");
            let fn_context = format!("{}\n{}", hunk.header_fn, full_text);

            if let Some(rp) = &re_path {
                if !rp.is_match(&hunk.file) {
                    continue;
                }
            }
            if let Some(rf) = &re_fn {
                if !rf.is_match(&fn_context) {
                    continue;
                }
            }

            match rule.kind.as_str() {
                "guard_dominates_sink" => {
                    let Ok(re_sink) = Regex::new(&rule.sink_regex) else {
                        continue;
                    };
                    let Ok(re_guard) = Regex::new(&rule.guard_regex) else {
                        continue;
                    };
                    let mut prefix_lines = String::new();
                    for dl in &hunk.added_lines {
                        if re_sink.is_match(&dl.text) {
                            // Guard must dominate BEFORE the sink executes in the hunk.
                            if !re_guard.is_match(&prefix_lines) && !re_guard.is_match(&dl.text) {
                                out.push(Finding {
                                    rule_id: rule.id.clone(),
                                    source: format!("cart-dsl:{}", dsl.name),
                                    severity: rule.severity.clone(),
                                    file: hunk.file.clone(),
                                    line: dl.new_line,
                                    title: format!("Protocol DSL invariant violation ({})", rule.id),
                                    detail: rule.description.clone(),
                                    fix: format!(
                                        "Enforce dominating guard matching `{}` before executing sink `{}`.",
                                        rule.guard_regex,
                                        dl.text.trim()
                                    ),
                                    snippet: dl.text.trim().to_string(),
                                });
                                break;
                            }
                        }
                        prefix_lines.push_str(&dl.text);
                        prefix_lines.push('\n');
                    }
                }
                "state_write_requires_call" => {
                    let Ok(re_field) = Regex::new(&rule.field_regex) else {
                        continue;
                    };
                    let Ok(re_req) = Regex::new(&rule.required_call_regex) else {
                        continue;
                    };
                    if let Some(dl) = hunk
                        .added_lines
                        .iter()
                        .find(|l| re_field.is_match(&l.text) && re_mut.is_match(&l.text))
                    {
                        if !re_req.is_match(&full_text) {
                            out.push(Finding {
                                rule_id: rule.id.clone(),
                                source: format!("cart-dsl:{}", dsl.name),
                                severity: rule.severity.clone(),
                                file: hunk.file.clone(),
                                line: dl.new_line,
                                title: format!("Coupled state invalidation missing ({})", rule.id),
                                detail: rule.description.clone(),
                                fix: format!(
                                    "Invoke coupled state invalidation (`{}`) alongside mutation of `{}`.",
                                    rule.required_call_regex,
                                    dl.text.trim()
                                ),
                                snippet: dl.text.trim().to_string(),
                            });
                        }
                    }
                }
                _ => {}
            }
        }
    }
    out
}

fn evaluate_builtin_16_gates(hunks: &[DiffHunk]) -> Vec<Finding> {
    let re_prune_mut = Regex::new(
        r"(?i)(block_states|state_map|trie_cache|overlay)\s*\.\s*(retain|remove|clear|drain)\(",
    )
    .unwrap();
    let re_cache_inval =
        Regex::new(r"(?i)(cached_derived_root\s*=\s*None|invalidate_derived|clear_derived_root)")
            .unwrap();
    let re_bridge_sink =
        Regex::new(r"(?i)\b(unlock_tokens|mint_tokens|release_funds|withdraw_erc20)\s*\(").unwrap();
    let re_bridge_guard =
        Regex::new(r"(?i)(verify_quorum|claimed_nonces|check_signature|verify_proof)").unwrap();
    let re_go_store =
        Regex::new(r"\b(SetPoolBalance|SendCoins|SetAccount|SetBalance)\s*\(").unwrap();
    let re_go_fallible =
        Regex::new(r"\b(DispatchIBC|SendPacket|CallContract|Transfer)\s*\(").unwrap();
    let re_go_rollback =
        Regex::new(r"(?i)(CacheContext|defer\s+.*Rollback|defer\s+.*rollback)").unwrap();
    let re_div_mul =
        Regex::new(r"\(\s*[A-Za-z_][A-Za-z0-9_]*\s*/\s*(?:10000|1000|100|BPS|DENOM)\s*\)\s*\*")
            .unwrap();
    let re_sqli = Regex::new(
        r#"(?i)(SELECT|INSERT|UPDATE|DELETE)\s+.*(\+\s*[a-zA-Z_]|fmt\.Sprintf\(|format!\()"#,
    )
    .unwrap();
    let re_cmd =
        Regex::new(r#"(?i)(exec\.Command\("sh",\s*"-c"|Command::new\("sh"\)|os\.system\()"#)
            .unwrap();
    let re_secret =
        Regex::new(r#"(?i)(sk_live_[0-9a-zA-Z]{16,}|ghp_[0-9a-zA-Z]{24,}|AKIA[0-9A-Z]{16})"#)
            .unwrap();
    let re_tls = Regex::new(
        r"(?i)(InsecureSkipVerify\s*:\s*true|danger_accept_invalid_certs\s*\(\s*true\s*\))",
    )
    .unwrap();
    let re_rust_unwrap = Regex::new(r"\.(unwrap|expect)\(\s*\)").unwrap();

    let mut out = Vec::new();
    for hunk in hunks {
        let full_text = hunk.full_lines.join("\n");

        // 1. L1-SL-CACHE-ROOT
        if let Some(dl) = hunk
            .added_lines
            .iter()
            .find(|l| re_prune_mut.is_match(&l.text))
        {
            if !re_cache_inval.is_match(&full_text) {
                out.push(Finding {
                    rule_id: "L1-SL-CACHE-ROOT".to_string(),
                    source: "gatediff-builtin".to_string(),
                    severity: "CRITICAL".to_string(),
                    file: hunk.file.clone(),
                    line: dl.new_line,
                    title: "State prune/reorg mutates block state without invalidating cached_derived_root".to_string(),
                    detail: "Mutating block_states or trie overlay without resetting cached_derived_root causes stale state-root consensus divergence.".to_string(),
                    fix: "Set `self.cached_derived_root = None;` (or call `invalidate_derived_root()`) before/after mutating block_states.".to_string(),
                    snippet: dl.text.trim().to_string(),
                });
            }
        }

        // 2. L1-AV-FASTPATH-BYPASS
        let mut prefix = String::new();
        for dl in &hunk.added_lines {
            if re_bridge_sink.is_match(&dl.text) && !re_bridge_guard.is_match(&prefix) {
                out.push(Finding {
                    rule_id: "L1-AV-FASTPATH-BYPASS".to_string(),
                    source: "gatediff-builtin".to_string(),
                    severity: "CRITICAL".to_string(),
                    file: hunk.file.clone(),
                    line: dl.new_line,
                    title: "Bridge unlock/mint fast-path executes before quorum & nonce verification".to_string(),
                    detail: "Early-return or allowlist branch unlocks funds without dominating verify_quorum and claimed_nonces replay protection.".to_string(),
                    fix: "Move `self.verify_quorum(&msg)?` and `self.claimed_nonces.insert(msg.nonce)` strictly before any unlock/mint return path.".to_string(),
                    snippet: dl.text.trim().to_string(),
                });
                break;
            }
            prefix.push_str(&dl.text);
            prefix.push('\n');
        }

        // 3. L1-SL-GO-TX-ROLLBACK
        if hunk.file.ends_with(".go")
            && re_go_store.is_match(&full_text)
            && re_go_fallible.is_match(&full_text)
            && !re_go_rollback.is_match(&full_text)
        {
            if let Some(dl) = hunk
                .added_lines
                .iter()
                .find(|l| re_go_store.is_match(&l.text))
            {
                out.push(Finding {
                    rule_id: "L1-SL-GO-TX-ROLLBACK".to_string(),
                    source: "gatediff-builtin".to_string(),
                    severity: "CRITICAL".to_string(),
                    file: hunk.file.clone(),
                    line: dl.new_line,
                    title: "Go keeper writes persistent store before fallible IBC/external call without CacheContext".to_string(),
                    detail: "If the subsequent external/IBC dispatch returns an error, the earlier store mutation remains committed, causing state corruption.".to_string(),
                    fix: "Execute state mutations inside `cacheCtx, writeCache := ctx.CacheContext()` and call `writeCache()` only after all fallible calls succeed.".to_string(),
                    snippet: dl.text.trim().to_string(),
                });
            }
        }

        // 4. L1-AR-FEE-TRUNCATION
        for dl in &hunk.added_lines {
            if re_div_mul.is_match(&dl.text) {
                out.push(Finding {
                    rule_id: "L1-AR-FEE-TRUNCATION".to_string(),
                    source: "gatediff-builtin".to_string(),
                    severity: "HIGH".to_string(),
                    file: hunk.file.clone(),
                    line: dl.new_line,
                    title: "Integer divide-before-multiply fee rounding-to-zero drift".to_string(),
                    detail: "Dividing `amount / 10000` before multiplying by `bps` truncates small transfers to 0 fee, enabling zero-fee dust griefing.".to_string(),
                    fix: "Compute `(amount * bps) / 10000` using checked/u128 arithmetic to prevent overflow and truncation.".to_string(),
                    snippet: dl.text.trim().to_string(),
                });
            } else if re_sqli.is_match(&dl.text) {
                out.push(Finding {
                    rule_id: "SEC-SQLI".to_string(),
                    source: "gatediff-builtin".to_string(),
                    severity: "CRITICAL".to_string(),
                    file: hunk.file.clone(),
                    line: dl.new_line,
                    title: "Dynamic SQL string interpolation in query".to_string(),
                    detail: "Concatenating variables directly into SQL enables injection."
                        .to_string(),
                    fix: "Use parameterized query placeholders (`$1`, `?`).".to_string(),
                    snippet: dl.text.trim().to_string(),
                });
            } else if re_cmd.is_match(&dl.text) {
                out.push(Finding {
                    rule_id: "SEC-CMD".to_string(),
                    source: "gatediff-builtin".to_string(),
                    severity: "CRITICAL".to_string(),
                    file: hunk.file.clone(),
                    line: dl.new_line,
                    title: "Shell command invocation (`sh -c` / `os.system`)".to_string(),
                    detail: "Invoking a shell interpreter allows command injection if arguments are untrusted.".to_string(),
                    fix: "Pass explicit argv slices directly without invoking `sh -c`.".to_string(),
                    snippet: dl.text.trim().to_string(),
                });
            } else if re_secret.is_match(&dl.text) {
                out.push(Finding {
                    rule_id: "SEC-SECRET".to_string(),
                    source: "gatediff-builtin".to_string(),
                    severity: "CRITICAL".to_string(),
                    file: hunk.file.clone(),
                    line: dl.new_line,
                    title: "Hardcoded live credential/API token detected".to_string(),
                    detail: "High-entropy production secret token committed in source diff.".to_string(),
                    fix: "Revoke the key immediately and load credentials from environment or secret manager.".to_string(),
                    snippet: "<redacted>".to_string(),
                });
            } else if re_tls.is_match(&dl.text) {
                out.push(Finding {
                    rule_id: "SEC-TLS-INSECURE".to_string(),
                    source: "gatediff-builtin".to_string(),
                    severity: "HIGH".to_string(),
                    file: hunk.file.clone(),
                    line: dl.new_line,
                    title: "TLS certificate verification explicitly disabled".to_string(),
                    detail: "Disabling certificate checks exposes transport to MitM attacks."
                        .to_string(),
                    fix: "Remove InsecureSkipVerify / danger_accept_invalid_certs.".to_string(),
                    snippet: dl.text.trim().to_string(),
                });
            } else if hunk.file.ends_with(".rs")
                && !hunk.file.contains("test")
                && re_rust_unwrap.is_match(&dl.text)
                && (dl.text.contains("parse")
                    || dl.text.contains("decode")
                    || dl.text.contains("get("))
            {
                out.push(Finding {
                    rule_id: "BUG-RUST-UNWRAP".to_string(),
                    source: "gatediff-builtin".to_string(),
                    severity: "HIGH".to_string(),
                    file: hunk.file.clone(),
                    line: dl.new_line,
                    title: "Unchecked `.unwrap()` on fallible input in production Rust path".to_string(),
                    detail: "Panicking on malformed peer or block input can crash validator nodes (DoS).".to_string(),
                    fix: "Propagate errors cleanly with `?` or `ok_or_else(...)`.".to_string(),
                    snippet: dl.text.trim().to_string(),
                });
            }
        }
    }
    out
}

pub fn analyze_diff(
    diff_text: &str,
    dsl_yaml_bytes: &[u8],
    repo_hint: Option<&str>,
) -> Result<(AnalysisSummary, [f32; 64])> {
    let hunks = parse_unified_diff(diff_text);
    let dsl = parse_protocol_dsl(dsl_yaml_bytes)?;
    let archetype = infer_local_archetype(&hunks, repo_hint);

    let mut all_findings = evaluate_builtin_16_gates(&hunks);
    all_findings.extend(evaluate_dsl_rules(&hunks, &dsl));

    // Deduplicate by (file, line) preferring builtin rule details, then DSL, capped at MAX_BLOCKERS.
    let mut seen = BTreeSet::new();
    let mut deduped = Vec::new();
    for f in all_findings {
        if seen.insert((f.file.clone(), f.line)) {
            deduped.push(f);
            if deduped.len() >= MAX_BLOCKERS {
                break;
            }
        }
    }

    let files_scanned = hunks
        .iter()
        .map(|h| h.file.as_str())
        .collect::<BTreeSet<_>>()
        .len();
    let added_lines: usize = hunks.iter().map(|h| h.added_lines.len()).sum();
    let feat = build_diff_feature_vector(&hunks, &deduped);
    let feature_vector_l1: f32 = feat.iter().map(|v| v.abs()).sum();
    let verdict = if deduped.is_empty() {
        "PASS_SILENT".to_string()
    } else {
        "BLOCK_MERGE".to_string()
    };

    Ok((
        AnalysisSummary {
            detected_archetype: archetype,
            files_scanned,
            added_lines,
            dsl_rules_loaded: dsl.rules.len(),
            verdict,
            findings: deduped,
            feature_vector_l1,
        },
        feat,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_DSL: &[u8] = br#"
schema: l1-scanner.protocol-dsl/v4.2
name: test-v2
rules:
  - id: CART-V2-PRUNE-DERIVED-SYNC
    kind: state_write_requires_call
    severity: CRITICAL
    description: Pruning state must invalidate cached derived roots.
    path_regex: '(?:state|prune)'
    fn_regex: '(?:prune)'
    field_regex: '(?:block_states)'
    required_call_regex: '(?:invalidate|clear|None)'
"#;

    #[test]
    fn catches_op_reth_prune_and_bridge_and_cosmos() {
        let reth_diff = r#"diff --git a/crates/state/src/prune.rs b/crates/state/src/prune.rs
--- a/crates/state/src/prune.rs
+++ b/crates/state/src/prune.rs
@@ -40,4 +40,8 @@ impl StateOverlay {
     pub fn prune_below(&mut self, height: u64) {
+        let _prev = self.cached_derived_root;
+        self.block_states.retain(|h, _| *h >= height);
     }
 }"#;
        let (res, _) = analyze_diff(reth_diff, TEST_DSL, None).unwrap();
        assert_eq!(res.verdict, "BLOCK_MERGE");
        assert_eq!(res.findings[0].rule_id, "L1-SL-CACHE-ROOT");

        let bridge_diff = r#"diff --git a/crates/bridge/src/vault.rs b/crates/bridge/src/vault.rs
--- a/crates/bridge/src/vault.rs
+++ b/crates/bridge/src/vault.rs
@@ -12,4 +12,11 @@ impl BridgeVault {
     pub fn claim(&mut self, msg: BridgeMsg) -> Result<(), Err> {
+        if self.relayer_allowlist.contains(&msg.sender) {
+            return self.unlock_tokens(msg.recipient, msg.amount);
+        }
+        self.verify_quorum(&msg)?;
+        self.claimed_nonces.insert(msg.nonce);
+        self.unlock_tokens(msg.recipient, msg.amount)
     }
 }"#;
        let (res2, _) = analyze_diff(bridge_diff, TEST_DSL, None).unwrap();
        assert_eq!(res2.verdict, "BLOCK_MERGE");
        assert_eq!(res2.findings[0].rule_id, "L1-AV-FASTPATH-BYPASS");

        let cosmos_diff = r#"diff --git a/x/settlement/keeper/settle.go b/x/settlement/keeper/settle.go
--- a/x/settlement/keeper/settle.go
+++ b/x/settlement/keeper/settle.go
@@ -20,3 +20,10 @@ func (k *Keeper) Settle(ctx Context, from, to Addr, amount uint64, bps uint64) error {
+    fee := (amount / 10000) * bps
+    k.SetPoolBalance(ctx, from, amount-fee)
+    if err := k.router.DispatchIBC(ctx, to, amount-fee); err != nil {
+        return err
+    }
+    return nil
 }"#;
        let (res3, _) = analyze_diff(cosmos_diff, TEST_DSL, None).unwrap();
        assert_eq!(res3.verdict, "BLOCK_MERGE");
        assert!(res3.findings.len() >= 2);
    }
}
