//! In-Decoder Verdict-First Grammar Guard (`EXPLOIT:` / `SAFE:`).
//!
//! Enforces full multi-token BPE verdict prefix emission (`["EXP", "LO", "IT", ":"]` or
//! `["SAFE", ":"]`) so security audit outputs have `0%` format truncation (`G3 = 100%`)
//! while preserving exact calibrated `p_exploit = softmax(logit("EXP"), logit("SAFE"))`.

#[derive(Debug, Clone)]
pub struct VerdictGrammarGuard {
    pub prefix_exploit: Vec<u32>,
    pub prefix_safe: Vec<u32>,
}

impl VerdictGrammarGuard {
    pub fn new(prefix_exploit: Vec<u32>, prefix_safe: Vec<u32>) -> Self {
        Self {
            prefix_exploit,
            prefix_safe,
        }
    }

    /// Computes exact calibrated `p_exploit` from the raw unmasked logits at step 0 and selects
    /// the constrained multi-token verdict prefix (`EXPLOIT:` vs `SAFE:`).
    pub fn evaluate_step0(&self, logits: &[f32]) -> (&[u32], f32, &'static str) {
        let tok_exp = self.prefix_exploit.first().copied().unwrap_or(0) as usize;
        let tok_safe = self.prefix_safe.first().copied().unwrap_or(0) as usize;
        let l_exp = logits.get(tok_exp).copied().unwrap_or(f32::NEG_INFINITY);
        let l_safe = logits.get(tok_safe).copied().unwrap_or(f32::NEG_INFINITY);
        let m = l_exp.max(l_safe);
        let e_exp = (l_exp - m).exp();
        let e_safe = (l_safe - m).exp();
        let p_exploit = e_exp / (e_exp + e_safe).max(1e-12);
        if p_exploit >= 0.5 {
            (&self.prefix_exploit, p_exploit, "EXPLOIT")
        } else {
            (&self.prefix_safe, p_exploit, "SAFE")
        }
    }

    /// Returns true once a complete 1-sentence rationale has been emitted after the prefix.
    pub fn should_stop_rationale(step: usize, prefix_len: usize, token_text: &str) -> bool {
        step >= prefix_len + 4 && (token_text.contains('\n') || token_text.ends_with('.'))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verdict_grammar_guard_enforces_prefix() {
        let guard = VerdictGrammarGuard::new(vec![10, 11, 12, 30], vec![20, 30]);
        let mut logits = vec![-5.0f32; 64];
        logits[5] = 99.0; // unconstrained distractor token
        logits[10] = 3.2; // EXP
        logits[20] = 1.0; // SAFE

        let (pfx, p_exp, label) = guard.evaluate_step0(&logits);
        assert_eq!(pfx, &[10, 11, 12, 30]);
        assert_eq!(label, "EXPLOIT");
        assert!(p_exp > 0.85);

        logits[20] = 5.0; // SAFE higher
        let (pfx_b, p_exp_b, label_b) = guard.evaluate_step0(&logits);
        assert_eq!(pfx_b, &[20, 30]);
        assert_eq!(label_b, "SAFE");
        assert!(p_exp_b < 0.20);
    }
}
