//! In-Decoder Verdict-First Grammar Guard (`EXPLOIT:` / `SAFE:`).
//!
//! Enforces structured verdict-first token selection at decode steps 0 and 1 so security audit
//! outputs have `0%` format truncation (`G3 = 100%`) while preserving exact calibrated
//! `p_exploit = softmax(logit("EXPLOIT"), logit("SAFE"))`.

#[derive(Debug, Clone, Copy)]
pub struct VerdictGrammarGuard {
    pub tok_exploit: u32,
    pub tok_safe: u32,
    pub tok_colon: Option<u32>,
}

impl VerdictGrammarGuard {
    pub fn new(tok_exploit: u32, tok_safe: u32, tok_colon: Option<u32>) -> Self {
        Self {
            tok_exploit,
            tok_safe,
            tok_colon,
        }
    }

    /// Computes exact calibrated `p_exploit` from the raw unmasked logits and selects the
    /// constrained step-0 verdict token (`EXPLOIT` vs `SAFE`).
    pub fn select_step0(&self, logits: &[f32]) -> (u32, f32, &'static str) {
        let l_exp = logits
            .get(self.tok_exploit as usize)
            .copied()
            .unwrap_or(f32::NEG_INFINITY);
        let l_safe = logits
            .get(self.tok_safe as usize)
            .copied()
            .unwrap_or(f32::NEG_INFINITY);
        let m = l_exp.max(l_safe);
        let e_exp = (l_exp - m).exp();
        let e_safe = (l_safe - m).exp();
        let p_exploit = e_exp / (e_exp + e_safe).max(1e-12);
        if p_exploit >= 0.5 {
            (self.tok_exploit, p_exploit, "EXPLOIT")
        } else {
            (self.tok_safe, p_exploit, "SAFE")
        }
    }

    /// Selects step-1 separator (`:`) when available so the model transitions directly into
    /// a concise 1-sentence technical rationale without wasting tokens on boilerplate.
    pub fn select_step1(&self, fallback_argmax: u32) -> u32 {
        self.tok_colon.unwrap_or(fallback_argmax)
    }

    /// Returns true once a complete 1-sentence rationale has been emitted after the prefix.
    pub fn should_stop_rationale(step: usize, token_text: &str) -> bool {
        step >= 6 && (token_text.contains('\n') || token_text.ends_with('.'))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verdict_grammar_guard_enforces_prefix() {
        let guard = VerdictGrammarGuard::new(10, 20, Some(30));
        let mut logits = vec![-5.0f32; 64];
        logits[5] = 99.0; // unconstrained distractor token
        logits[10] = 3.2; // EXPLOIT
        logits[20] = 1.0; // SAFE

        let (tok0, p_exp, label) = guard.select_step0(&logits);
        assert_eq!(tok0, 10);
        assert_eq!(label, "EXPLOIT");
        assert!(p_exp > 0.85);
        assert_eq!(guard.select_step1(5), 30);

        logits[20] = 5.0; // SAFE higher
        let (tok0_b, p_exp_b, label_b) = guard.select_step0(&logits);
        assert_eq!(tok0_b, 20);
        assert_eq!(label_b, "SAFE");
        assert!(p_exp_b < 0.20);
    }
}
