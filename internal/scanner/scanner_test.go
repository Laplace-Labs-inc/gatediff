package scanner

import (
	"context"
	"strings"
	"testing"
)

func TestScanDetectsCoreSecurityAndLogicBlockers(t *testing.T) {
	diff := `diff --git a/internal/auth/handler.go b/internal/auth/handler.go
--- a/internal/auth/handler.go
+++ b/internal/auth/handler.go
@@ -10,4 +10,16 @@ func Login(db *sql.DB, r *http.Request) {
+    user := r.URL.Query().Get("user")
+    rows, err := db.Query(fmt.Sprintf("SELECT * FROM users WHERE name='%s'", user))
+    if err != nil {
+        return
+    }
+    if signature == expectedSig {
+        _ = db.Exec("UPDATE users SET active=1")
+    }
+    cmd := exec.Command("sh", "-c", user)
+    _ = cmd
 }
`
	report := Scan(context.Background(), diff, LLMConfig{})
	if report.Verdict != "BLOCK_MERGE" {
		t.Fatalf("expected BLOCK_MERGE, got %s", report.Verdict)
	}
	// Hard cap: max 3 findings per PR even when 4+ candidates exist!
	if len(report.Findings) != MaxBlockersPerPR {
		t.Fatalf("expected hard cap of %d findings, got %d (%+v)", MaxBlockersPerPR, len(report.Findings), report.Findings)
	}
	if report.TotalCandidates < 4 {
		t.Fatalf("expected >=4 raw candidates before cap, got %d", report.TotalCandidates)
	}
	// Highest severity (CRITICAL) rules should be prioritized first
	for _, f := range report.Findings[:2] {
		if f.Severity != "CRITICAL" {
			t.Fatalf("expected top findings to be CRITICAL, got %+v", f)
		}
	}
	if !strings.Contains(report.Markdown, "0 Style Nits") {
		t.Fatalf("expected zero-noise markdown summary, got:\n%s", report.Markdown)
	}
}

func TestScanSemgrepFalsePositiveImmunity(t *testing.T) {
	cleanDiff := `diff --git a/internal/meta/info.go b/internal/meta/info.go
--- a/internal/meta/info.go
+++ b/internal/meta/info.go
@@ -5,3 +5,10 @@ func BuildInfo(container ContainerMeta, sig, expected []byte) string {
+    // Known Semgrep false positives: "description" (DES) and "container.key" (Private Key)
+    description := "payment gateway service"
+    if container.key != "" && hmac.Equal(sig, expected) {
+        return description + ":" + container.key
+    }
+    return description
 }
`
	report := Scan(context.Background(), cleanDiff, LLMConfig{})
	if report.Verdict != "PASS_CLEAN" || len(report.Findings) != 0 {
		t.Fatalf("expected PASS_CLEAN with 0 FPs, got %s findings=%+v", report.Verdict, report.Findings)
	}
}

func TestScanDetectsSecretPathTraversalAndRustUnwrap(t *testing.T) {
	diff := `diff --git a/api/upload.py b/api/upload.py
--- a/api/upload.py
+++ b/api/upload.py
@@ -1,3 +1,6 @@ def dl(request):
+    p = os.path.join("/srv/files", request.args.get("file"))
+    key = "sk-proj-abcdefghijklmnopqrstuvwxyz123456"
+    return p, key
diff --git a/src/math.rs b/src/math.rs
--- a/src/math.rs
+++ b/src/math.rs
@@ -1,2 +1,4 @@ pub fn calc(req_amount: Option<u64>) -> u32 {
+    let amount = req_amount.unwrap();
+    amount as u32
 }
`
	report := Scan(context.Background(), diff, LLMConfig{})
	if len(report.Findings) != 3 {
		t.Fatalf("expected 3 findings, got %d: %+v", len(report.Findings), report.Findings)
	}
	rules := map[string]bool{}
	for _, f := range report.Findings {
		rules[f.RuleID] = true
	}
	if !rules["SEC-PATH-SSRF"] || !rules["SEC-SECRET"] || !rules["BUG-RUST-UNWRAP"] {
		t.Fatalf("missing expected rules, got %+v", rules)
	}
}

func TestScanDetectsL1ProtocolInvariantsAndSuppressesSafeGuards(t *testing.T) {
	vulnDiff := `diff --git a/crates/state/src/prune.rs b/crates/state/src/prune.rs
--- a/crates/state/src/prune.rs
+++ b/crates/state/src/prune.rs
@@ -40,4 +40,8 @@ impl StateOverlay {
     pub fn prune_below(&mut self, height: u64) {
+        let _prev = self.cached_derived_root;
+        self.block_states.retain(|h, _| *h >= height);
     }
 }
diff --git a/crates/bridge/src/vault.rs b/crates/bridge/src/vault.rs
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
 }
diff --git a/x/settlement/keeper/settle.go b/x/settlement/keeper/settle.go
--- a/x/settlement/keeper/settle.go
+++ b/x/settlement/keeper/settle.go
@@ -20,3 +20,10 @@ func (k *Keeper) Settle(ctx Context, from, to Addr, amount uint64, bps uint64) error {
+    fee := (amount / 10000) * bps
+    k.SetPoolBalance(ctx, from, amount-fee)
+    if err := k.router.DispatchIBC(ctx, to, amount-fee); err != nil {
+        return err
+    }
+    return nil
 }
`
	report := Scan(context.Background(), vulnDiff, LLMConfig{})
	if report.Verdict != "BLOCK_MERGE" {
		t.Fatalf("expected BLOCK_MERGE on L1 protocol bugs, got %s", report.Verdict)
	}
	if report.TotalCandidates < 4 {
		t.Fatalf("expected >=4 L1 candidates before max-3 cap, got %d (%+v)", report.TotalCandidates, report.Findings)
	}
	foundRules := map[string]bool{}
	for _, f := range report.Findings {
		foundRules[f.RuleID] = true
	}
	if !foundRules["L1-SL-CACHE-ROOT"] || !foundRules["L1-AV-FASTPATH-BYPASS"] {
		t.Fatalf("expected CRITICAL L1 rules prioritized, got %+v", report.Findings)
	}

	safeDiff := `diff --git a/crates/state/src/prune.rs b/crates/state/src/prune.rs
--- a/crates/state/src/prune.rs
+++ b/crates/state/src/prune.rs
@@ -40,4 +40,8 @@ impl StateOverlay {
     pub fn prune_below(&mut self, height: u64) {
+        self.block_states.retain(|h, _| *h >= height);
+        self.cached_derived_root = None;
     }
 }
diff --git a/x/settlement/keeper/settle.go b/x/settlement/keeper/settle.go
--- a/x/settlement/keeper/settle.go
+++ b/x/settlement/keeper/settle.go
@@ -20,3 +20,11 @@ func (k *Keeper) Settle(ctx Context, from, to Addr, amount uint64, bps uint64) error {
+    cacheCtx, write := ctx.CacheContext()
+    fee := (amount * bps) / 10000
+    k.SetPoolBalance(cacheCtx, from, amount-fee)
+    if err := k.router.DispatchIBC(cacheCtx, to, amount-fee); err != nil {
+        return err
+    }
+    write()
+    return nil
 }
`
	safeReport := Scan(context.Background(), safeDiff, LLMConfig{})
	if safeReport.Verdict != "PASS_CLEAN" || len(safeReport.Findings) != 0 {
		t.Fatalf("expected PASS_CLEAN when CacheContext & cached_derived_root=None present, got %+v", safeReport.Findings)
	}
}
