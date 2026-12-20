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
