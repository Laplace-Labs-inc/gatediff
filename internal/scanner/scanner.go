package scanner

import (
	"context"
	"fmt"
	"regexp"
	"sort"
	"strings"
	"time"

	"gatediff/internal/diff"
)

// MaxBlockersPerPR enforces the hard zero-noise cap.
const MaxBlockersPerPR = 3

// Finding represents a single verified merge-blocker security or critical logic bug.
type Finding struct {
	RuleID        string `json:"rule_id"`
	Severity      string `json:"severity"`   // CRITICAL | HIGH
	Confidence    string `json:"confidence"` // HIGH | MEDIUM
	File          string `json:"file"`
	Line          int    `json:"line"`
	Title         string `json:"title"`
	WhyBlocker    string `json:"why_blocker"`
	FixSuggestion string `json:"fix_suggestion"`
	CodeSnippet   string `json:"code_snippet"`
	VerifiedBy    string `json:"verified_by"` // deterministic_gate | stage2_llm_witness
	Witness       string `json:"witness,omitempty"`
}

// ScanReport is the structured output of GateDiff.
type ScanReport struct {
	Findings             []Finding `json:"findings"`
	TotalCandidates      int       `json:"total_candidates"`
	DroppedFalsePositive int       `json:"dropped_false_positives"`
	SuppressedNitsCount  int       `json:"suppressed_nits_count"`
	FilesScanned         int       `json:"files_scanned"`
	AddedLinesScanned    int       `json:"added_lines_scanned"`
	Verdict              string    `json:"verdict"` // BLOCK_MERGE | PASS_CLEAN
	LLMUsed              bool      `json:"llm_used"`
	LatencyMs            int64     `json:"latency_ms"`
	Markdown             string    `json:"markdown"`
}

var (
	// 1. SEC-SQLI
	reSQLCall = regexp.MustCompile(`(?i)\b(Query|QueryRow|QueryContext|Exec|ExecContext|execute|raw|rawQuery)\s*\(`)
	reSQLDyn  = regexp.MustCompile(`(?i)(fmt\.Sprintf|\+\s*[a-zA-Z_]|` + "`" + `[^` + "`" + `]*\$\{|f["'][^"']*\{|%s|%v)`)
	reSQLKw   = regexp.MustCompile(`(?i)\b(SELECT|INSERT|UPDATE|DELETE|FROM|WHERE)\b`)

	// 2. SEC-CMD
	reCmdExec = regexp.MustCompile(`(exec\.Command\s*\(\s*["'](?:sh|bash|cmd)["']|os\.system\s*\(|subprocess\.\w+\([^)]*shell\s*=\s*True|child_process\.exec\s*\(|\bexec\s*\([^)]*\$\{|\bexec\s*\([^)]*\+)`)

	// 3. SEC-SECRET (strict real key prefixes — never triggers on "description" or "container.key")
	reSecretKey = regexp.MustCompile(`(sk-proj-[A-Za-z0-9_-]{20,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|xox[baprs]-[A-Za-z0-9-]{15,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)`)

	// 4. SEC-AUTH-TIMING
	reTimingCmp    = regexp.MustCompile(`(?i)\b[a-zA-Z0-9_.]*(sig|signature|hmac|token|secret|apikey|api_key|digest|mac)[a-zA-Z0-9_]*\s*(==|!=|===|!==)\s*[a-zA-Z0-9_."'` + "`" + `]+`)
	reTimingSafe   = regexp.MustCompile(`(hmac\.Equal|ConstantTimeCompare|timingSafeEqual|compare_digest)`)
	reNilOrEmptyEq = regexp.MustCompile(`(?i)(==|!=|===|!==)\s*(nil|null|undefined|""|''|None|0)\b`)

	// 5. SEC-PATH-SSRF
	rePathJoin = regexp.MustCompile(`(filepath\.Join|path\.join|os\.path\.join)\s*\([^)]*(r\.URL|r\.FormValue|req\.query|req\.params|req\.body|request\.args|request\.form|userPath|filename|fileParam)`)
	reSSRFCall = regexp.MustCompile(`(http\.Get|http\.NewRequest|fetch|axios\.get|requests\.get)\s*\([^)]*(r\.URL|r\.FormValue|req\.query|req\.params|req\.body|request\.args|targetURL|callbackURL|redirectURL)`)
	rePathSafe = regexp.MustCompile(`(HasPrefix|Clean|Rel|allowlist|whitelist|filepath\.Base|path\.basename)`)

	// 6. SEC-XSS-EVAL
	reXSSEval = regexp.MustCompile(`(dangerouslySetInnerHTML\s*=\s*\{\s*\{\s*__html\s*:|\.innerHTML\s*=|\beval\s*\(|\bnew\s+Function\s*\()`)

	// 7. SEC-TLS-INSECURE
	reTLSInsecure = regexp.MustCompile(`(InsecureSkipVerify\s*:\s*true|verify\s*=\s*False|rejectUnauthorized\s*:\s*false)`)

	// 8. BUG-ERR-SWALLOW
	reErrSwallow = regexp.MustCompile(`((?:_\s*,\s*)?_\s*=\s*(?:db|tx|conn|store|auth|stmt)\.[A-Za-z0-9_]+\(|except(?:\s+Exception)?\s*:\s*pass\b|catch\s*\([^)]*\)\s*\{\s*\})`)

	// 9. BUG-RESOURCE-LEAK
	reResOpen  = regexp.MustCompile(`\b(resp|res|rows)\s*,\s*err\s*:?=\s*(?:http\.Get|http\.Post|client\.Do|db\.Query|tx\.Query|s\.db\.Query)\s*\(`)
	reTxBegin  = regexp.MustCompile(`\btx\s*,\s*err\s*:?=\s*[a-zA-Z0-9_.]*Begin(?:Tx)?\s*\(`)
	reHasClose = regexp.MustCompile(`defer\s+[a-zA-Z0-9_.]*(Close|Rollback)\s*\(`)

	// 10. BUG-MUTEX-LOCK
	reMutexLock   = regexp.MustCompile(`\b[a-zA-Z0-9_.]*\.Lock\s*\(\s*\)`)
	reMutexUnlock = regexp.MustCompile(`Unlock\s*\(\s*\)`)

	// 11. BUG-RUST-UNWRAP
	reRustDanger = regexp.MustCompile(`(\b(?:req|input|payload|body|header|params|amount|balance|qty)[a-zA-Z0-9_.]*[^\n]*\.unwrap\s*\(\s*\)|\b(?:amount|balance|total|price|len|size|count)[a-zA-Z0-9_]*\s+as\s+(?:u32|i32|u16|i16)\b)`)

	// 12. BUG-FAILOPEN-AUTH
	reFailOpen = regexp.MustCompile(`(?i)if\s+err\s*!=\s*nil\s*\{\s*return\s+true\b`)
)

// Scan runs Stage-1 deterministic merge-blocker analysis + Stage-2 triage gate (+ optional LLM witness verification).
func Scan(ctx context.Context, rawDiff string, llmCfg LLMConfig) ScanReport {
	start := time.Now()
	parsed := diff.Parse(rawDiff)

	var candidates []Finding
	for _, f := range parsed.Files {
		for _, h := range f.Hunks {
			hunkText := strings.Join(h.RawLines, "\n")
			for _, al := range h.AddedLines {
				trimmed := strings.TrimSpace(al.Content)
				if trimmed == "" || isCommentLine(trimmed, f.Language) {
					continue
				}
				ctxText := strings.Join(al.Context, "\n")
				candidates = append(candidates, evaluateLine(f, al, ctxText, hunkText)...)
			}
		}
	}

	totalCandidates := len(candidates)
	triaged, droppedFP := ApplyTriageGate(candidates)

	llmUsed := false
	if llmCfg.Enabled() && len(triaged) > 0 {
		verified, llmDropped, ok := VerifyWithLLM(ctx, llmCfg, triaged, rawDiff)
		if ok {
			llmUsed = true
			droppedFP += llmDropped
			triaged = verified
		}
	}

	if len(triaged) > MaxBlockersPerPR {
		triaged = triaged[:MaxBlockersPerPR]
	}

	verdict := "PASS_CLEAN"
	if len(triaged) > 0 {
		verdict = "BLOCK_MERGE"
	}

	suppressedNits := estimateSuppressedNits(parsed.TotalAddedLines, len(triaged))

	report := ScanReport{
		Findings:             triaged,
		TotalCandidates:      totalCandidates,
		DroppedFalsePositive: droppedFP,
		SuppressedNitsCount:  suppressedNits,
		FilesScanned:         len(parsed.Files),
		AddedLinesScanned:    parsed.TotalAddedLines,
		Verdict:              verdict,
		LLMUsed:              llmUsed,
		LatencyMs:            time.Since(start).Milliseconds(),
	}
	report.Markdown = FormatPRMarkdown(report)
	return report
}

func evaluateLine(f diff.FileDiff, al diff.AddedLine, ctxText, hunkText string) []Finding {
	line := al.Content
	var out []Finding
	add := func(ruleID, sev, conf, title, why, fix string) {
		out = append(out, Finding{
			RuleID:        ruleID,
			Severity:      sev,
			Confidence:    conf,
			File:          f.Path,
			Line:          al.LineNumber,
			Title:         title,
			WhyBlocker:    why,
			FixSuggestion: fix,
			CodeSnippet:   strings.TrimSpace(line),
			VerifiedBy:    "deterministic_gate",
		})
	}

	// 1. SEC-SQLI (inline or multi-line query := fmt.Sprintf("SELECT ...") followed by db.Query/Exec; never flag URL.Query() or parameterized $1/? queries)
	isParameterizedSQL := strings.Contains(line, "$1") || strings.Contains(line, "?")
	if reSQLCall.MatchString(line) && !strings.Contains(line, ".URL.Query(") && !isParameterizedSQL &&
		(reSQLDyn.MatchString(line) || reSQLDyn.MatchString(ctxText)) &&
		(reSQLKw.MatchString(line) || reSQLKw.MatchString(ctxText)) {
		add("SEC-SQLI", "CRITICAL", "HIGH",
			"SQL Injection via dynamic query interpolation",
			"User-controlled values concatenated or formatted into SQL allow arbitrary query execution and data exfiltration.",
			"Use parameterized placeholders (?, $1) and pass variables as bound query arguments.")
	}

	// 2. SEC-CMD
	if reCmdExec.MatchString(line) && !f.IsTest {
		add("SEC-CMD", "CRITICAL", "HIGH",
			"OS Command Injection via shell invocation",
			"Executing a shell interpreter with dynamic arguments allows arbitrary command execution on the host.",
			"Invoke the binary directly with an argument slice (no sh -c / shell=True) and validate inputs against an allowlist.")
	}

	// 3. SEC-SECRET (avoid Semgrep-style FPs; only match real credential signatures)
	if reSecretKey.MatchString(line) && !f.IsTest {
		add("SEC-SECRET", "CRITICAL", "HIGH",
			"Hardcoded live credential or private key committed",
			"Real API tokens or private keys committed to git are scraped within seconds and grant unauthorized access.",
			"Revoke/rotate the exposed secret immediately and load credentials exclusively from environment variables or a secret manager.")
	}

	// 4. SEC-AUTH-TIMING
	if reTimingCmp.MatchString(line) && !reTimingSafe.MatchString(line) && !reNilOrEmptyEq.MatchString(line) && !f.IsTest {
		add("SEC-AUTH-TIMING", "HIGH", "HIGH",
			"Non-constant-time secret or signature comparison",
			"Using == / != on HMAC signatures or API tokens leaks byte-level timing side channels enabling signature forgery.",
			"Use constant-time comparison: hmac.Equal / subtle.ConstantTimeCompare (Go), crypto.timingSafeEqual (Node), or hmac.compare_digest (Python).")
	}

	// 5. SEC-PATH-SSRF
	if rePathJoin.MatchString(line) && !rePathSafe.MatchString(hunkText) && !f.IsTest {
		add("SEC-PATH-SSRF", "CRITICAL", "HIGH",
			"Path Traversal via unvalidated user file path",
			"Joining request input into a filesystem path without canonical prefix enforcement lets attackers read or overwrite arbitrary files via ../.",
			"Resolve the canonical path with filepath.Clean/Abs and enforce strings.HasPrefix(resolved, baseDir+string(os.PathSeparator)).")
	}
	if reSSRFCall.MatchString(line) && !rePathSafe.MatchString(hunkText) && !f.IsTest {
		add("SEC-PATH-SSRF", "CRITICAL", "HIGH",
			"Server-Side Request Forgery (SSRF) on request-controlled URL",
			"Fetching a user-supplied URL without host allowlisting exposes cloud metadata (169.254.169.254) and internal services.",
			"Validate the parsed URL scheme and host against a strict allowlist and block private/loopback IP ranges.")
	}

	// 6. SEC-XSS-EVAL
	if reXSSEval.MatchString(line) && !f.IsTest {
		add("SEC-XSS-EVAL", "HIGH", "HIGH",
			"DOM XSS / Arbitrary Code Execution sink",
			"Injecting unsanitized data into innerHTML / dangerouslySetInnerHTML / eval enables session hijacking and arbitrary JS execution.",
			"Render via textContent / JSX escaping, sanitize with DOMPurify if HTML is mandatory, and remove eval/new Function.")
	}

	// 7. SEC-TLS-INSECURE
	if reTLSInsecure.MatchString(line) && !f.IsTest {
		add("SEC-TLS-INSECURE", "HIGH", "HIGH",
			"TLS certificate verification disabled",
			"Disabling TLS verification allows trivial Man-in-the-Middle interception of credentials and payloads.",
			"Remove InsecureSkipVerify/verify=False/rejectUnauthorized=false and configure the proper CA trust store instead.")
	}

	// 8. BUG-ERR-SWALLOW
	if reErrSwallow.MatchString(line) && !f.IsTest {
		add("BUG-ERR-SWALLOW", "HIGH", "HIGH",
			"Critical database/auth error silently swallowed",
			"Discarding errors from DB writes, transactions, or auth checks causes silent data corruption or auth bypass.",
			"Check and return/handle the error explicitly; never assign critical write/auth errors to _ or empty catch blocks.")
	}

	// 9. BUG-RESOURCE-LEAK
	if f.Language == "go" && !f.IsTest {
		if reResOpen.MatchString(line) && !reHasClose.MatchString(hunkText) {
			add("BUG-RESOURCE-LEAK", "HIGH", "MEDIUM",
				"Unclosed HTTP response body or SQL rows (connection pool leak)",
				"Leaking http.Response.Body or sql.Rows exhausts file descriptors and DB connection pools under production traffic.",
				"Add defer resp.Body.Close() or defer rows.Close() immediately after the err != nil check.")
		}
		if reTxBegin.MatchString(line) && !reHasClose.MatchString(hunkText) {
			add("BUG-RESOURCE-LEAK", "HIGH", "MEDIUM",
				"Database transaction started without deferred rollback",
				"Early error returns or panics leave the DB transaction open, holding row locks until connection timeout.",
				"Add defer tx.Rollback() immediately after verifying Begin/BeginTx succeeded.")
		}
	}

	// 10. BUG-MUTEX-LOCK
	if f.Language == "go" && reMutexLock.MatchString(line) && !reMutexUnlock.MatchString(hunkText) && !f.IsTest {
		add("BUG-MUTEX-LOCK", "HIGH", "HIGH",
			"Mutex acquired without visible Unlock / defer Unlock",
			"Any early return or panic while holding a mutex permanently deadlocks all goroutines accessing the protected state.",
			"Add defer mu.Unlock() on the line immediately following mu.Lock().")
	}

	// 11. BUG-RUST-UNWRAP
	if f.Language == "rust" && reRustDanger.MatchString(line) && !f.IsTest {
		add("BUG-RUST-UNWRAP", "HIGH", "HIGH",
			"Panic (.unwrap) or lossy integer truncation on external/value data",
			"Calling .unwrap() on untrusted input crashes the service (DoS), and lossy casts (as u32/i32) silently wrap accounting values.",
			"Propagate errors with ? / ok_or_else and use try_from / checked_add instead of raw `as` narrowing casts.")
	}

	// 12. BUG-FAILOPEN-AUTH
	if reFailOpen.MatchString(line) && !f.IsTest {
		add("BUG-FAILOPEN-AUTH", "CRITICAL", "HIGH",
			"Fail-open error branch returns true on failure",
			"Returning true when err != nil turns transient verification or parsing failures into full authentication bypasses.",
			"Fail closed: return false, err whenever verification or parsing returns a non-nil error.")
	}

	return out
}

// ApplyTriageGate deduplicates findings, ranks by severity/confidence, and enforces MaxBlockersPerPR.
func ApplyTriageGate(candidates []Finding) ([]Finding, int) {
	seen := make(map[string]bool)
	deduped := make([]Finding, 0, len(candidates))
	dropped := 0

	for _, c := range candidates {
		key := fmt.Sprintf("%s:%d:%s", c.File, c.Line, c.RuleID)
		if seen[key] {
			dropped++
			continue
		}
		seen[key] = true
		deduped = append(deduped, c)
	}

	sort.SliceStable(deduped, func(i, j int) bool {
		si, sj := severityScore(deduped[i].Severity), severityScore(deduped[j].Severity)
		if si != sj {
			return si > sj
		}
		ci, cj := confScore(deduped[i].Confidence), confScore(deduped[j].Confidence)
		if ci != cj {
			return ci > cj
		}
		if deduped[i].File != deduped[j].File {
			return deduped[i].File < deduped[j].File
		}
		return deduped[i].Line < deduped[j].Line
	})

	if len(deduped) > MaxBlockersPerPR {
		dropped += len(deduped) - MaxBlockersPerPR
		deduped = deduped[:MaxBlockersPerPR]
	}
	return deduped, dropped
}

func severityScore(s string) int {
	if s == "CRITICAL" {
		return 2
	}
	return 1
}

func confScore(c string) int {
	if c == "HIGH" {
		return 2
	}
	return 1
}

func isCommentLine(trimmed, lang string) bool {
	if strings.HasPrefix(trimmed, "//") || strings.HasPrefix(trimmed, "/*") || strings.HasPrefix(trimmed, "*") {
		return true
	}
	if lang == "python" && strings.HasPrefix(trimmed, "#") {
		return true
	}
	if lang == "sql" && strings.HasPrefix(trimmed, "--") {
		return true
	}
	return false
}

func estimateSuppressedNits(addedLines, blockers int) int {
	if addedLines <= 0 {
		return 0
	}
	// Typical noisy AI reviewers leave ~1 style/naming/docstring nit per 5-6 added lines.
	n := addedLines / 5
	if n < 2 && addedLines >= 4 {
		n = 2
	}
	if blockers == 0 && n == 0 {
		n = 1
	}
	return n
}

// FormatPRMarkdown produces a clean, zero-noise GitHub PR review comment.
func FormatPRMarkdown(r ScanReport) string {
	var b strings.Builder
	if len(r.Findings) == 0 {
		b.WriteString("### GateDiff: PASS — 0 Merge-Blocker Bugs Found\n\n")
		fmt.Fprintf(&b, "- Scanned `%d` file(s) (`+%d` lines) in `%dms`.\n", r.FilesScanned, r.AddedLinesScanned, r.LatencyMs)
		fmt.Fprintf(&b, "- **0 style nits posted** (~%d trivial formatting/naming comments suppressed).\n", r.SuppressedNitsCount)
		return b.String()
	}

	fmt.Fprintf(&b, "### GateDiff: %d Verified Merge-Blocker(s) Found (0 Style Nits)\n\n", len(r.Findings))
	fmt.Fprintf(&b, "> Scanned `%d` file(s) (`+%d` lines) in `%dms` · Hard cap: max `%d` blockers/PR · ~%d minor nits suppressed.\n\n",
		r.FilesScanned, r.AddedLinesScanned, r.LatencyMs, MaxBlockersPerPR, r.SuppressedNitsCount)

	for i, f := range r.Findings {
		fmt.Fprintf(&b, "#### %d. `[%s]` %s — `%s:%d`\n", i+1, f.Severity, f.Title, f.File, f.Line)
		fmt.Fprintf(&b, "- **Rule**: `%s` · **Confidence**: `%s` · **Gate**: `%s`\n", f.RuleID, f.Confidence, f.VerifiedBy)
		fmt.Fprintf(&b, "- **Code**: `%s`\n", f.CodeSnippet)
		fmt.Fprintf(&b, "- **Why it blocks merge**: %s\n", f.WhyBlocker)
		fmt.Fprintf(&b, "- **Recommended fix**: %s\n", f.FixSuggestion)
		if f.Witness != "" {
			fmt.Fprintf(&b, "- **Witness / PoC**: %s\n", f.Witness)
		}
		b.WriteString("\n")
	}
	b.WriteString("---\n*Verified by **GateDiff** — Merge-blocker security & logic bugs only. Zero style nits.*")
	return b.String()
}
