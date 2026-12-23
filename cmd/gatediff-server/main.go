package main

import (
	"bytes"
	"crypto/hmac"
	"crypto/sha256"
	"embed"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"gatediff/internal/githubpr"
	"gatediff/internal/registry"
	"gatediff/internal/scanner"
)

//go:embed web/index.html web/report.html
var webFS embed.FS

type metricsState struct {
	Counts        map[string]int64 `json:"counts"`
	RecentPRURLs  []string         `json:"recent_pr_urls"`
	WaitlistCount int64            `json:"waitlist_count"`
	UpdatedAt     string           `json:"updated_at"`
}

type rateLimiter struct {
	mu      sync.Mutex
	buckets map[string][]time.Time
}

func newRateLimiter() *rateLimiter {
	return &rateLimiter{buckets: make(map[string][]time.Time)}
}

func (rl *rateLimiter) allow(key string, limit int, window time.Duration) bool {
	now := time.Now()
	cutoff := now.Add(-window)
	rl.mu.Lock()
	defer rl.mu.Unlock()
	prev := rl.buckets[key]
	kept := prev[:0]
	for _, ts := range prev {
		if ts.After(cutoff) {
			kept = append(kept, ts)
		}
	}
	if len(kept) >= limit {
		rl.buckets[key] = kept
		return false
	}
	rl.buckets[key] = append(kept, now)
	return true
}

type appServer struct {
	dataDir       string
	webhookSecret string
	adminToken    string
	tgToken       string
	tgChatID      string
	llmCfg        scanner.LLMConfig
	limiter       *rateLimiter
	httpClient    *http.Client

	mu      sync.Mutex
	metrics metricsState
}

func newAppServer(dataDir string) *appServer {
	a := &appServer{
		dataDir:       dataDir,
		webhookSecret: strings.TrimSpace(os.Getenv("GITHUB_WEBHOOK_SECRET")),
		adminToken:    strings.TrimSpace(os.Getenv("GATEDIFF_ADMIN_TOKEN")),
		tgToken:       strings.TrimSpace(os.Getenv("GATEDIFF_TELEGRAM_BOT_TOKEN")),
		tgChatID:      strings.TrimSpace(os.Getenv("GATEDIFF_TELEGRAM_CHAT_ID")),
		llmCfg:        scanner.LLMConfigFromEnv(),
		limiter:       newRateLimiter(),
		httpClient:    &http.Client{Timeout: 8 * time.Second},
		metrics: metricsState{
			Counts:       map[string]int64{},
			RecentPRURLs: []string{},
		},
	}
	a.loadMetrics()
	return a
}

func (a *appServer) routes() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /healthz", a.handleHealthz)
	mux.HandleFunc("GET /", a.handleIndex)
	mux.HandleFunc("GET /report", a.handleReport)
	mux.HandleFunc("GET /report/", a.handleReport)
	mux.HandleFunc("GET /api/registry", a.handleRegistry)
	mux.HandleFunc("GET /api/badge/{owner}/{repo}", a.handleBadge)
	mux.HandleFunc("POST /api/scan", a.handleScan)
	mux.HandleFunc("POST /api/waitlist", a.handleWaitlist)
	mux.HandleFunc("POST /api/event", a.handleEvent)
	mux.HandleFunc("GET /api/metrics", a.handleMetrics)
	mux.HandleFunc("POST /api/webhook/github", a.handleGitHubWebhook)
	return securityHeaders(mux)
}

func securityHeaders(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		h := w.Header()
		h.Set("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
		h.Set("X-Content-Type-Options", "nosniff")
		h.Set("X-Frame-Options", "DENY")
		h.Set("Referrer-Policy", "strict-origin-when-cross-origin")
		next.ServeHTTP(w, r)
	})
}

func clientIP(r *http.Request) string {
	host, _, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil {
		host = r.RemoteAddr
	}
	if host == "127.0.0.1" || host == "::1" {
		if cf := strings.TrimSpace(r.Header.Get("CF-Connecting-IP")); cf != "" {
			if len(cf) > 64 {
				return cf[:64]
			}
			return cf
		}
	}
	return host
}

func isBotUA(ua string) bool {
	low := strings.ToLower(ua)
	if low == "" {
		return true
	}
	for _, pat := range []string{"bot", "spider", "crawl", "curl/", "wget/", "go-http-client", "python-requests", "headless"} {
		if strings.Contains(low, pat) {
			return true
		}
	}
	return false
}

func (a *appServer) handleHealthz(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"ok":            true,
		"service":       "gatediff-mvp",
		"llm_connected": a.llmCfg.Enabled(),
	})
}

func (a *appServer) handleIndex(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/" {
		http.NotFound(w, r)
		return
	}
	if !isBotUA(r.UserAgent()) {
		a.incMetric("page_view", "")
	}
	b, err := webFS.ReadFile("web/index.html")
	if err != nil {
		http.Error(w, "UI asset missing", http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(b)
}

func (a *appServer) handleReport(w http.ResponseWriter, r *http.Request) {
	if !isBotUA(r.UserAgent()) {
		a.incMetric("report_view", "")
	}
	b, err := webFS.ReadFile("web/report.html")
	if err != nil {
		http.Error(w, "Report asset missing", http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(b)
}

func (a *appServer) handleRegistry(w http.ResponseWriter, r *http.Request) {
	ip := clientIP(r)
	if !a.limiter.allow("registry:"+ip, 120, time.Minute) {
		writeJSON(w, http.StatusTooManyRequests, map[string]any{"error": "rate limit exceeded"})
		return
	}
	snap, err := registry.LoadSnapshot()
	if err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]any{"error": "failed to load protocol registry snapshot"})
		return
	}
	if !isBotUA(r.UserAgent()) {
		a.incMetric("registry_view", "")
	}
	w.Header().Set("Cache-Control", "public, max-age=120")
	writeJSON(w, http.StatusOK, snap)
}

func (a *appServer) handleBadge(w http.ResponseWriter, r *http.Request) {
	owner := strings.TrimSpace(r.PathValue("owner"))
	repo := strings.TrimSpace(r.PathValue("repo"))
	svg, _ := registry.RenderBadgeSVG(owner, repo)
	a.incMetric("badge_fetch", "")
	w.Header().Set("Content-Type", "image/svg+xml; charset=utf-8")
	w.Header().Set("Cache-Control", "public, max-age=300")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(svg)
}

func (a *appServer) handleScan(w http.ResponseWriter, r *http.Request) {
	ip := clientIP(r)
	if !a.limiter.allow("scan:"+ip, 30, time.Minute) {
		writeJSON(w, http.StatusTooManyRequests, map[string]any{"error": "rate limit exceeded (30 scans/min)"})
		return
	}

	var req struct {
		Diff  string `json:"diff"`
		PRURL string `json:"pr_url"`
	}
	body, err := io.ReadAll(io.LimitReader(r.Body, 2<<20))
	if err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": "failed to read request body"})
		return
	}
	if err := json.Unmarshal(body, &req); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": "invalid JSON payload"})
		return
	}

	rawDiff := strings.TrimSpace(req.Diff)
	prURL := strings.TrimSpace(req.PRURL)
	usedURL := false
	if rawDiff == "" && prURL != "" {
		fetched, fetchErr := githubpr.FetchDiff(r.Context(), prURL)
		if fetchErr != nil {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": fetchErr.Error()})
			return
		}
		rawDiff = fetched
		usedURL = true
	}
	if rawDiff == "" {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": "provide either a unified 'diff' or a valid public GitHub 'pr_url'"})
		return
	}

	report := scanner.Scan(r.Context(), rawDiff, a.llmCfg)
	if usedURL {
		a.incMetric("scan_pr_url", prURL)
		a.notifyTelegram(fmt.Sprintf("[GateDiff] Live GitHub PR Scanned\n- PR: %s\n- Verdict: %s (%d blockers, %dms)", prURL, report.Verdict, len(report.Findings), report.LatencyMs))
	} else if !isBotUA(r.UserAgent()) {
		a.incMetric("scan_diff", "")
	}
	writeJSON(w, http.StatusOK, report)
}

func (a *appServer) handleEvent(w http.ResponseWriter, r *http.Request) {
	ip := clientIP(r)
	if !a.limiter.allow("event:"+ip, 60, time.Minute) {
		writeJSON(w, http.StatusTooManyRequests, map[string]any{"error": "rate limit exceeded"})
		return
	}
	var req struct {
		Event string `json:"event"`
	}
	body, err := io.ReadAll(io.LimitReader(r.Body, 4096))
	if err != nil || json.Unmarshal(body, &req) != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": "invalid JSON"})
		return
	}
	switch req.Event {
	case "copy_md", "github_click", "action_copy", "sample_click", "registry_filter", "cart_cmd_copy", "badge_copy", "preset_l1_click":
		a.incMetric(req.Event, "")
		writeJSON(w, http.StatusOK, map[string]any{"ok": true})
	default:
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": "unsupported event"})
	}
}

func (a *appServer) handleMetrics(w http.ResponseWriter, r *http.Request) {
	supplied := strings.TrimSpace(r.Header.Get("X-Admin-Token"))
	if a.adminToken == "" || supplied == "" || !hmac.Equal([]byte(supplied), []byte(a.adminToken)) {
		writeJSON(w, http.StatusUnauthorized, map[string]any{"error": "unauthorized"})
		return
	}
	a.mu.Lock()
	snap := metricsState{
		Counts:        make(map[string]int64, len(a.metrics.Counts)),
		RecentPRURLs:  append([]string(nil), a.metrics.RecentPRURLs...),
		WaitlistCount: a.metrics.WaitlistCount,
		UpdatedAt:     a.metrics.UpdatedAt,
	}
	for k, v := range a.metrics.Counts {
		snap.Counts[k] = v
	}
	a.mu.Unlock()
	writeJSON(w, http.StatusOK, snap)
}

func (a *appServer) handleWaitlist(w http.ResponseWriter, r *http.Request) {
	ip := clientIP(r)
	if !a.limiter.allow("waitlist:"+ip, 10, time.Minute) {
		writeJSON(w, http.StatusTooManyRequests, map[string]any{"error": "rate limit exceeded (10 requests/min)"})
		return
	}
	var req struct {
		Email    string `json:"email"`
		Org      string `json:"org"`
		Repo     string `json:"repo"`
		Tier     string `json:"tier"`
		TeamSize string `json:"team_size"`
		Pain     string `json:"pain"`
	}
	body, err := io.ReadAll(io.LimitReader(r.Body, 32*1024))
	if err != nil || json.Unmarshal(body, &req) != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": "invalid JSON payload"})
		return
	}
	email := strings.TrimSpace(req.Email)
	if !strings.Contains(email, "@") || len(email) < 5 {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": "please enter a valid work email"})
		return
	}
	entry := map[string]any{
		"created_at": time.Now().UTC().Format(time.RFC3339),
		"email":      email,
		"org":        strings.TrimSpace(req.Org),
		"repo":       strings.TrimSpace(req.Repo),
		"tier":       strings.TrimSpace(req.Tier),
		"team_size":  strings.TrimSpace(req.TeamSize),
		"pain":       strings.TrimSpace(req.Pain),
	}
	if err := a.appendJSONL("waitlist.jsonl", entry); err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]any{"error": "failed to save waitlist entry"})
		return
	}
	a.incMetric("waitlist_submit", "")
	a.notifyTelegram(fmt.Sprintf("[Laplace Registry / GateDiff] New Founding Protocol Partner Request!\n- Email: %s\n- Org: %s\n- Repo/Stack: %s\n- Tier: %s\n- Note: %s",
		email, strings.TrimSpace(req.Org), strings.TrimSpace(req.Repo), strings.TrimSpace(req.Tier), strings.TrimSpace(req.Pain)))
	writeJSON(w, http.StatusCreated, map[string]any{
		"ok":      true,
		"message": "Founding Protocol Partner request received. We will follow up directly with your stack's zero-egress .cart onboarding link.",
	})
}

func (a *appServer) handleGitHubWebhook(w http.ResponseWriter, r *http.Request) {
	body, err := io.ReadAll(io.LimitReader(r.Body, 1<<20))
	if err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": "cannot read webhook body"})
		return
	}
	if a.webhookSecret != "" {
		sig := strings.TrimSpace(r.Header.Get("X-Hub-Signature-256"))
		if !verifyGitHubSignature(body, sig, a.webhookSecret) {
			writeJSON(w, http.StatusUnauthorized, map[string]any{"error": "invalid X-Hub-Signature-256"})
			return
		}
	}
	event := r.Header.Get("X-GitHub-Event")
	if event == "ping" {
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "event": "ping"})
		return
	}
	if event != "pull_request" {
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "ignored_event": event})
		return
	}
	var payload struct {
		Action      string `json:"action"`
		PullRequest struct {
			HTMLURL string `json:"html_url"`
			Number  int    `json:"number"`
		} `json:"pull_request"`
	}
	if err := json.Unmarshal(body, &payload); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": "invalid pull_request payload"})
		return
	}
	if payload.Action != "opened" && payload.Action != "synchronize" {
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "ignored_action": payload.Action})
		return
	}
	writeJSON(w, http.StatusAccepted, map[string]any{
		"ok":     true,
		"status": "accepted_for_scan",
		"pr":     payload.PullRequest.Number,
		"url":    payload.PullRequest.HTMLURL,
	})
}

func verifyGitHubSignature(body []byte, sigHeader, secret string) bool {
	if !strings.HasPrefix(sigHeader, "sha256=") {
		return false
	}
	gotHex := strings.TrimPrefix(sigHeader, "sha256=")
	got, err := hex.DecodeString(gotHex)
	if err != nil {
		return false
	}
	mac := hmac.New(sha256.New, []byte(secret))
	_, _ = mac.Write(body)
	expected := mac.Sum(nil)
	return hmac.Equal(got, expected)
}

func (a *appServer) loadMetrics() {
	b, err := os.ReadFile(filepath.Join(a.dataDir, "metrics.json"))
	if err != nil {
		return
	}
	var loaded metricsState
	if json.Unmarshal(b, &loaded) == nil {
		if loaded.Counts == nil {
			loaded.Counts = map[string]int64{}
		}
		a.metrics = loaded
	}
}

func (a *appServer) incMetric(key, prURL string) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.metrics.Counts == nil {
		a.metrics.Counts = map[string]int64{}
	}
	a.metrics.Counts[key]++
	if key == "waitlist_submit" {
		a.metrics.WaitlistCount++
	}
	if prURL != "" {
		a.metrics.RecentPRURLs = append([]string{prURL}, a.metrics.RecentPRURLs...)
		if len(a.metrics.RecentPRURLs) > 25 {
			a.metrics.RecentPRURLs = a.metrics.RecentPRURLs[:25]
		}
	}
	a.metrics.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	_ = os.MkdirAll(a.dataDir, 0o755)
	if b, err := json.MarshalIndent(a.metrics, "", "  "); err == nil {
		_ = os.WriteFile(filepath.Join(a.dataDir, "metrics.json"), b, 0o644)
	}
}

func (a *appServer) notifyTelegram(text string) {
	if a.tgToken == "" || a.tgChatID == "" {
		return
	}
	url := fmt.Sprintf("https://api.telegram.org/bot%s/sendMessage", a.tgToken)
	payload, _ := json.Marshal(map[string]any{
		"chat_id": a.tgChatID,
		"text":    text,
	})
	go func() {
		req, err := http.NewRequest(http.MethodPost, url, bytes.NewReader(payload))
		if err != nil {
			return
		}
		req.Header.Set("Content-Type", "application/json")
		resp, err := a.httpClient.Do(req)
		if err == nil && resp != nil {
			_ = resp.Body.Close()
		}
	}()
}

func (a *appServer) appendJSONL(filename string, entry any) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	if err := os.MkdirAll(a.dataDir, 0o755); err != nil {
		return err
	}
	b, err := json.Marshal(entry)
	if err != nil {
		return err
	}
	f, err := os.OpenFile(filepath.Join(a.dataDir, filename), os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		return err
	}
	defer f.Close()
	_, err = f.Write(append(b, '\n'))
	return err
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}

func main() {
	port := strings.TrimSpace(os.Getenv("PORT"))
	if port == "" {
		port = "8101"
	}
	host := strings.TrimSpace(os.Getenv("HOST"))
	if host == "" {
		host = "127.0.0.1"
	}
	dataDir := strings.TrimSpace(os.Getenv("GATEDIFF_DATA_DIR"))
	if dataDir == "" {
		dataDir = "data"
	}

	srv := newAppServer(dataDir)
	addr := host + ":" + port
	log.Printf("GateDiff server listening on http://%s (llm_connected=%v)", addr, srv.llmCfg.Enabled())
	if err := http.ListenAndServe(addr, srv.routes()); err != nil {
		log.Fatal(err)
	}
}
