package main

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestServerScanWaitlistMetricsAndSecurityHeaders(t *testing.T) {
	t.Setenv("GATEDIFF_ADMIN_TOKEN", "secret-test-admin")
	srv := newAppServer(t.TempDir())
	ts := httptest.NewServer(srv.routes())
	defer ts.Close()

	// 1. Healthz + Security Headers
	resp, err := http.Get(ts.URL + "/healthz")
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /healthz failed: err=%v status=%v", err, resp)
	}
	if resp.Header.Get("X-Frame-Options") != "DENY" || resp.Header.Get("X-Content-Type-Options") != "nosniff" {
		t.Fatalf("missing security headers: %+v", resp.Header)
	}
	_ = resp.Body.Close()

	// 2. SSRF rejection on non-GitHub pr_url
	badPayload := []byte(`{"pr_url":"http://169.254.169.254/latest/meta-data/"}`)
	respSSRF, err := http.Post(ts.URL+"/api/scan", "application/json", bytes.NewReader(badPayload))
	if err != nil {
		t.Fatalf("POST /api/scan failed: %v", err)
	}
	_ = respSSRF.Body.Close()
	if respSSRF.StatusCode != http.StatusBadRequest {
		t.Fatalf("expected 400 on SSRF pr_url, got %d", respSSRF.StatusCode)
	}

	// 3. Valid diff scan
	scanPayload, _ := json.Marshal(map[string]string{
		"diff": "diff --git a/a.ts b/a.ts\n--- a/a.ts\n+++ b/a.ts\n@@ -1,1 +1,3 @@\n+const html = req.query.q;\n+el.innerHTML = html;\n",
	})
	respScan, err := http.Post(ts.URL+"/api/scan", "application/json", bytes.NewReader(scanPayload))
	if err != nil || respScan.StatusCode != http.StatusOK {
		t.Fatalf("POST /api/scan valid diff failed: err=%v status=%d", err, respScan.StatusCode)
	}
	var out map[string]any
	_ = json.NewDecoder(respScan.Body).Decode(&out)
	_ = respScan.Body.Close()
	if out["verdict"] != "BLOCK_MERGE" {
		t.Fatalf("expected BLOCK_MERGE, got %+v", out)
	}

	// 4. Event + Waitlist signup
	evResp, err := http.Post(ts.URL+"/api/event", "application/json", bytes.NewReader([]byte(`{"event":"action_copy"}`)))
	if err != nil || evResp.StatusCode != http.StatusOK {
		t.Fatalf("POST /api/event failed: err=%v status=%d", err, evResp.StatusCode)
	}
	_ = evResp.Body.Close()

	wlPayload := []byte(`{"email":"founder@acme.dev","org":"acme"}`)
	respWL, err := http.Post(ts.URL+"/api/waitlist", "application/json", bytes.NewReader(wlPayload))
	if err != nil || respWL.StatusCode != http.StatusCreated {
		t.Fatalf("POST /api/waitlist failed: err=%v status=%d", err, respWL.StatusCode)
	}
	_ = respWL.Body.Close()

	// 5. Metrics auth check: 401 without token, 200 with valid X-Admin-Token
	mUnauth, _ := http.Get(ts.URL + "/api/metrics")
	if mUnauth.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected 401 on /api/metrics without token, got %d", mUnauth.StatusCode)
	}
	_ = mUnauth.Body.Close()

	reqAuth, _ := http.NewRequest(http.MethodGet, ts.URL+"/api/metrics", nil)
	reqAuth.Header.Set("X-Admin-Token", "secret-test-admin")
	mAuth, err := http.DefaultClient.Do(reqAuth)
	if err != nil || mAuth.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 on /api/metrics with token, got err=%v status=%v", err, mAuth)
	}
	var snap metricsState
	_ = json.NewDecoder(mAuth.Body).Decode(&snap)
	_ = mAuth.Body.Close()
	if snap.WaitlistCount != 1 || snap.Counts["action_copy"] != 1 {
		t.Fatalf("unexpected metrics snapshot: %+v", snap)
	}

	// 6. Live Protocol Registry API check
	regResp, err := http.Get(ts.URL + "/api/registry")
	if err != nil || regResp.StatusCode != http.StatusOK {
		t.Fatalf("GET /api/registry failed: err=%v status=%v", err, regResp)
	}
	var regOut struct {
		TotalProtocols int    `json:"total_protocols"`
		RegistrySHA256 string `json:"registry_sha256"`
	}
	_ = json.NewDecoder(regResp.Body).Decode(&regOut)
	_ = regResp.Body.Close()
	if regOut.TotalProtocols != 26 || len(regOut.RegistrySHA256) != 64 {
		t.Fatalf("unexpected /api/registry payload: %+v", regOut)
	}

	// 7. Dynamic SVG Badge check
	badgeResp, err := http.Get(ts.URL + "/api/badge/paradigmxyz/reth.svg")
	if err != nil || badgeResp.StatusCode != http.StatusOK {
		t.Fatalf("GET /api/badge/paradigmxyz/reth.svg failed: err=%v status=%v", err, badgeResp)
	}
	if ct := badgeResp.Header.Get("Content-Type"); ct != "image/svg+xml; charset=utf-8" {
		t.Fatalf("unexpected badge content-type: %s", ct)
	}
	_ = badgeResp.Body.Close()

	// 8. Research Report page check
	repResp, err := http.Get(ts.URL + "/report")
	if err != nil || repResp.StatusCode != http.StatusOK {
		t.Fatalf("GET /report failed: err=%v status=%v", err, repResp)
	}
	_ = repResp.Body.Close()
}
