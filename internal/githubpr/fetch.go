package githubpr

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"regexp"
	"strings"
	"time"
)

var reGitHubPR = regexp.MustCompile(`^https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/pull/\d+$`)

// ValidatePRURL ensures only canonical public github.com PR URLs are accepted (prevents SSRF).
func ValidatePRURL(raw string) (string, error) {
	clean := strings.TrimSpace(strings.TrimSuffix(raw, "/"))
	if !reGitHubPR.MatchString(clean) {
		return "", fmt.Errorf("invalid GitHub PR URL: expected https://github.com/<owner>/<repo>/pull/<number>")
	}
	return clean, nil
}

// FetchDiff downloads the unified diff of a public GitHub PR safely.
func FetchDiff(ctx context.Context, prURL string) (string, error) {
	clean, err := ValidatePRURL(prURL)
	if err != nil {
		return "", err
	}
	diffURL := clean + ".diff"
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, diffURL, nil)
	if err != nil {
		return "", err
	}
	req.Header.Set("Accept", "application/vnd.github.v3.diff")
	req.Header.Set("User-Agent", "GateDiff-MVP/0.1")

	client := &http.Client{Timeout: 12 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return "", fmt.Errorf("failed to fetch PR diff: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("github returned HTTP %d for %s", resp.StatusCode, diffURL)
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 2<<20))
	if err != nil {
		return "", err
	}
	return string(body), nil
}
