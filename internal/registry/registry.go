package registry

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"html"
	"strings"
	"sync"
)

//go:embed snapshot.json
var snapshotJSON []byte

// Entry represents a single live-indexed protocol repository in the Laplace Registry.
type Entry struct {
	Repo          string `json:"repo"`
	Owner         string `json:"owner"`
	RepoName      string `json:"repo_name"`
	Name          string `json:"name"`
	Cluster       string `json:"cluster"`
	ClusterLabel  string `json:"cluster_label"`
	Role          string `json:"role"`
	UpstreamRef   string `json:"upstream_ref,omitempty"`
	Stack         string `json:"stack"`
	Language      string `json:"language"`
	Stars         int    `json:"stars"`
	DefaultBranch string `json:"default_branch"`
	HeadSHA       string `json:"head_sha"`
	HeadSHAFull   string `json:"head_sha_full"`
	HeadURL       string `json:"head_url"`
	HeadDate      string `json:"head_date"`
	LatestTag     string `json:"latest_tag"`
	ReleaseDate   string `json:"release_date"`
	ReleaseURL    string `json:"release_url"`
	ManifestFile  string `json:"manifest_file,omitempty"`
	ManifestURL   string `json:"manifest_url,omitempty"`
	CartridgeID   string `json:"cartridge_id"`
	HTMLURL       string `json:"html_url"`
	ParityStatus  string `json:"parity_status"`
	PinSummary    string `json:"pin_summary"`
}

// Snapshot is the signed, immutable point-in-time registry manifest.
type Snapshot struct {
	Schema            string            `json:"schema"`
	GeneratedAt       string            `json:"generated_at"`
	RegistrySHA256    string            `json:"registry_sha256"`
	TotalProtocols    int               `json:"total_protocols"`
	StatusCounts      map[string]int    `json:"status_counts"`
	UpstreamBaselines map[string]string `json:"upstream_baselines"`
	Entries           []Entry           `json:"entries"`
}

var (
	loadOnce     sync.Once
	cachedSnap   Snapshot
	cachedByRepo map[string]Entry
	loadErr      error
)

// LoadSnapshot parses and caches the embedded registry snapshot.
func LoadSnapshot() (Snapshot, error) {
	loadOnce.Do(func() {
		if err := json.Unmarshal(snapshotJSON, &cachedSnap); err != nil {
			loadErr = err
			return
		}
		cachedByRepo = make(map[string]Entry, len(cachedSnap.Entries))
		for _, e := range cachedSnap.Entries {
			cachedByRepo[strings.ToLower(e.Repo)] = e
		}
	})
	return cachedSnap, loadErr
}

// FindEntry looks up an indexed repository case-insensitively by owner and repo.
func FindEntry(owner, repo string) (Entry, bool) {
	if _, err := LoadSnapshot(); err != nil {
		return Entry{}, false
	}
	cleanRepo := strings.TrimSuffix(strings.TrimSpace(repo), ".svg")
	key := strings.ToLower(strings.TrimSpace(owner) + "/" + cleanRepo)
	e, ok := cachedByRepo[key]
	return e, ok
}

// RenderBadgeSVG renders a crisp Swiss-editorial flat SVG status badge for README embeds.
func RenderBadgeSVG(owner, repo string) ([]byte, bool) {
	e, found := FindEntry(owner, repo)
	leftText := "laplace registry"
	rightText := "unindexed"
	rightBg := "#52525b"

	if found {
		tag := e.LatestTag
		if len(tag) > 18 {
			tag = tag[:18]
		}
		switch e.ParityStatus {
		case "UPSTREAM_BASELINE":
			rightText = fmt.Sprintf("%s · upstream", tag)
			rightBg = "#18181b"
		case "RELEASE_PARITY":
			rightText = fmt.Sprintf("%s · parity", tag)
			rightBg = "#166534"
		case "PIN_DRIFT_OBSERVED":
			rightText = fmt.Sprintf("%s · pin drift", tag)
			rightBg = "#92400e"
		default:
			rightText = fmt.Sprintf("%s · tracked", tag)
			rightBg = "#3f3f46"
		}
	}

	leftW := len(leftText)*6 + 18
	rightW := len(rightText)*6 + 18
	totalW := leftW + rightW

	svg := fmt.Sprintf(`<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="20" role="img" aria-label="%s: %s">
  <title>%s: %s</title>
  <clipPath id="r"><rect width="%d" height="20" rx="3" fill="#fff"/></clipPath>
  <g clip-path="url(#r)">
    <rect width="%d" height="20" fill="#27272a"/>
    <rect x="%d" width="%d" height="20" fill="%s"/>
  </g>
  <g fill="#fff" text-anchor="middle" font-family="ui-monospace,SFMono-Regular,Menlo,Consolas,monospace" font-size="11">
    <text x="%d" y="14">%s</text>
    <text x="%d" y="14">%s</text>
  </g>
</svg>
`,
		totalW,
		html.EscapeString(leftText), html.EscapeString(rightText),
		html.EscapeString(leftText), html.EscapeString(rightText),
		totalW,
		leftW,
		leftW, rightW, rightBg,
		leftW/2, html.EscapeString(leftText),
		leftW+rightW/2, html.EscapeString(rightText),
	)
	return []byte(svg), found
}
