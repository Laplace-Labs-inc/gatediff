package diff

import (
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

// AddedLine represents a single added line in a unified diff hunk.
type AddedLine struct {
	LineNumber int      `json:"line_number"`
	Content    string   `json:"content"`
	Context    []string `json:"context"`
}

// Hunk represents a unified diff hunk within a file.
type Hunk struct {
	Header     string      `json:"header"`
	NewStart   int         `json:"new_start"`
	RawLines   []string    `json:"raw_lines"`
	AddedLines []AddedLine `json:"added_lines"`
}

// FileDiff represents all diff hunks for a single file.
type FileDiff struct {
	Path     string `json:"path"`
	Language string `json:"language"`
	IsTest   bool   `json:"is_test"`
	Hunks    []Hunk `json:"hunks"`
}

// ParsedDiff holds parsed files and summary counts for a unified diff.
type ParsedDiff struct {
	Files           []FileDiff `json:"files"`
	TotalAddedLines int        `json:"total_added_lines"`
}

var reHunkHeader = regexp.MustCompile(`^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@`)

// Parse parses a unified git diff into structured FileDiffs with added lines and surrounding context.
func Parse(raw string) ParsedDiff {
	lines := strings.Split(strings.ReplaceAll(raw, "\r\n", "\n"), "\n")
	var out ParsedDiff

	var curFile *FileDiff
	var curHunk *Hunk
	newLineNo := 0

	flushHunk := func() {
		if curFile != nil && curHunk != nil {
			populateAddedLines(curHunk)
			out.TotalAddedLines += len(curHunk.AddedLines)
			curFile.Hunks = append(curFile.Hunks, *curHunk)
			curHunk = nil
		}
	}
	flushFile := func() {
		flushHunk()
		if curFile != nil && len(curFile.Hunks) > 0 {
			out.Files = append(out.Files, *curFile)
		}
		curFile = nil
	}

	for _, line := range lines {
		switch {
		case strings.HasPrefix(line, "diff --git "):
			flushFile()
			parts := strings.Fields(line)
			p := ""
			if len(parts) >= 4 {
				p = strings.TrimPrefix(parts[3], "b/")
			}
			curFile = newFileDiff(p)
		case strings.HasPrefix(line, "+++ "):
			p := strings.TrimSpace(strings.TrimPrefix(line, "+++ "))
			if p == "/dev/null" {
				curFile = nil
				continue
			}
			p = strings.TrimPrefix(p, "b/")
			if curFile == nil {
				curFile = newFileDiff(p)
			} else if p != "" {
				curFile.Path = p
				curFile.Language = detectLanguage(p)
				curFile.IsTest = isTestOrFixture(p)
			}
		case strings.HasPrefix(line, "--- "):
			continue
		case strings.HasPrefix(line, "@@ "):
			if curFile == nil {
				curFile = newFileDiff("snippet.txt")
			}
			flushHunk()
			m := reHunkHeader.FindStringSubmatch(line)
			start := 1
			if len(m) >= 2 {
				if n, err := strconv.Atoi(m[1]); err == nil && n > 0 {
					start = n
				}
			}
			newLineNo = start
			curHunk = &Hunk{
				Header:   line,
				NewStart: newLineNo,
			}
		default:
			if curHunk != nil {
				curHunk.RawLines = append(curHunk.RawLines, line)
			}
		}
	}
	flushFile()
	return out
}

func populateAddedLines(h *Hunk) {
	lineNo := h.NewStart
	for i, raw := range h.RawLines {
		if strings.HasPrefix(raw, "+") && !strings.HasPrefix(raw, "+++") {
			ctxStart := i - 3
			if ctxStart < 0 {
				ctxStart = 0
			}
			ctxEnd := i + 4
			if ctxEnd > len(h.RawLines) {
				ctxEnd = len(h.RawLines)
			}
			ctx := make([]string, 0, ctxEnd-ctxStart)
			for j := ctxStart; j < ctxEnd; j++ {
				ctx = append(ctx, h.RawLines[j])
			}
			h.AddedLines = append(h.AddedLines, AddedLine{
				LineNumber: lineNo,
				Content:    strings.TrimPrefix(raw, "+"),
				Context:    ctx,
			})
			lineNo++
		} else if strings.HasPrefix(raw, "-") && !strings.HasPrefix(raw, "---") {
			// Deleted line does not advance new file line counter.
		} else if strings.HasPrefix(raw, `\ No newline`) {
			// Ignore marker.
		} else {
			lineNo++
		}
	}
}

func newFileDiff(path string) *FileDiff {
	return &FileDiff{
		Path:     path,
		Language: detectLanguage(path),
		IsTest:   isTestOrFixture(path),
	}
}

func detectLanguage(path string) string {
	switch strings.ToLower(filepath.Ext(path)) {
	case ".go":
		return "go"
	case ".ts", ".tsx":
		return "typescript"
	case ".js", ".jsx", ".mjs", ".cjs":
		return "javascript"
	case ".py":
		return "python"
	case ".rs":
		return "rust"
	case ".sol":
		return "solidity"
	case ".sql":
		return "sql"
	default:
		return "unknown"
	}
}

func isTestOrFixture(path string) bool {
	low := strings.ToLower(filepath.ToSlash(path))
	markers := []string{
		"_test.go", ".test.ts", ".test.tsx", ".test.js", ".test.jsx",
		".spec.ts", ".spec.tsx", ".spec.js", ".spec.jsx",
		"/testdata/", "/fixtures/", "/fixture/", "/__tests__/", "/tests/", "/mock/", "/mocks/", "mock_", "example",
	}
	for _, m := range markers {
		if strings.Contains(low, m) {
			return true
		}
	}
	return false
}
