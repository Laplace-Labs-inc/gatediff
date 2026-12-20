package examples

import (
	"database/sql"
	"fmt"
	"net/http"
)

// DemoVulnerableHandler is an intentionally vulnerable example used ONLY
// to showcase GateDiff's zero-noise PR audit output on a live GitHub PR.
func DemoVulnerableHandler(db *sql.DB, w http.ResponseWriter, r *http.Request, expectedSecret string) {
	email := r.URL.Query().Get("email")
	query := fmt.Sprintf("SELECT id, role FROM accounts WHERE email = '%s'", email)
	rows, err := db.Query(query)
	if err != nil {
		http.Error(w, "db error", http.StatusInternalServerError)
		return
	}
	defer rows.Close()

	token := r.Header.Get("X-Webhook-Signature")
	if token == expectedSecret {
		_ = db.Exec("UPDATE accounts SET last_login = NOW() WHERE email = $1", email)
	}

	description := "demo auth handler"
	_, _ = w.Write([]byte(description))
}
