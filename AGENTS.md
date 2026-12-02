# AGENTS.md

Instructions for coding agents working in `/root/soi-chi-city` (`threads-extract`).

## Production Deployment & Restart Requirement

This project is deployed live at **`https://threads.phongna.id.vn`**.

- **Web server:** FastAPI (`threads-extract-web`) running via `systemd` unit `threads-extract-web.service` (`/etc/systemd/system/threads-extract-web.service`), bound to `127.0.0.1:8080`.
- **Reverse proxy:** Nginx (`/etc/nginx/sites-available/threads.phongna.id.vn`) proxies `https://threads.phongna.id.vn` → `http://127.0.0.1:8080`.
- **Editable install:** `.venv` imports directly from `src/threads_extract`, so code edits are picked up on restart without reinstalling.

### Required after code changes

Whenever you finish editing backend Python code, frontend files (`src/threads_extract/static/`), or dependencies, **you must restart the production server** so the live site reflects the changes:

```bash
# After code / static UI edits:
restart-threads
# (equivalent to: ./scripts/restart.sh)

# After changing pyproject.toml or uv.lock:
restart-threads --sync
```

`restart-threads` restarts `threads-extract-web.service`, waits until `http://127.0.0.1:8080/` responds with HTTP 200, and prints recent logs automatically if startup fails.

### Useful commands

```bash
uv run pytest                                  # Run offline tests before restarting
journalctl -u threads-extract-web -n 50        # View recent server logs
journalctl -u threads-extract-web -f           # Stream live server logs
nginx -t && systemctl reload nginx             # Validate & reload after any Nginx edits
```

### Guardrails

- **Do not bind this app to port 80/443.** Nginx owns ports 80/443 and shares this VPS with other sites (e.g., `jobs.phongna.id.vn` on `127.0.0.1:8000`). Keep `threads-extract-web` bound to `127.0.0.1:8080`.
- **Use `threads-extract-web.service`**, not the legacy disabled `threads-extract.service`.
- **Never delete user data** in `output/` (including `output/history.db`) or `assets/` unless explicitly requested.
