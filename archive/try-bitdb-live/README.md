# Archived: Try BitDB Live Playground

Archived on 2026-12-28 from `website/` (at commit `6cede94`).

This directory preserves the interactive **"Try BitDB live"** playground that previously lived at `#playground` on the BitDB website (`https://getbitdb.pages.dev/`), including its HTML section, CSS styles, and JavaScript client (wired to `bitdb-server` on AWS EC2 with an offline demo cache fallback).

## Contents

- `playground.html` — The `#playground` section markup along with the original top-nav link and hero CTA button.
- `playground.css` — All `.pg-*` layout, status pill, search bar, result card, telemetry card, and responsive rules from `website/styles.css`.
- `playground.js` — Section 6 (`DEMO_PASSAGES`, `DEFAULT_AWS_URL`, `probeAwsHealth`, `renderPlaygroundResult`, `runDemoQuery`, `executePlaygroundQuery`, and event listeners) plus the `probeAwsHealth` startup call from `website/app.js`.

## Restoring

To restore the playground into `website/`:
1. Re-insert the nav link, hero button, and `<section id="playground">` from `playground.html` into `website/index.html`, and flip the alternating `band` / `wrap` classes on the sections below it (`#how` through `<footer>`).
2. Append `playground.css` to `website/styles.css`.
3. Paste `playground.js` back into the IIFE in `website/app.js` and re-add the `probeAwsHealth(...)` call in the init block.
4. Update `DEFAULT_AWS_URL` in `playground.js` if the `bitdb-server` endpoint has changed (see `deploy/aws/` for the EC2 deployment setup).
