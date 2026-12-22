# Publish AIGRIM — remaining account steps

Status 2026-12-22: repository complete except the two steps below,
which need the creator polymath's own accounts/permissions.
Package verified: `npm pack --dry-run` -> aigrim-0.6.2.tgz, 34.0kB,
18 files, includes src/aigrim.wasm (34.1kB). Tests pass.

## 8. WASM binary built by CI into releases
The GitHub integration cannot push .github/workflows files (403,
no Workflows permission). One-time creator step, either:
- GitHub web UI: Add file -> path `.github/workflows/wasm.yml`,
  paste the workflow (kept locally in this repo folder), commit; or
- Grant the Muse GitHub App Workflows permission, then Grimelia pushes it.
After that CI builds the Rust core to wasm32 on every push and uploads
the .wasm as a build artifact; tag a release to attach it permanently.

## 9. npm publish
1. Create account at npmjs.com (creator only).
2. Create an access token (Automation/Granular, publish permission)
   and give it to Grimelia through the secure vault — never in chat.
3. Grimelia runs `npm publish --access public` and verifies
   `npm view aigrim` shows 0.6.2.
Alternative: creator runs `npm login` + `npm publish --access public`
in the repo folder themself; same result.
