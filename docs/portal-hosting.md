# Portal hosting (decision 43)

The portal is one file, `portal/index.html`. It is published to Cloudflare as a Worker named `ttm-portal` that serves only that file, at `https://ttm-portal.<your-subdomain>.workers.dev`. Cloudflare Access sits in front of it: only the emails on the allow list can open it, after a one-time code sent to their inbox.

`.github/workflows/portal-deploy.yml` publishes after every ledger or control run and after any push that changes the page. It does nothing until the repo variable `PORTAL_DEPLOY` is `on`, so the page cannot go online before the lock exists.

## One-time setup (Daniel, about 15 minutes, in this order)

1. **Lock first.** Cloudflare dashboard > Zero Trust (first time: pick a team name and the Free plan) > Access > Applications > Add an application > Self-hosted.
   - Application domain: `ttm-portal.<your-subdomain>.workers.dev` (your subdomain is under Workers & Pages > Overview, right side).
   - Policy: Action Allow, Include > Emails > your email and Joseph's email.
   - Login method: One-time PIN.
2. **Token for GitHub.** Cloudflare dashboard > My Profile > API Tokens > Create Token > template "Edit Cloudflare Workers" > your account > Create. Copy it once.
3. **Give GitHub the token.** GitHub > to-the-moon > Settings > Secrets and variables > Actions:
   - Secrets: `CLOUDFLARE_API_TOKEN` = the token; `CLOUDFLARE_ACCOUNT_ID` = `6b9360a52959417c6ea3494a1844c27c`.
   - Variables: `PORTAL_DEPLOY` = `on`.
4. **First publish.** GitHub > Actions > portal-deploy > Run workflow. Open the address in a private window: it must ask for an email first. If it shows the portal without asking, set `PORTAL_DEPLOY` to `off` and recheck step 1.

## Joseph

He opens the same address, types his email, and enters the code Cloudflare emails him. The buttons on the page open GitHub issues, so he also needs to be signed in to GitHub.
