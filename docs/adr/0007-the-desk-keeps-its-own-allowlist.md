# AuthKit says who is calling; the Desk decides who may

The Desk checks each access token itself: signature, issuer, audience, expiry and the `lab:read` scope. It then also requires the token's user id to be on its own allowlist, `DESK_ALLOWED_USERS`. AuthKit's sign-up setting is the first gate, but it can't be the only one, for two reasons in its docs:

- **Scopes don't tell people apart.** An MCP client that registers itself can get `lab:read` only as an environment-wide default scope, and then every such client gets it, whoever logs in ([default scopes](https://workos.com/docs/authkit/connect/token-claims#default-scopes-for-dynamically-registered-clients)).
- **Sign-up is one switch, and invitations go around it.** An invitation that names no organization can be accepted with any email address ([invitations](https://workos.com/docs/authkit/invitations#without-organization-membership)).

The allowlist holds user ids because an access token carries no email address.

## Consequences

- `lab:read` is checked on the whole MCP endpoint, before any message is read. Only there can the answer still be an HTTP 403, and a new tool is covered without its author doing anything. A tool that needs a different scope would need a new design, but ADR-0002 rules out the likely reason for one through Phases 1 to 3.
- `investigations:write` will reach every allowlisted person's MCP clients too, once it is a default scope. The scope limits what a token is for, not who holds it.
- A Desk that other machines can reach doesn't start without auth, unless `DESK_AUTH=off` says so.
- Adding or removing a person means a deploy. Running the CI workflow by hand on `main` does one without a merge.

## Considered Options

- **AuthKit's sign-up setting alone**: rejected, because one click in a dashboard would open the Desk.
- **Roles from an AuthKit organization**: a role claim in the token, or a WorkOS API call per user. Rejected while there are only a few users. The first means keeping an organization and a token template, the second means giving the Desk a WorkOS API key to store.
- **A scope for each tool, checked inside the tool**: rejected, because by then the HTTP status is already 200, so clients never learn that they need another scope.
