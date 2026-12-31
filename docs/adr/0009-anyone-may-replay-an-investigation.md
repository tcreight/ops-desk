# Anyone may replay an Investigation, and the page never gives the answer away

Every stored Investigation has a public page on the Desk, at `/replay`, that needs no login. The pages are the project's showcase: somebody with a link and two minutes should see what went wrong, how the On-call agent investigated and what it concluded. **Storing an Investigation therefore publishes it.** That is acceptable because the Lab is always simulated (ADR-0001) and the Desk only stores reports about its own Incidents from people on its allowlist (ADR-0007, ADR-0008).

## Consequences

- **The Scenario's name is never shown**, because it often names the Fault. The pages show a number instead, from `src/ops_desk/desk/scenario_labels.py`. A packaged Scenario without one fails a test, and any other name shows as "Unlisted Scenario". The mapping is in this public repo, so this keeps the answer off the page, not secret.
- **The pages say that they don't know whether a Finding is right.** Grading comes in Phase 2.
- **Nobody who reported an Investigation is named.** Their user id is never read. The agent's own error texts can quote it, or the directory a login is kept in, so those are cleaned as they are read (`investigation_reader.py`).
- **Postgres refuses writes from the pages.** Each read is a read-only transaction. The pages answer only GET and HEAD.
- **Stored text is untrusted.** It is always escaped and never read as Markdown or HTML, and the Content-Security-Policy allows no script and nothing from elsewhere.
- **The tools come first.** One page is made at a time, off the event loop, from at most 512 kB of tool results. A longer result has a plain-text page of its own. Pages are kept compressed, and unpacked a piece at a time for a visitor who doesn't take that. A page is kept in memory for a while, a minute for the list and ten for an Investigation, so a popular link doesn't keep the database awake. Somebody who tries still can: then Neon's Free plan runs out of hours and the pages answer 503, while the tools go on working.
- **An Investigation that is deleted from the database** can still be seen for up to ten minutes here, and as long again in a browser.

## Considered Options

- **The Scenario's label in its YAML file**: rejected. The Desk would have to load every Scenario to show a list, and a label belongs to the page, not to the state of a Lab.
- **Unlisted pages, for people with the link only**: rejected, because there is nothing private in them. The address is the random id the Desk already gives each Investigation, so it doesn't show how many there are, but nothing relies on it being secret.
- **`GET /investigations`**: rejected. That path takes writes from people with a token. With a path of its own, "these pages only read" is true of the whole path.
- **A database role that can only read**: stronger than a read-only transaction, but one more secret for the maintainer to set up. Worth another look if the pages ever run apart from the Desk.
- **A static site, or a JavaScript front end**: rejected. The first needs a build for each Investigation, the second a build tool, for pages that only show text.
