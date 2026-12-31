# Anyone may replay an Investigation, and the page never gives the answer away

Every stored Investigation has a public page on the Desk, at `/replay`, that needs no login. The pages are the project's showcase: somebody with a link and two minutes should see what went wrong, how the On-call agent investigated and what it concluded. **Storing an Investigation therefore publishes it.** That is acceptable because the Lab is always simulated (ADR-0001) and the Desk only stores reports about its own Incidents from people on its allowlist (ADR-0007, ADR-0008).

## Consequences

- **The Scenario's name is never shown**, because it often names the Fault. The pages show a number instead, from `src/ops_desk/desk/scenario_labels.py`. A packaged Scenario without one fails a test, and any other name shows as "Unlisted Scenario". The mapping is in this public repo, so this keeps the answer off the page, not secret.
- **The pages say that they don't know whether a Finding is right.** Grading comes in Phase 2.
- **Nobody who reported an Investigation is named.** Their user id is never read. The agent's own errors are written for whoever ran it and can name that person, their directories or their organisation, so they are never shown: each known kind has a fixed sentence instead, and any other gets a general one (`investigation_reader.py`). Only two kinds of error are shown as they are: the Desk's own answer to a bad request, and "There is no tool". Both are about what the model asked for.
- **Scripted Investigations are labelled as such**, at the top of their page and in the list. The label goes by the model's name, so it relies on whoever scripts one giving the model a name that starts with "scripted".
- **Postgres refuses writes from the pages.** Each read is a read-only transaction. The pages answer only GET and HEAD.
- **Stored text is untrusted.** It is always escaped and never read as Markdown or HTML, and the Content-Security-Policy allows no script and nothing from elsewhere.
- **The tools come first.** They share a machine with 256 MB, and a database that sleeps, with pages that anybody can ask for. So the work and memory that visitors can cause is limited:
  - One page is made at a time, off the event loop, from at most 256 kB of tool calls. A result that doesn't fit has a plain-text page of its own, which shows at most 100,000 characters and says so if there was more. The longest answer of any tool is about 80 kB.
  - Up to 8 MB of pages are kept, the list for a minute and an Investigation for ten. For ten more, an old page is shown while a new one is made, or if there can't be one.
  - The Desk knows which Investigations there are, up to the newest 10,000. Older ones have no page any more and answer 404. An address it doesn't know waits for its next look at the database, at most one a second, which everybody waiting shares. So addresses that lead nowhere never take a place in line from pages that do exist. A page that the Desk hasn't heard of yet, because it is new or the Desk has just started, waits for that same look first. A read that has started is finished even if its visitor's time is up, or after an outage each one would be cut short in turn. At most 8 different pages may wait. More are refused at once, but never the start of the list.
  - At most 16 large pages (over 32 kB as sent) are sent at a time. A visitor who takes more than 20 seconds over a piece of 16 kB, or more than 60 over the page, is dropped (`slow_readers.py`). The 20 seconds apply to the tools' answers too, and there to all of the answer at once.
- **An Investigation that is deleted from the database** can still be seen for up to twenty minutes here, and ten more in a browser.

## What a flood can still do

There is no limit for each visitor, because the Desk sees only Fly's proxy. So somebody determined can still:

- **Keep the database awake** by asking for made-up addresses, until Neon's Free plan runs out of hours. The pages then answer 503, and nothing can be stored until the hours are back. The tools go on working.
- **Keep others from large pages** by reading 16 of them slowly, over and over. Pages of the usual size aren't affected.
- **Keep others from pages that aren't kept**, once there are more than 8 MB of real ones, by asking for many of those at a time. The start of the list still loads.
- **Use up the machine with thousands of open connections.** Each takes about 25 kB, whatever it asks for, so this isn't about these pages. In a test 1,000 slow readers took the Desk from 84 MB to at most 132 MB. A limit on connections in `fly.toml` would stop it, but would also turn away callers of the tools.

## Considered Options

- **The Scenario's label in its YAML file**: rejected. The Desk would have to load every Scenario to show a list, and a label belongs to the page, not to the state of a Lab.
- **Unlisted pages, for people with the link only**: rejected, because there is nothing private in them. The address is the random id the Desk already gives each Investigation, so it doesn't show how many there are, but nothing relies on it being secret.
- **`GET /investigations`**: rejected. That path takes writes from people with a token. With a path of its own, "these pages only read" is true of the whole path.
- **Cleaning the agent's errors with patterns**: tried and rejected. No list of patterns covers every way to name a person or a place.
- **Showing a result of any length**: rejected. A report can hold one of 4 MB, and no tool gives a result near that.
- **A database role that can only read**: stronger than a read-only transaction, but one more secret for the maintainer to set up. Worth another look if the pages ever run apart from the Desk.
- **A static site, or a JavaScript front end**: rejected. The first needs a build for each Investigation, the second a build tool, for pages that only show text.
