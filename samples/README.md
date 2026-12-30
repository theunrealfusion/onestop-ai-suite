# Practice projects

Open **Projects** in the [running app](http://127.0.0.1:4173/#folder) to edit and run the examples. Alternatively, use Node.js from the repository root. The CLI and browser share [the same project code](../app/projects.js).

| Command | Project | Check your work |
| --- | --- | --- |
| `node samples/run.mjs 1` | Document Q&A | Return the matching passage with its ID and abstain on an unrelated query. |
| `node samples/run.mjs 2` | Research bot | Preserve both conflicting trial lengths and flag the missing refund evidence. |
| `node samples/run.mjs 3` | Code assistant | Find the failing negative input and compare both patches. |
| `node samples/run.mjs 4` | Support triage | Train a classifier, route confident tickets and report coverage and errors. |

## Capstone review

Create at least 20 new tickets covering clear requests, conflicting terms and unseen vocabulary. Label them before predicting. Split them into validation and final test cases. Select a confidence threshold using only validation cases, then run once on the test cases. Report the fraction handled automatically, the number of wrong automatic replies and two failure examples. Explain the trade-off between reducing review work and making mistakes.

The project directories contain earlier design proposals for larger services. Their Python commands illustrate proposed interfaces. The working versions above use local fixtures and require no external service.
