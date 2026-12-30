# OneStop AI

A guided AI engineering course with 20 JavaScript labs, eight Python labs, a trainable language model and four projects. Inference runs locally without accounts or API keys.

## Start learning

From the repository root with Node.js 22 or newer, run

```sh
node serve.mjs
```

Open [OneStop AI](http://127.0.0.1:4173/) and choose **Start learning**. Stop the server with Ctrl+C. The loopback server serves [the app](app/) and a fixed list of Python lessons. Use the PORT environment variable to select a different port.

## Google login and admin settings

Use Node.js 22 or newer. Without Google credentials the course opens in local student mode. For local administration start `node serve.mjs --local-admin` and enter the terminal's single-use code in **Account** within ten minutes. The local admin vault belongs to that OS user and stays separate from Google accounts.

1. In [Google Auth Platform](https://console.cloud.google.com/auth/clients), configure the consent screen and create a Web application OAuth client. Add test users if the app is in testing.
2. Register exactly `http://127.0.0.1:4173/auth/callback` as the authorized redirect URI. If you change PORT, change this URI too.
3. Copy [.env.auth.example](.env.auth.example) to `.env.auth` and fill in GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET. Keep the secret on the server. Restart with `node serve.mjs` and open the course in a regular browser.
4. Sign in with Google, open **Account** and copy your account ID into ADMIN_GOOGLE_IDS. Use commas for multiple approved IDs. Restart and sign in again. No account becomes an administrator automatically.
5. In **Admin settings**, choose a provider and save its key, default model and enabled preference. Leave the key field empty to retain a saved key. Removing a provider removes the local copy. Revoke exposed keys at the provider too.

Google mode requires sign-in and disables local admin codes. Sessions expire after eight hours or a server restart. Browser progress is scoped to each profile on this device. Google credentials are used only for authentication.

### Compare local and cloud generation

Save a text chat model ID and key in **Admin settings**. **Test connection** makes one potentially billable generation request with the saved settings. Enable the provider and save to make it available to your account. To share it, the first Google administrator must also check the sharing option and list student Google account IDs in CLOUD_STUDENT_IDS in .env.auth. Restart after environment changes. Anonymous visitors have no cloud access.

In **Playground** or any **Python lab**, choose an enabled provider. Keep comparison checked to run the same inputs locally and remotely, or uncheck for cloud only. Prompts and retrieved passages go to the chosen provider. Use non-sensitive examples. Each lab can make up to three paid calls. The server caps cloud requests at 30 per minute across accounts. Set billing limits with each provider. The short token budgets favor lightweight chat models. Reasoning models may exhaust the budget before producing visible text.

Python still runs locally. Embeddings, tool execution, the browser bigram trainer and standalone notebooks stay local. The app sends only generation requests to the selected cloud model. A calculator result or retrieval abstention can require zero cloud calls. Run `node --test cloud.test.mjs auth.test.mjs` to test the adapters and permissions with simulated provider responses.

The local server stores each administrator's AES-GCM encrypted vault and a separate master key file in `~/.onestop-ai`. Protect this folder with OS account permissions. Anyone who can read both files can decrypt the vault. This setup is for a single trusted workstation. For a hosted deployment use HTTPS, secure cookies, a managed secret store and persistent server sessions. See the [Google web server OAuth flow](https://developers.google.com/identity/protocols/oauth2/web-server).

Run `node --test auth.test.mjs` for simulated Google responses and real local session and vault tests.

## Python labs

On a fresh checkout, install Python 3.12 and Node.js 22 or newer. Run these commands once from the repository root. Use `source .venv/bin/activate` in place of the activation line on macOS or Linux.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python tutorials/download_models.py
node serve.mjs
```

The server automatically uses the project virtual environment. Set ONESTOP_PYTHON to an interpreter path to override it. The installer verifies about 119 MB of model files in the ignored models directory. Later sessions only need `node serve.mjs`. Directly opening the HTML supports the JavaScript track only.

Open [Python labs](http://127.0.0.1:4173/#python) for local generation, RAG, agent workflows, evaluation and an API exercise. Change inputs, run the model and answer the knowledge check to record completion. Python and JavaScript progress are tracked separately. The app accepts data for the listed scripts only. Edit algorithms in the [Python scripts and notebooks](tutorials/README.md) using your project interpreter.

## How to study

1. Read the worked example. Predict the output and run the starter code.
2. Change one variable, rerun and write down why the result changed. The editor runs synchronous JavaScript and captures console.log output. Each run starts fresh and stops after three seconds.
3. Answer the knowledge check. A successful run and a correct answer mark a lesson complete. The checks assess understanding. They do not grade your edits.
4. Use **Playground** to train a word-level bigram model on your own text. Compare the loss curve and next-word probabilities before and after changing the corpus. Try different temperatures on the same model.
5. Finish the [practice projects](samples/README.md) and the support triage capstone. Keep a separate set of tickets for your final evaluation.

Progress, bookmarks, notes and JavaScript editor drafts stay in this browser for this origin. **My progress** exports a JSON copy. Clearing site data removes saved work. Playground training data and weights are temporary. Keep secrets out of prompts and run only code you trust.

## Curriculum

| Module | Practice |
| --- | --- |
| AI foundations | Fit a model, calculate gradients, inspect a tiny neural network and detect overfitting |
| Language models and transformers | Tokenize text, estimate conditional probabilities, tune temperature and compute attention |
| Embeddings and retrieval | Compare vectors, chunk passages, rank sources and measure recall |
| Prompts, tools and agents | Design contracts, validate responses, dispatch tools and stop loops |
| AI-assisted development and evaluation | Write boundary tests, review patches, measure classifier errors and gate a rollout |

The app links to primary research under **Resources**. Some labs use hand-built vectors, sample model outputs and deterministic policies so you can inspect each step. The browser course does not call a hosted LLM.

## Development

Run the starter examples and model tests with

```sh
node --test test.mjs
python tutorials/test_labs.py
python tutorials/test_notebooks.py
node test-python.mjs
node samples/run.mjs 4
```

Lesson definitions live in [course.js](app/course.js) and [systems.js](app/systems.js). The editor displays the body of each example function, so keep examples self-contained. The trainable playground lives in [model.js](app/model.js). No build step is required.

## Further study

The previous [cloud examples](reference/cloud/README.md) and [architecture notes](docs/) are reference material. The cloud integrations require separate dependencies and credentials and are outside the local test suite.

[MIT license](LICENSE)
