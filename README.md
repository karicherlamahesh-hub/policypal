# PolicyPal: RAG-Based AI Policy Assistant

**An internal AI assistant that answers employee policy questions in seconds, cites the exact clause, and says "I don't know" instead of guessing.**

**Live demo:** [policypal-demo.streamlit.app](https://policypal-demo.streamlit.app/) (password protected; ask the author for access)

![Python](https://img.shields.io/badge/Python-3.12-3776AB) ![Claude](https://img.shields.io/badge/LLM-Claude%20Opus%205.5-D97757) ![Qdrant](https://img.shields.io/badge/Vector%20DB-Qdrant-DC244C) ![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B) ![Tests](https://img.shields.io/badge/tests-32%20passing-2EA44F)

## The problem

New employees ask HR the same questions every week: *Can I take leave in my first month? My laptop broke, who do I call? Can I paste a client's CV into ChatGPT?* Large Indian IT firms now answer most of these with internal AI assistants. PolicyPal is a working version of that idea, built for **Kaveri Pathway Immigration Services**, a *fictional* Hyderabad company that prepares US EB-1A, EB-2 NIW and O-1A petitions.

The knowledge base is 5 policy documents (HR, IT and data security, case workflow, petition drafting standards and client communication), written as sample data for this project.

## Results

Measured on a 30-question test set (`eval/run_eval.py`), including questions the policies do *not* cover:

| Metric | Result |
|---|---|
| Right policy section ranked 1st (Hit@1) | **96%** |
| Right policy section in the top 5 sent to Claude (Hit@5) | **100%** |
| Mean reciprocal rank | **0.98** |
| Answers with the key fact and a correct citation | **28 / 30** on the first run; both misses were scoring-script wording, not wrong answers |
| Out-of-scope questions answered with "couldn't find" instead of a guess | **3 / 3** |
| Average response time | **about 5 seconds** |
| Cost per question | **about $0.015 (₹1.3)** |

## Example

> **Q:** I joined 2 weeks ago. Can I take leave for Sankranti?
>
> **PolicyPal:** Good news: you don't need to apply for leave for Sankranti. It is one of our fixed company holidays [KP-HR-01 §5.2]. Since you joined 2 weeks ago, you are still in your first 30 days, so any *extra* days are allowed only for medical or family emergencies, with approval from your Reporting Manager and HR [KP-HR-01 §3.4].

The answer combines two different policy sections, and each fact links to its clause.

## Screenshots

| A cited answer | Home screen | Password screen |
|---|---|---|
| ![PolicyPal answering an NIW drafting question with clause citations](docs/screenshots/answer.png) | ![PolicyPal home screen with role selector and example questions](docs/screenshots/home.png) | ![Password screen of the live demo](docs/screenshots/password.png) |

## Design decisions

- **Hybrid search, not just vectors.** Immigration work is full of exact terms (I-140, Dhanasar, RFE, P1 ticket) that pure meaning-based search handles poorly. BM25 keyword search runs next to dense embeddings, and Reciprocal Rank Fusion merges the two lists.
- **Rerank before generating.** A cross-encoder re-reads the 15 candidates, and only the best 5 reach Claude. That keeps prompts small and accurate.
- **Chunk by policy section.** Chunks follow the documents' own numbering, so a rule is never cut in half and every answer can cite `§3.4`.
- **Privacy before the API.** Passport, A-number, USCIS receipt, Aadhaar and PAN numbers are masked before a question leaves the server or reaches the logs, which mirrors the company's own data policy.
- **Measured, not assumed.** An evaluation script with a fixed question set scores search and answer quality, so every change can be compared with a number.
- **Free where possible.** Embeddings, keyword search, reranking and the vector database all run locally, and only answer generation is paid.

## What makes it advanced

| Feature | What it does | Tool |
|---|---|---|
| Structure-aware chunking | Cuts PDFs by numbered section, never in the middle of a rule, and keeps policy number, section and page for citations | PyMuPDF |
| Hybrid search | Combines meaning-based search with keyword search, so both "Can I go home for a festival?" and "I-140" find the right rule | Qdrant + fastembed (BGE + BM25) |
| Reranking | A second model re-reads the top 15 results and puts the best ones first | MiniLM cross-encoder |
| Follow-up questions | Rewrites "what about sick leave?" into a full question before searching | Claude |
| Grounded answers with citations | Answers only from the retrieved text and cites each fact | Claude (Opus 5.5) |
| Role-based access | Each role can search only the policies it is allowed to see | Qdrant filters |
| Privacy filter | Hides passport numbers, A-numbers, USCIS receipt numbers, Aadhaar, PAN, emails and phone numbers before anything is sent to Claude or logged | Python regex |
| Insights dashboard | Shows questions per day, unanswered questions (gaps in policy), response time, feedback and cost | Streamlit |
| Evaluation | 30 test questions measure search accuracy (Hit@1, Hit@5, MRR) and answer quality | `eval/run_eval.py` |
| Automatic tests | 32 tests run offline in seconds | pytest |

## How it works

```mermaid
flowchart LR
    subgraph A["Part A: Indexing (once)"]
        PDF[Policy PDFs] --> Chunk[Split by section] --> Emb[Dense + keyword embeddings] --> DB[(Qdrant)]
    end
    subgraph B["Part B: Every question"]
        Q[Question] --> P[Privacy filter] --> RW[Rewrite follow-up] --> S[Hybrid search + role filter] --> R[Rerank, keep top 5] --> C[Claude writes cited answer] --> UI[Chat screen]
    end
    DB --> S
```

## Run it yourself

### Option A: Run it in your browser with GitHub Codespaces (nothing to install)

Use this option on a work laptop or any computer where you can't install software. The code runs on a free cloud computer from GitHub. Personal GitHub accounts get free monthly Codespaces hours, which is plenty for this project.

#### One time only

1. **Get a Claude API key.** Go to [console.anthropic.com](https://console.anthropic.com), sign up and add $5 under **Billing**. Then open **API Keys**, click **Create Key** and copy the key. It starts with `sk-ant-`.
2. **Save the key as a Codespaces secret.** This keeps it out of the code. On GitHub, click your profile picture, then **Settings → Codespaces → New secret**. Set **Name** to `ANTHROPIC_API_KEY`, paste the key into **Value**, choose the `policypal` repository under **Repository access**, and click **Add secret**.
3. **Create the codespace.** Open the `policypal` repository on GitHub and click the green **Code** button. Choose the **Codespaces** tab, then **Create codespace on main**.
4. **Wait about 5 minutes.** The first start installs everything and builds the search index. You'll see VS Code open in the browser, with a terminal at the bottom showing progress.

#### Every time you want to use it

1. Go to [github.com/codespaces](https://github.com/codespaces) and open your PolicyPal codespace.
2. In the terminal at the bottom, type the line below and press Enter:
   ```
   python -m streamlit run app.py
   ```
3. A pop-up offers **Open in Browser**. Click it to open the chat. If you miss the pop-up, open the **Ports** tab next to the terminal and click the globe icon on port 8501.
4. When you're done, close the tab. GitHub stops the codespace after 30 minutes without use, so your free hours aren't wasted.

To check the setup at any time, run `python check_setup.py` in the codespace terminal.

### Option B: Run it on your own computer

#### Setup (about 15 minutes, one time only)

You need a computer with internet access and a Claude API key. You don't need to write any code.

##### 1. Install Python

Download **Python 3.12** from [python.org/downloads](https://www.python.org/downloads/) and install it.
On Windows, **tick "Add python.exe to PATH"** on the first screen of the installer.

##### 2. Get a Claude API key

1. Go to [console.anthropic.com](https://console.anthropic.com) and sign up.
2. Add credit under **Billing**. $5 is plenty for building and testing.
3. Open **API Keys**, click **Create Key** and copy the key. It starts with `sk-ant-`.

##### 3. Open a terminal in the PolicyPal folder

- **Windows:** open the `policypal` folder in File Explorer, click the address bar, type `cmd` and press Enter.
- **Mac:** right-click the `policypal` folder and choose **New Terminal at Folder**.

##### 4. Install PolicyPal

Copy and paste these lines one at a time and press Enter after each.

**Windows**
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
notepad .env
```

**Mac**
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
open -e .env
```

The last line opens the `.env` file. Paste your key after `ANTHROPIC_API_KEY=` (no spaces), then save and close it.

##### 5. Check everything

```
python check_setup.py
```

The first run downloads the free search models (about 200 MB). Every line should say `[OK]`.

##### 6. Build the search index

```
python ingest.py
```

### Option C: Put it online with a password (Streamlit Community Cloud, free)

This gives you a web link that recruiters can open on any device. A password and a daily question limit protect your Claude credit.

1. **Set a spending limit first.** In [console.anthropic.com](https://console.anthropic.com), open **Settings → Limits** and set a low monthly spend limit, for example $10. This is the real safety net.
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **Continue with GitHub**. Allow Streamlit to see your repositories, including private ones.
3. Click **Create app**, then choose **Deploy a public app from GitHub** if asked.
4. Fill in the form:
   - **Repository:** `karicherlamahesh-hub/policypal`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **App URL:** pick a name, for example `policypal-demo`
5. Click **Advanced settings**. Choose **Python 3.12**, then paste this into the **Secrets** box, using your own key and a password you choose:
   ```
   ANTHROPIC_API_KEY = "sk-ant-..."
   POLICYPAL_PASSWORD = "choose-a-password"
   POLICYPAL_DAILY_LIMIT = "50"
   ```
6. Click **Save**, then **Deploy**. The first start takes about 5 to 10 minutes while it installs everything and builds the search index.
7. Open the link, enter your password and ask a question.

To share it, send people the link and the password. Change the password at any time under **Manage app → Settings → Secrets**. The app sleeps after 12 hours without visitors; the next visitor wakes it up in about a minute.

## Using PolicyPal

Each time you want to use it, open a terminal in the folder and run:

**Windows:** `.venv\Scripts\activate` then `python -m streamlit run app.py`
**Mac:** `source .venv/bin/activate` then `python -m streamlit run app.py`

Open `http://localhost:8501` in your browser. To stop PolicyPal, press **Ctrl + C** in the terminal.

- **Chat page:** ask questions, open **Sources checked** to see the exact policy text used, and rate answers with 👍 or 👎.
- **Role selector** (left side): switch between Employee, Case Team and HR / Admin to see role-based access.
- **Insights** (left menu): usage, unanswered questions and cost.
- **Changing policies:** put new or updated PDFs in `data/policies`, then either run `python ingest.py` while the app is closed, or choose the HR / Admin role and click **Rebuild index from PDFs**.

PDFs work best when sections are numbered like `3. Probation` and rules like `3.4 Leave in the first 30 days...`.

## Testing

```
python -m pytest -q                 # 32 automatic tests, free, offline
python eval/run_eval.py             # search accuracy on 30 questions, free
python eval/run_eval.py --answers   # also checks Claude's answers (about $0.50)
```

## Project structure

```
app.py                  starts PolicyPal (menu)
chat.py                 chat screen
.devcontainer/          GitHub Codespaces setup
views/insights.py       insights dashboard
ingest.py               builds the search index from the PDFs
check_setup.py          setup checker
policypal/
  config.py             all settings (model, roles, search sizes)
  parsing.py            PDF reading and chunking
  search.py             hybrid search and reranking
  assistant.py          prompts and Claude calls
  privacy.py            personal data filter
  logger.py             question logs for the Insights page
data/policies/          the 5 policy PDFs
eval/                   test questions and scoring script
tests/                  automatic tests
```

## Cost

Search runs on your own computer for free. Only Claude is paid. Each question costs roughly ₹1 to ₹2 with Claude Opus 5.5. To spend less, set `POLICYPAL_MODEL=claude-sonnet-5-5` or `claude-haiku-5-5` in `.env`.

## Limitations

- It only knows what is in the PDFs. Rebuild the index after a policy changes.
- The privacy filter catches common ID formats, not every kind of personal data, such as names.
- Fees and USCIS processing times are deliberately left out of the policies because they change often.
- Sample data only: Kaveri Pathway is a fictional company, and nothing here is legal advice.
