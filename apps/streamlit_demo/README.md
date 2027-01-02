# LEANN Local Workspace and Evaluator Lab

## Local workspace

`product_app.py` is the local, single-user interface for creating and managing
real LEANN indexes. It supports local folders and uploads, semantic/lexical/
hybrid search, retrieval with optional answer generation, and the existing
document, code, browser, mail, chat-export, and MCP/web connectors.

Run it from the repository root:

```powershell
python -m pip install -r apps/streamlit_demo/requirements.txt
python -m streamlit run apps/streamlit_demo/product_app.py
```

The workspace writes indexes to `.leann/indexes` by default; change the local
directory in the sidebar to use another location. Supported file types include
PDF, Markdown, text, and common programming/configuration formats. Folder scans
skip hidden and generated directories. Integration availability depends on the
platform, credentials, and optional connector packages; unavailable integrations
show an error in the app.

This entry point is for a trusted local machine, not a shared or hosted
multi-user service. Files and indexes remain local when using local embedding
and generation options. Selecting an external embedding provider can send
source text for embedding; selecting an external answer provider sends the
question and retrieved passages after explicit consent. The workspace asks for
consent before using an external embedding provider.

The **Evaluator walkthrough** page links to the separate technical evaluator
app below.

### Model evaluation

Choose **Model evaluation** in the local workspace and upload a CSV containing
one row per test example, with an actual-label column and a predicted-label
column. For example:

```csv
y_true,y_pred,y_score
0,0,0.12
1,1,0.91
1,0,0.66
```

The app reports accuracy, precision, recall, F1-score, and ROC-AUC. For binary
classification, choose the positive class and optionally provide its score or
probability column to calculate ROC-AUC. For multiclass ROC-AUC, provide one
probability column per class, with probabilities summing to 1 for each row.
Precision, recall, and F1 can use positive-class, macro, weighted, or micro
averaging, as applicable. The app evaluates supplied predictions; it does not
load or execute uploaded model code. A policy/report PDF alone does not contain
the labeled test outputs needed to calculate these metrics.

## Evaluator Lab

The Streamlit app is a guided, interactive explanation of LEANN's text-retrieval
pipeline. It is designed for a technical evaluation: build an index, inspect
source passages and measured artifacts, adjust retrieval settings, run a small
labeled evaluation, and follow links to the implementation.

## Walkthrough

Use the sidebar to move through these stages:

1. Problem framing and corpus selection.
2. Parsing, source metadata, sentence-aware chunking, and optional AST-aware
   chunking for supported code files.
3. Pretrained Transformer embedding inference and vector dimensions.
4. HNSW graph construction and approximate-nearest-neighbor search.
5. Compact storage, embedding recomputation, and measured on-disk artifacts.
6. Semantic, lexical BM25, and hybrid retrieval controls.
7. Optional retrieval-augmented generation (RAG), with an explicit provider
   disclosure and consent.
8. Source-level Recall@k, Precision@k, MRR@k, and measured query latency on a
   small, labeled sample set.
9. Hosted-workspace operations, privacy boundaries, and limitations.

The built-in sample reads selected LEANN documentation and source files from the
repository checkout. Its evaluation labels are handwritten and source-level.
The sample is for explaining the pipeline, not for claiming large-scale quality
or performance. The curated sample is limited to 320,000 extracted characters
and 1,600 passages so the full AST-aware sample can be built in the demo.

## Run locally

From the repository root:

```powershell
python -m pip install -r apps/streamlit_demo/requirements.txt
python -m streamlit run apps/streamlit_demo/app.py
```

The public sample works without an identity provider, S3 bucket, or LLM key.
Private uploads intentionally stay disabled until OIDC and private S3 storage
are configured.

## Verified local smoke evaluation (not a benchmark)

On one local run, building the full AST-aware sample produced 1,222 passages,
including 1,085 passages with AST line-range metadata; the embedding phase took
about 2 minutes 21 seconds. With HNSW search effort
(`efSearch`) set to 8, all five labeled queries and a hybrid-search check
completed. The five-query run had mean source Recall@5 of 0.900 and MRR@5 of
0.800, with individual search times of 9.8–18.5 seconds. These are local
smoke-test observations, not benchmark results; timings and retrieval quality
depend on the machine, model/package versions, and index settings.

Higher search effort is not validated for this full sample. At effort 64, one
full-index search took 72 seconds, and a following query exceeded the native
30-second ZeroMQ timeout in the HNSW backend and crashed FAISS. The Search Lab
and labeled evaluation therefore use effort 8; do not increase the UI maximum
until a higher setting has been safely validated against the full sample.

## Hosted deployment

This app can be deployed as a public Streamlit app. Visitors can inspect and
build the public sample without signing in. Private workspaces require an
OpenID Connect (OIDC) identity provider and a private Amazon S3 bucket.

No public URL is currently configured, and identity-provider, storage, and
hosting credentials are unavailable. The deployment instructions below are a
setup guide, not evidence that a hosted instance is configured or tested.

1. Deploy this repository on Streamlit Community Cloud and set
   `apps/streamlit_demo/app.py` as the app entry point. Use Python 3.12.
2. Register an OIDC client with your identity provider. Add the deployed app's
   exact `/oauth2callback` URL to its allowed redirect URIs.
3. Configure the app's Streamlit secrets. Example shape:

   ```toml
   [auth]
   redirect_uri = "https://YOUR-APP.streamlit.app/oauth2callback"
   cookie_secret = "REPLACE_WITH_A_LONG_RANDOM_SECRET"
   client_id = "YOUR_OIDC_CLIENT_ID"
   client_secret = "YOUR_OIDC_CLIENT_SECRET"
   server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"

   [storage]
   bucket = "YOUR_PRIVATE_BUCKET"
   region = "YOUR_AWS_REGION"
   # Prefer the host's short-lived role credentials when available.
   # For Streamlit Community Cloud, use a dedicated, restricted credential:
   access_key_id = "YOUR_RESTRICTED_ACCESS_KEY"
   secret_access_key = "YOUR_RESTRICTED_SECRET_KEY"

   # Optional. If configured, generated answers send the question and
   # retrieved passages to this external provider after per-request consent.
   [generation]
   api_key = "YOUR_LLM_PROVIDER_KEY"
   model = "gpt-4o-mini"
   ```

   Never commit real secrets. Do not reuse a personal AWS or LLM key.
4. Create the S3 bucket in the configured region. Block all public access,
   enable server-side encryption, and grant the app only the object operations
   required under `leann-evaluator/v1/users/*`. The app derives an opaque,
   separate object prefix from the authenticated OIDC issuer and subject.
5. Set an explicit object-retention/lifecycle policy and decide how bucket
   versioning, backups, and deletion requests are handled. Do not assume that
   deleting a workspace also erases provider backups or historical object
   versions.
6. Before sharing the URL, test with two separate accounts: verify each account
   sees only its own workspace, sign out and back in, replace a workspace, and
   delete it. Confirm deletion behavior in the bucket as well.

### Data handling and limits

- Anonymous visitors can only use the repository's public sample.
- Private uploads require both a successful OIDC login and configured S3
  storage. If either is unavailable, upload controls remain disabled.
- A private workspace stores the original uploaded files and derived LEANN
  index artifacts in S3 with server-side encryption. Passage text is part of
  the derived index. The application also processes index files on its host's
  temporary disk; without session-end cleanup support, temporary files may
  remain until the host or operating system removes them.
- The upload limit is five files, 5 MiB per file, 10 MiB total, 180,000
  extracted text characters, and 300 passages. PDFs are limited to 50 pages.
- Each account has one active workspace. Building from new files replaces that
  account's prior workspace after a confirmation; the delete control removes
  the current manifest, source files, and index objects from the bucket.
- The embedding model runs on the application host after its initial model
  download. No training or fine-tuning occurs.
- Generated answers are disabled unless a server-side LLM key is configured.
  When enabled, the app requires explicit consent before sending a question and
  retrieved passages to the configured provider.

### Important production boundary

This is an evaluator application, not a security or compliance certification.
It uses application-level per-user S3 prefixes; the host's AWS role or
credential can access the whole configured app prefix. It does not provide
per-user IAM credentials, malware scanning, a background-job queue, formal
rate limiting, audit logging, or a managed retention/deletion service. The
single active workspace has no cross-process concurrency control.
Each active recomputation-mode searcher starts and warms an embedding worker
for its index; concurrent workspaces can therefore multiply model memory use
and startup cost. The demo has not been load-tested or given a shared worker
pool.

Use a private bucket and a restricted host identity. Do not upload confidential
or regulated data to a public evaluator deployment. A production multi-tenant
service needs a separate security review, stronger storage-level tenant
isolation, operational monitoring, quotas, and a tested data-retention policy.
