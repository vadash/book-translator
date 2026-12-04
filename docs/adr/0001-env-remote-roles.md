# Remote entries in `.env` back pipeline roles

Each `.env` line is one self-contained remote entry (endpoint, key, model, budgets), and each of the five pipeline roles independently uses either its local Ollama model or an ordered set of those entries, persisted server-side.

**JSONL lines, not dotenv.** The entries carry structured per-entry budgets that `KEY=VALUE` cannot shape, and the user's provider list already exists in this form — converting it would add a translation step on every edit.
**One file: `.env`.** The `.env.local` reader for frontier-vendor keys is deleted; two file configs answering the same question is what produced this confusion.
**Per-role ordered sets with overlap.** A role walks its entries top-down, sticks to the first healthy one, and moves down only when a call fails; the same entry may back several roles. Rejected round-robin: it burns quota on every key instead of keeping one warm.
**Skips are per call, retirements per run.** A 429/5xx/timeout skips to the next entry for that call only; 401/403 retires the entry for the run with a loud log line; an exhausted set fails the run loudly naming the role and entries. (Spec-review state-matrix fix: the mixed and exhausted cases were unnamed.)
**Server-side store wins.** The mapping lives in `translations.db` beside all other server state, edited in Settings, overriding browser `localStorage` with no import of old picks.
**OpenAI type only, shape at startup, reachability lazily.** Unknown entry types and malformed lines fail launch with line numbers; no network probing until first real use.

Considered options: dotenv `KEY=VALUE` per-entry groups — rejected, structure does not fit flat keys. Separate config file beside SQLite — rejected, second state home. Full Ollama bypass when `.env` exists — rejected, per-role mix covers machines that keep some local models.
