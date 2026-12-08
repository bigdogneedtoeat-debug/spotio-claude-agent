from fastapi import FastAPI, Request
import anthropic
import requests
import asyncio
import json
import os
import re
import uuid
from contextlib import asynccontextmanager


@asynccontextmanager
async def lifespan(_app):
    # On every start (deploy, restart, crash recovery) pick the waiting leads back up.
    resume_pending_jobs()
    yield


app = FastAPI(lifespan=lifespan)
client = anthropic.Anthropic()

# ---------------------------------------------------------------------------
# KEEPING THE SERVER RESPONSIVE
# Every call to Claude, Deepgram, Grok and Spotio blocks until the other side
# answers. Run directly on the main loop, one lead being processed froze the
# whole app for a minute or more and Spotio's webhooks sat unanswered. Those
# calls now run on worker threads (asyncio.to_thread) so the main loop is
# always free to accept webhooks.
# ---------------------------------------------------------------------------

# How many leads may be processed at the same moment. Extra leads wait their
# turn (they stay in the saved queue), which keeps bursts from tripping API
# rate limits.
MAX_CONCURRENT_LEADS = int(os.environ.get("MAX_CONCURRENT_LEADS", "3"))
_processing_slots = asyncio.Semaphore(MAX_CONCURRENT_LEADS)

# No outside call may hang forever. A timeout raises, the run counts as failed,
# and the job queue retries it later.
HTTP_TIMEOUT = 60          # Spotio and anything else without its own limit
GROK_TIMEOUT = 180         # Grok runs a live web search
TRANSCRIBE_TIMEOUT = 600   # Deepgram on a long call recording


def _with_default_timeout(fn):
    def wrapper(*args, **kwargs):
        kwargs.setdefault("timeout", HTTP_TIMEOUT)
        return fn(*args, **kwargs)
    return wrapper


http_get = _with_default_timeout(requests.get)
http_post = _with_default_timeout(requests.post)
http_patch = _with_default_timeout(requests.patch)
http_request = _with_default_timeout(requests.request)

DEEPGRAM_API_KEY = os.environ.get("DEEPGRAM_API_KEY")
SPOTIO_CLIENT_ID = os.environ.get("SPOTIO_CLIENT_ID")
SPOTIO_CLIENT_SECRET = os.environ.get("SPOTIO_CLIENT_SECRET")

SPOTIO_BASE = "https://api.spotio2.com"

ALLOWED_TEST_IDS = [x.strip() for x in os.environ.get("ALLOWED_TEST_IDS", "").split(",") if x.strip()]

# How long to wait after a webhook before reading the activity's notes. The call
# center (and the SDRs) often take a while to finish entering notes and the
# recording link, so 5 minutes was too short and activities were being skipped
# as "no recording link". Override with the PROCESS_DELAY_SECONDS env var.
PROCESS_DELAY_SECONDS = int(os.environ.get("PROCESS_DELAY_SECONDS", "3600"))

# Lead sources that get the customer/home lookup ONLY (employer, personality,
# home sale history, age). No transcription, no appointment/address corrections,
# no utility update. These are the lowercased Spotio "Source" values exactly as
# they appear in the webhook trace lines: 'RoofSimple' and 'SEO' (website leads).
RESEARCH_ONLY_SOURCES = ["roofsimple", "seo"]


def is_research_only_source(source_key):
    return source_key in RESEARCH_ONLY_SOURCES


def is_appointment_activity(body):
    """True when a GET /api/v2/activities/{id} body is an appointment/event (not a note)."""
    is_event = str(body.get("type", "")).lower() == "event" or bool(body.get("appointmentId"))
    return is_event and not body.get("isNote")


# Any of these in an activity's notes means the agent has already written its summary.
AI_SUMMARY_MARKERS = ("CALL SUMMARY", "Corrections made:", "Customer information:")
REP_NOTES_HEADER = "Notes entered by rep:"
RECORDINGS_HEADER = "Recordings processed:"


def extract_rep_notes(existing_notes):
    """
    Return the human-typed notes (Katerina, Monica, the call center) that must
    survive the agent's rewrite of the notes field.

    - Never processed: the whole notes field is what a person typed.
    - Processed by this version: whatever sits in the "Notes entered by rep:" section.
    - Processed by an older version (summary, no rep section): nothing left to save.
    """
    text = existing_notes or ""
    if REP_NOTES_HEADER in text:
        section = text.split(REP_NOTES_HEADER, 1)[1]
        return section.split(RECORDINGS_HEADER, 1)[0].strip()
    if any(m in text for m in AI_SUMMARY_MARKERS):
        return ""
    return text.strip()


def _norm_line(line):
    return re.sub(r"\s+", " ", line).strip()


def _strip_model_copy_of_rep_notes(text, rep_notes):
    """
    Remove the model's own copy of the rep's notes from a piece of ITS summary.
    Only acts when the summary clearly contains a wholesale copy (at least half
    of the rep's lines are present), so an ordinary summary line is never lost.
    """
    rep_lines = {_norm_line(l) for l in (rep_notes or "").splitlines() if _norm_line(l)}
    if not rep_lines:
        return text
    lines = text.splitlines()
    copied = sum(1 for l in lines if _norm_line(l) in rep_lines)
    if copied < max(2, len(rep_lines) / 2):
        return text
    return "\n".join(l for l in lines if _norm_line(l) not in rep_lines)


def with_rep_notes(summary, rep_notes):
    """
    Attach the preserved rep notes to the summary the model wrote. Done here in
    code, NOT by the model, so the rep's words are kept verbatim every time and
    appear exactly ONCE.

    The model has been seen to paste its own copy of the rep's notes in three
    places: under its own "Notes entered by rep:" header, loose in the body,
    and after the "Recordings processed:" list (which doubled the notes on the
    Laura Levenstein appointment). All three are removed before ours is added.

    Final layout: summary, then the rep notes, then "Recordings processed:"
    last (the new-recording detection reads everything after that header).
    """
    summary = summary or ""

    # Split off the recordings list. It is only the header plus its link lines;
    # anything the model wrote after the links is dropped.
    recordings = ""
    if RECORDINGS_HEADER in summary:
        summary, after = summary.split(RECORDINGS_HEADER, 1)
        links = []
        for line in after.splitlines():
            if not line.strip():
                continue
            if "http" not in line:
                break
            links.append(line.rstrip())
        recordings = RECORDINGS_HEADER + ("\n" + "\n".join(links) if links else "")

    # Drop a copy the model wrote under its own header.
    if REP_NOTES_HEADER in summary:
        summary = summary.split(REP_NOTES_HEADER, 1)[0]

    # Drop a loose copy in the body, and any divider lines ("---").
    summary = _strip_model_copy_of_rep_notes(summary, rep_notes)
    summary = "\n".join(
        line for line in summary.splitlines()
        if not re.fullmatch(r"\s*[-=*_]{3,}\s*", line)
    )
    summary = re.sub(r"\n{3,}", "\n\n", summary).strip()

    parts = [summary]
    if rep_notes:
        parts.append(f"{REP_NOTES_HEADER}\n{rep_notes}")
    if recordings:
        parts.append(recordings)
    return "\n\n".join(part for part in parts if part)


import time

_spotio_token_cache = {"token": None, "fetched_at": 0}
SPOTIO_TOKEN_TTL_SECONDS = 45 * 60


def get_spotio_token():
    now = time.time()
    if _spotio_token_cache["token"] and (now - _spotio_token_cache["fetched_at"] < SPOTIO_TOKEN_TTL_SECONDS):
        return _spotio_token_cache["token"]
    response = http_post(
        f"{SPOTIO_BASE}/api/users/apitoken",
        headers={"Accept": "text/plain", "Content-Type": "application/merge-patch+json"},
        json={"clientId": SPOTIO_CLIENT_ID, "secret": SPOTIO_CLIENT_SECRET}
    )
    token = response.json()["accessToken"]
    _spotio_token_cache["token"] = token
    _spotio_token_cache["fetched_at"] = now
    return token


def transcribe_audio(url):
    # model=nova-3: current general model (the parameterless default is an older model).
    # smart_format: formats times/numbers as digits ("11:30 AM" instead of "eleven thirty")
    #   and adds punctuation — critical for parsing scheduling negotiations.
    # diarize + utterances: speaker-labeled turns, so the model can tell whether the
    #   customer or the rep said a given time.
    response = http_post(
        "https://api.deepgram.com/v1/listen"
        "?model=nova-3&smart_format=true&punctuate=true&diarize=true&utterances=true",
        headers={"Authorization": f"Token {DEEPGRAM_API_KEY}"},
        json={"url": url},
        timeout=TRANSCRIBE_TIMEOUT
    )
    data = response.json()
    try:
        utterances = data.get("results", {}).get("utterances")
        if utterances:
            transcript = "\n".join(
                f"[Speaker {u.get('speaker', '?')}] {u.get('transcript', '')}"
                for u in utterances
            )
        else:
            transcript = data["results"]["channels"][0]["alternatives"][0]["transcript"]
        # Log the full transcript so appointment/address disputes are auditable later.
        print(f"DEBUG: transcript for {url} ({len(transcript)} chars):\n{transcript}")
        return transcript
    except Exception:
        print(f"DEBUG: transcription FAILED for {url}: {str(data)[:2000]}")
        return f"Transcription failed: {data}"


XAI_API_KEY = os.environ.get("XAI_API_KEY")


def ask_grok(question):
    # A slow or unreachable Grok must not sink the whole run: report the failure
    # to the model and let the rest of the lookup finish.
    try:
        response = http_post(
            "https://api.x.ai/v1/responses",
            headers={
                "Authorization": f"Bearer {XAI_API_KEY}",
                "Content-Type": "application/json"
            },
            json={
                "model": "grok-4.3",
                "input": [{"role": "user", "content": question}],
                "tools": [{"type": "web_search"}]
            },
            timeout=GROK_TIMEOUT
        )
    except Exception as e:
        print(f"DEBUG: Grok call failed before a response: {repr(e)}")
        return f"Grok call failed: {repr(e)}"
    print(f"DEBUG: Grok response status {response.status_code}, body: {response.text[:800]}")

    if response.status_code != 200:
        return f"Grok call failed: {response.status_code} {response.text[:300]}"

    data = response.json()
    if data.get("output_text"):
        return data["output_text"]

    try:
        for item in data.get("output", []):
            if item.get("type") == "message":
                for content_block in item.get("content", []):
                    if content_block.get("type") in ("output_text", "text"):
                        return content_block.get("text", "")
        return f"Grok call succeeded but no text found in response: {str(data)[:500]}"
    except Exception as e:
        return f"Grok call failed to parse: {repr(e)} | raw: {str(data)[:500]}"


def normalize_field_entry(f):
    """
    Normalize a Spotio field entry to the {"id": <int/str>, "values": [..]} shape
    that the PATCH endpoint expects.

    Spotio uses TWO different shapes:
      - Webhook payload / PATCH format: {"id": 9, "values": ["..."], "title": "Phone"}
      - GET /api/leads/{id} format:     {"fieldId": "9", "value": "..."}

    Returns None if no usable field id is present (never send id=None to Spotio —
    that's what wiped the leads).
    """
    if not isinstance(f, dict):
        return None

    fid = f.get("id", f.get("fieldId"))
    if fid is None or str(fid).strip() == "":
        return None

    if "values" in f:
        values = f.get("values") or []
    elif "value" in f:
        v = f.get("value")
        values = [v] if v is not None else []
    else:
        values = []

    return {"id": fid, "values": values}


def update_lead_utility(lead_id, utility_value, webhook_fields=None):
    """
    Update the 'Utility' custom field (id 20) on a Spotio lead WITHOUT wiping
    the customer's name.

    HISTORY OF THIS BUG (do not simplify this function without reading):
    1. The lead's display name lives in hidden system fields 100002 (First Name)
       and 100003 (Last Name). The webhook exposes them; GET /api/leads/{id}
       does NOT return them anywhere in its body (verified via full-body dump —
       no name property exists in the GET response; `contactNames`/`contacts`
       are unrelated linked-contact lists, always empty for these leads).
    2. Patching the key `customFields` (in {"id", "values"} shape) returns 200
       and REPLACES the whole field collection, silently DROPPING the system
       name fields even when they are included in the patch. Every customFields
       patch therefore wipes the lead's name. Verified twice in logs.
    3. The GET returns the field list under the key `fields` in
       {"fieldId": "9", "value": "..."} shape. This function patches using that
       native schema instead — key `fields`, fieldId/value entries, complete
       set including the name fields — on the theory that the write schema
       mirrors the read schema.

    SAFETY: after patching, the function re-GETs the lead and verifies that
    (a) field 20 holds the intended utility value and (b) every field visible
    before the patch is still present after. If the fields-shape patch was
    ignored (utility not set), it reports that loudly and does NOT fall back
    to the name-wiping customFields method — a missing utility value is
    recoverable by a rep; a wiped customer name is worse.
    NOTE: the name itself cannot be verified via the API (GET hides it), so
    confirm it in the Spotio UI after the first run of this version.
    """
    token = get_spotio_token()
    headers = {"Authorization": f"Bearer {token}"}
    patch_headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/merge-patch+json",
        "Accept": "text/plain"
    }

    def to_native(f):
        """Convert any field entry to the GET's native {"fieldId","value"} shape."""
        norm = normalize_field_entry(f)
        if not norm:
            return None
        vals = norm["values"]
        return {"fieldId": str(norm["id"]), "value": vals[0] if vals else ""}

    # --- Build the complete field set in native shape ---
    # Start with the webhook snapshot (the ONLY source that has the name fields)
    native_by_id = {}
    for f in (webhook_fields or []):
        n = to_native(f)
        if n:
            native_by_id[n["fieldId"]] = n

    # Overlay fresher values from a live GET (already in native shape)
    get_resp = http_get(f"{SPOTIO_BASE}/api/leads/{lead_id}", headers=headers)
    print(f"DEBUG: GET /api/leads/{lead_id}: {get_resp.status_code}")
    pre_field_ids = set()
    if get_resp.status_code == 200:
        pre_lead = get_resp.json()
        print(f"DEBUG: FULL lead body before patch: {str(pre_lead)[:2000]}")
        for f in (pre_lead.get("fields") or []):
            n = to_native(f)
            if n:
                native_by_id[n["fieldId"]] = n
                pre_field_ids.add(n["fieldId"])
    else:
        print(f"DEBUG: GET failed; proceeding with webhook snapshot only")

    if not native_by_id:
        return ("ABORTED: no existing field data available (webhook snapshot missing and GET "
                "returned nothing). Utility NOT updated to avoid wiping lead fields.")

    # Set the Utility field (id 20)
    native_by_id["20"] = {"fieldId": "20", "value": utility_value}

    field_list = list(native_by_id.values())
    print(f"DEBUG: native-shape field list for patch: {str(field_list)[:600]}")

    resp = http_patch(
        f"{SPOTIO_BASE}/api/leads/{lead_id}",
        headers=patch_headers,
        json={"fields": field_list}
    )
    print(f"DEBUG: PATCH lead utility (fields-key, native shape) {lead_id} -> '{utility_value}' "
          f"({len(field_list)} fields sent): {resp.status_code} {resp.text[:300]}")

    # --- Verify: did the patch actually take, and did anything get dropped? ---
    verify_notes = []
    verify_resp = http_get(f"{SPOTIO_BASE}/api/leads/{lead_id}", headers=headers)
    if verify_resp.status_code == 200:
        post_lead = verify_resp.json()
        post_fields = {str(f.get("fieldId")): f.get("value") for f in (post_lead.get("fields") or [])}
        print(f"DEBUG: fields after patch: {post_fields}")

        if post_fields.get("20") == utility_value:
            verify_notes.append(f"utility verified set to '{utility_value}'")
        else:
            verify_notes.append(
                f"WARNING: utility NOT updated (field 20 is '{post_fields.get('20')}', expected "
                f"'{utility_value}') — the fields-key patch appears to have been ignored by Spotio. "
                f"Do NOT retry with other methods; report this so the patch schema can be revisited."
            )

        dropped = pre_field_ids - set(post_fields.keys())
        if dropped:
            verify_notes.append(f"WARNING: fields dropped by patch: {sorted(dropped)} — needs attention")
        elif pre_field_ids:
            verify_notes.append("all previously visible fields still present")
    else:
        verify_notes.append(f"could not verify (post-patch GET returned {verify_resp.status_code})")

    verify_notes.append("customer name cannot be verified via API — check the lead in the Spotio UI")
    verdict = "; ".join(verify_notes)
    print(f"DEBUG: post-patch verification: {verdict}")
    return f"Status: {resp.status_code}\nBody: {resp.text[:300]}\nVerification: {verdict}"


def update_spotio_field(record_type, record_id, fields):
    token = get_spotio_token()
    # Activities use the v2 endpoint; leads use the v1 endpoint (v2 leads path 404s).
    if record_type == "activity":
        url = f"{SPOTIO_BASE}/api/v2/activities/{record_id}"
    else:
        url = f"{SPOTIO_BASE}/api/leads/{record_id}"
    patch_headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/merge-patch+json",
        "Accept": "text/plain"
    }
    patch_resp = http_patch(url, headers=patch_headers, json=fields)
    print(f"DEBUG: PATCH {record_type} {record_id} with {fields}: {patch_resp.status_code} {patch_resp.text[:1000]}")
    return f"Status: {patch_resp.status_code}\nBody: {patch_resp.text[:1000]}"


def update_activity_notes(activity_id, notes):
    token = get_spotio_token()
    patch_headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/merge-patch+json",
        "Accept": "text/plain"
    }
    patch_resp = http_patch(
        f"{SPOTIO_BASE}/api/v2/activities/{activity_id}",
        headers=patch_headers,
        json={"notes": notes}
    )
    print(f"DEBUG: PATCH activity {activity_id}: {patch_resp.status_code} {patch_resp.text[:1000]}")
    return f"Status: {patch_resp.status_code}\nBody: {patch_resp.text[:1000]}"


MAX_TOOL_RESULT_CHARS = 6000


def truncate_result(text, limit=MAX_TOOL_RESULT_CHARS):
    text = str(text)
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated, {len(text) - limit} more characters omitted]"


def spotio_api_call(method, path, body=None):
    token = get_spotio_token()
    url = f"{SPOTIO_BASE}{path}"
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    print(f"DEBUG: Spotio API call: {method} {url} body={body}")
    response = http_request(method, url, headers=headers, json=body)
    print(f"DEBUG: Spotio API response: {response.status_code} {response.text[:1000]}")
    return f"Status: {response.status_code}\nBody: {response.text[:2000]}"


tools = [
    {"type": "web_search_20250305", "name": "web_search"},
    {"type": "web_fetch_20250910", "name": "web_fetch"},
    {
        "name": "transcribe_audio",
        "description": "Transcribe a call recording from a direct audio URL (mp3/wav)",
        "input_schema": {
            "type": "object",
            "properties": {"url": {"type": "string"}},
            "required": ["url"]
        }
    },
    {
        "name": "ask_grok",
        "description": (
            "Ask Grok (xAI's LLM, with live web search enabled) a question and get its answer "
            "back as text. When asking about a specific fact about a real person (e.g. their age), "
            "explicitly require Grok to cite a source — unsourced guesses should be reported as "
            "'not found' instead."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"question": {"type": "string"}},
            "required": ["question"]
        }
    },
    {
        "name": "update_lead_utility",
        "description": (
            "Update the Utility field on a Spotio lead. Pass the lead_id and the utility "
            "value exactly as it appears in Spotio's allowed options: "
            "'Dominion', 'NOVEC', 'REC', 'SVEC', 'Potomac Edison WV', "
            "'Potomac Edison MD', 'BG&E', 'PEPCO', or 'Other'. "
            "Only call this if you identified the utility from the call transcript."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "lead_id": {"type": "string"},
                "utility_value": {"type": "string"}
            },
            "required": ["lead_id", "utility_value"]
        }
    },
    {
        "name": "update_spotio_field",
        "description": (
            "Correct a field on a Spotio activity (e.g. the appointment 'date') or a lead "
            "(e.g. 'address'). Only use this when you've found a CLEAR, obvious mistake. "
            "record_type must be 'activity' or 'lead'. fields is an object with just the "
            "field(s) you're correcting."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "record_type": {"type": "string"},
                "record_id": {"type": "string"},
                "fields": {"type": "object"}
            },
            "required": ["record_type", "record_id", "fields"]
        }
    },
    {
        "name": "update_activity_notes",
        "description": (
            "Update the notes field on a Spotio activity. Just pass the activity_id "
            "and your notes text."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "activity_id": {"type": "string"},
                "notes": {"type": "string"}
            },
            "required": ["activity_id", "notes"]
        }
    },
    {
        "name": "spotio_api_call",
        "description": (
            "Make a read-only (GET) request to the Spotio REST API for looking up additional "
            "info if needed. For updating activity notes use update_activity_notes instead."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "method": {"type": "string"},
                "path": {"type": "string"},
                "body": {"type": "object"}
            },
            "required": ["method", "path"]
        }
    }
]


# ---------------------------------------------------------------------------
# DURABLE WAIT QUEUE
# Every webhook event is written to disk the moment it arrives and only removed
# once it has been fully handled. A deploy or restart during the one-hour wait
# used to silently drop every lead that was still waiting; now the next start
# reloads them and waits only the time each one had left.
# The file must live on a Railway VOLUME to survive a deploy. Railway sets
# RAILWAY_VOLUME_MOUNT_PATH automatically when a volume is attached.
# ---------------------------------------------------------------------------
_VOLUME_PATH = os.environ.get("RAILWAY_VOLUME_MOUNT_PATH", "")
JOB_STORE_PATH = os.environ.get("JOB_STORE_PATH") or os.path.join(_VOLUME_PATH or "/tmp", "pending_jobs.json")

# A run that crashes (e.g. the Anthropic API rejecting the call for a low credit
# balance) is retried instead of being lost.
MAX_JOB_ATTEMPTS = 4
RETRY_DELAY_SECONDS = 30 * 60

_pending_jobs = {}
_job_store_warned = False


def _save_jobs():
    global _job_store_warned
    try:
        os.makedirs(os.path.dirname(JOB_STORE_PATH) or ".", exist_ok=True)
        tmp_path = JOB_STORE_PATH + ".tmp"
        with open(tmp_path, "w") as fh:
            json.dump(_pending_jobs, fh)
        os.replace(tmp_path, JOB_STORE_PATH)
    except Exception as e:
        if not _job_store_warned:
            _job_store_warned = True
            print(f"DEBUG: WARNING — cannot write job store {JOB_STORE_PATH}: {repr(e)}. "
                  f"Waiting leads will NOT survive a restart.")


def enqueue_job(single_payload):
    job_id = uuid.uuid4().hex
    _pending_jobs[job_id] = {
        "payload": single_payload,
        "due_at": time.time() + PROCESS_DELAY_SECONDS,
        "attempts": 0,
    }
    _save_jobs()
    asyncio.create_task(run_job(job_id))


async def run_job(job_id):
    finished = False
    try:
        while True:
            job = _pending_jobs.get(job_id)
            if not job:
                return
            remaining = max(0, job["due_at"] - time.time())
            ok = await process_lead_safe(job["payload"], delay_seconds=remaining)
            if ok:
                finished = True
                return
            job["attempts"] += 1
            if job["attempts"] >= MAX_JOB_ATTEMPTS:
                print(f"DEBUG: GIVING UP on job {job_id} after {job['attempts']} failed attempts — needs a manual look.")
                finished = True
                return
            job["due_at"] = time.time() + RETRY_DELAY_SECONDS
            _save_jobs()
            print(f"DEBUG: job {job_id} failed (attempt {job['attempts']} of {MAX_JOB_ATTEMPTS}); "
                  f"retrying in {RETRY_DELAY_SECONDS // 60} minutes.")
    finally:
        # Only forget the job when it actually finished. If the task is being
        # cancelled because the server is shutting down, the job stays on disk
        # so the next start resumes it.
        if finished:
            _pending_jobs.pop(job_id, None)
            _save_jobs()


def resume_pending_jobs():
    if not _VOLUME_PATH and not os.environ.get("JOB_STORE_PATH"):
        print("DEBUG: WARNING — no Railway volume attached (RAILWAY_VOLUME_MOUNT_PATH is not set). "
              f"Waiting leads are saved to {JOB_STORE_PATH}, which is wiped on every deploy. "
              "Attach a volume to this service to make the wait survive deploys.")
    try:
        with open(JOB_STORE_PATH) as fh:
            saved = json.load(fh)
    except FileNotFoundError:
        saved = {}
    except Exception as e:
        print(f"DEBUG: WARNING — could not read job store {JOB_STORE_PATH}: {repr(e)}")
        saved = {}
    if not isinstance(saved, dict):
        saved = {}
    for job_id, job in saved.items():
        if not isinstance(job, dict) or "payload" not in job:
            continue
        job.setdefault("due_at", time.time())
        job.setdefault("attempts", 0)
        _pending_jobs[job_id] = job
        asyncio.create_task(run_job(job_id))
    print(f"DEBUG: startup — resumed {len(_pending_jobs)} waiting job(s) from {JOB_STORE_PATH}")
    _save_jobs()  # also proves the location is writable


@app.post("/webhook")
async def handle_lead(request: Request):
    # Read the payload NOW (request object can't be used after we return),
    # then acknowledge immediately and process in the background.
    try:
        payload = await request.json()
    except Exception as e:
        print(f"DEBUG: Could not parse webhook payload: {repr(e)}")
        return {"status": "bad payload"}

    # Spotio can deliver SEVERAL events in one POST (e.g. the lead-created entry
    # and the consult created by the same API call). Every event gets its own
    # task. Reading only events[0] silently dropped the rest — that is how
    # consults were being missed at intake.
    events = payload.get("payload") if isinstance(payload, dict) else None
    if not isinstance(events, list):
        events = []
    events = [e for e in events if isinstance(e, dict)]

    # Receipt line, BEFORE any gate: how many events arrived and which ones.
    # If an activity is missing from these lines, Spotio never sent it.
    summary = ", ".join(
        f"{e.get('type', '?')}:{(e.get('data') or {}).get('id', '?')}"
        for e in events
    )
    print(f"DEBUG: webhook POST received with {len(events)} event(s): [{summary}]")

    for event in events:
        # Same payload shape as before, but carrying exactly one event, so the
        # rest of the pipeline (which reads events[0]) is unchanged.
        single = {**payload, "payload": [event]}
        enqueue_job(single)
    return {"status": "accepted"}


# Track activities currently being processed to dedupe rapid duplicate deliveries
_in_flight_activities = set()

# How many activity IDs above a no-recording entry to check for the lead's
# consult. Observed gap between the lead-created entry and its consult on API
# intakes is 2 to 7.
CONSULT_PROBE_WINDOW = 30


def is_retracted(title, notes):
    """True when LightSkye has retracted the appointment (title or notes lead with RETRACTED)."""
    return (str(title or "").strip().upper().startswith("RETRACTED")
            or str(notes or "").strip().upper().startswith("RETRACTED"))


def find_sibling_consult(activity_id, lead_id):
    """
    Given an activity with no recording link (typically Spotio's automatic
    lead-created entry), find the consult created alongside it for the SAME lead.

    Activity IDs are sequential and the consult is created right after the
    entry, so this checks the next CONSULT_PROBE_WINDOW IDs using the same
    GET /api/v2/activities/{id} call the pipeline already relies on, and returns
    the first one that belongs to this lead and is an appointment/event.
    Returns (consult_id, consult_body) or (None, None).
    """
    try:
        base_id = int(activity_id)
    except (TypeError, ValueError):
        return None, None
    if not lead_id:
        return None, None

    headers = {"Authorization": f"Bearer {get_spotio_token()}"}
    for candidate in range(base_id + 1, base_id + 1 + CONSULT_PROBE_WINDOW):
        try:
            r = http_get(f"{SPOTIO_BASE}/api/v2/activities/{candidate}", headers=headers, timeout=15)
        except Exception as e:
            print(f"DEBUG: consult lookup GET {candidate} failed: {repr(e)}")
            continue
        if r.status_code != 200:
            continue  # belongs to another account, deleted, or does not exist
        try:
            body = r.json()
        except Exception:
            continue
        if not isinstance(body, dict):
            continue
        if str(body.get("dataObjectId", "")) != str(lead_id):
            continue
        if not is_appointment_activity(body):
            continue
        return str(candidate), body
    return None, None


async def process_lead_safe(payload, skip_delay=False, allow_fallback=True, delay_seconds=None,
                            in_slot=False):
    """
    Returns True when the event was handled (or deliberately skipped), False when it crashed.
    in_slot=True means the caller already holds a processing slot (the consult
    fallback), so this run must not take a second one.
    """
    activity_id = ""
    slot = {"held": False}
    try:
        events = payload.get("payload", [])
        data = events[0].get("data", {}) if events else {}
        activity_id = str(data.get("id", "") or data.get("objectId", ""))

        if activity_id and activity_id in _in_flight_activities:
            print(f"DEBUG: SKIPPING — activity {activity_id} is already being processed (duplicate delivery).")
            activity_id = ""  # not ours: do not release the other run's in-flight slot
            return True

        if activity_id:
            _in_flight_activities.add(activity_id)

        await process_lead(payload, skip_delay=skip_delay, allow_fallback=allow_fallback,
                           delay_seconds=delay_seconds, slot=None if in_slot else slot)
        return True
    except Exception as e:
        import traceback
        print(f"DEBUG: UNHANDLED EXCEPTION: {repr(e)}")
        print(traceback.format_exc())
        return False
    finally:
        if slot["held"]:
            _processing_slots.release()
        if activity_id:
            _in_flight_activities.discard(activity_id)


async def process_lead(payload, skip_delay=False, allow_fallback=True, delay_seconds=None, slot=None):
    events = payload.get("payload", [])
    data = events[0].get("data", {}) if events else {}
    data_object = data.get("dataObject", {})

    fields = data_object.get("fields", [])
    field_map = {f.get("title", ""): (f.get("values") or [""])[0] for f in fields}
    first_name = field_map.get("First Name", "")
    last_name = field_map.get("Last Name", "")

    # Snapshot of the lead's full field list from the webhook, in the exact
    # {"id": ..., "values": [...]} shape the PATCH endpoint expects. This is the
    # ONLY place First Name (100002) / Last Name (100003) are available — the
    # GET /api/leads endpoint does not return them. Passed into
    # update_lead_utility so names survive the customFields replacement.
    webhook_field_snapshot = fields

    address = data_object.get("address", {}).get("fullAddress", "")
    notes = data.get("notes", "")
    activity_id = data.get("id", "") or data.get("objectId", "")
    lead_id = data_object.get("objectId", "")
    appointment_date = data.get("date", "")
    source = field_map.get("Source", "")
    assigned_email = data_object.get("assignedUserEmail", "")
    event_type = events[0].get("type", "") if events else ""
    activity_owner = (data.get("owner") or {}).get("userEmail", "")

    # One trace line per webhook, BEFORE any gate runs, carrying every field the
    # gates look at. If an activity never shows up here, Spotio never sent it.
    print(f"DEBUG: webhook {event_type} activity_id={activity_id} customer='{first_name} {last_name}' "
          f"source='{source}' lead_assigned='{assigned_email}' activity_owner='{activity_owner}' "
          f"lead_id={lead_id} appt={appointment_date}")

    # Use the webhook event's actual fired timestamp as the creation date reference,
    # NOT data.get("date") which is the appointment date, not when the activity was created.
    #
    # CRITICAL: convert to Eastern time BEFORE taking the calendar date. The webhook
    # timestamp is UTC; any call made after 8 PM EDT / 7 PM EST lands on the NEXT UTC
    # day. Using the UTC date as the reference for resolving day names ("Monday at
    # 5 PM") shifts the whole calendar by one day for evening calls. Day-of-week is
    # also computed here in Python — the model must never assign day names itself.
    from datetime import datetime
    from zoneinfo import ZoneInfo

    ET = ZoneInfo("America/New_York")

    def to_eastern(iso_str):
        """Parse an ISO-8601 UTC timestamp and return it in Eastern time, or None."""
        if not iso_str:
            return None
        try:
            return datetime.fromisoformat(iso_str.replace("Z", "+00:00")).astimezone(ET)
        except (ValueError, TypeError):
            return None

    raw_event_date = events[0].get("date", data.get("date", ""))
    created_et = to_eastern(raw_event_date)
    if created_et:
        activity_created_date = created_et.strftime("%Y-%m-%d")
        activity_created_day = created_et.strftime("%A")
    else:
        activity_created_date = raw_event_date[:10]
        activity_created_day = "UNKNOWN — verify via web_search"

    if ALLOWED_TEST_IDS and activity_id not in ALLOWED_TEST_IDS and lead_id not in ALLOWED_TEST_IDS:
        print(f"DEBUG: SKIPPING — not in test allowlist. activity_id={activity_id} ({first_name} {last_name})")
        return {"status": "skipped (not in test allowlist)"}

    ALLOWED_SOURCES = ["growthify", "treasured leads", "lightskye"]
    source_key = source.strip().lower()
    # Roofsimple / website leads: customer + home lookup only (no call recording).
    research_only = source_key not in ALLOWED_SOURCES and is_research_only_source(source_key)
    if source_key not in ALLOWED_SOURCES and not research_only:
        print(f"DEBUG: SKIPPING — lead source is '{source}', not in allowed sources. activity_id={activity_id} ({first_name} {last_name})")
        return {"status": f"skipped (source is '{source}', not in allowed sources)"}

    # Sources that must be assigned to a specific Spotio user to be processed.
    # Keyed by lowercased source name -> list of allowed assignedUserEmail values.
    # Sources not listed here (e.g. Treasured Leads) have no assignee restriction.
    SOURCE_ASSIGNEE_GATE = {
        "growthify": ["info@growthifylabs.com"],
        "lightskye": ["zyiadhaiba@lightskye.com"],
    }
    allowed_assignees = SOURCE_ASSIGNEE_GATE.get(source_key)
    if allowed_assignees and assigned_email.strip().lower() not in [e.lower() for e in allowed_assignees]:
        print(f"DEBUG: SKIPPING — {source} lead for '{first_name} {last_name}' assigned to '{assigned_email}', "
              f"not an allowed {source} user (allowed: {allowed_assignees}). activity_id={activity_id}")
        return {"status": f"skipped ({source} lead not assigned to allowed user, assigned to '{assigned_email}')"}

    # Skip leads created before the cutoff date — avoids processing stale/old leads
    # whose activities get touched by rep edits or bulk updates.
    LEAD_CUTOFF_DATE = "2026-07-01"
    lead_created_at = data_object.get("createdAt", "")[:10]
    if lead_created_at and lead_created_at < LEAD_CUTOFF_DATE:
        print(f"DEBUG: SKIPPING — lead created {lead_created_at}, before cutoff {LEAD_CUTOFF_DATE}. activity_id={activity_id} ({first_name} {last_name})")
        return {"status": f"skipped (lead created {lead_created_at}, before cutoff)"}

    # A retracted appointment must never be processed: the agent would overwrite
    # LightSkye's retraction notice with a normal call summary.
    if is_retracted(data.get("title"), notes):
        print(f"DEBUG: SKIPPING — appointment retracted by LightSkye. activity_id={activity_id} ({first_name} {last_name})")
        return {"status": "skipped (retracted)"}

    # Roofsimple / website leads only get the lookup on the appointment itself.
    # The webhook already says what kind of activity this is, so notes, call
    # logs and lead-created entries are dropped now instead of after the wait.
    webhook_type = str(data.get("type", "")).strip().lower()
    if research_only and webhook_type and webhook_type != "event":
        print(f"DEBUG: SKIPPING — {source} activity {activity_id} ({first_name} {last_name}) is a '{webhook_type}', not an appointment.")
        return {"status": "skipped (research-only source, not an appointment)"}

    if skip_delay:
        print(f"DEBUG: Processing activity {activity_id} ({first_name} {last_name}) without delay (consult fallback)...")
    else:
        # delay_seconds is the time this job has LEFT (less than the full delay
        # when it is being resumed after a restart or retried after a failure).
        wait_seconds = PROCESS_DELAY_SECONDS if delay_seconds is None else delay_seconds
        print(f"DEBUG: Waiting {wait_seconds / 60:.0f} minutes before processing activity {activity_id} ({first_name} {last_name})...")
        await asyncio.sleep(wait_seconds)

    # The wait is over: take a processing slot before doing any real work.
    # process_lead_safe releases it when this run ends, however it ends.
    if slot is not None:
        if _processing_slots.locked():
            print(f"DEBUG: activity {activity_id} ({first_name} {last_name}) is queued — "
                  f"{MAX_CONCURRENT_LEADS} leads are already being processed.")
        await _processing_slots.acquire()
        slot["held"] = True

    token = await asyncio.to_thread(get_spotio_token)
    refreshed = await asyncio.to_thread(
        http_get,
        f"{SPOTIO_BASE}/api/v2/activities/{activity_id}",
        headers={"Authorization": f"Bearer {token}"}
    )
    if refreshed.status_code != 200:
        print(f"DEBUG: Could not fetch activity {activity_id} after delay: {refreshed.status_code}")
        return {"status": f"error fetching activity after delay: {refreshed.status_code}"}

    refreshed_body = refreshed.json()
    refreshed_notes = refreshed_body.get("notes") or ""

    # Re-check after the delay: the retraction may have landed during the wait,
    # and an earlier run may have overwritten the notes while the title still
    # says RETRACTED.
    if is_retracted(refreshed_body.get("title"), refreshed_notes):
        print(f"DEBUG: SKIPPING — appointment retracted by LightSkye. activity_id={activity_id} ({first_name} {last_name})")
        return {"status": "skipped (retracted)"}

    # Use the CURRENT appointment date from the re-fetch, not the webhook snapshot.
    # A rep may have edited the time during the delay; comparing the call
    # against a stale value would produce a false mismatch (or mask a real one).
    refreshed_date = refreshed_body.get("date", "")
    if refreshed_date:
        if refreshed_date != appointment_date:
            print(f"DEBUG: appointment date changed during delay: webhook={appointment_date} -> refreshed={refreshed_date}")
        appointment_date = refreshed_date

    # Server-computed Eastern rendering of the on-file appointment, including
    # day-of-week. This is injected into the prompt as an authoritative fact so
    # the model never does UTC->ET conversion or calendar math itself.
    appt_et = to_eastern(appointment_date)
    if appt_et:
        appointment_local = appt_et.strftime("%A, %B %d, %Y at %I:%M %p").replace(" 0", " ") + " Eastern"
    else:
        appointment_local = "could not parse — convert from UTC yourself and verify day-of-week via web_search"
    print(f"DEBUG: appointment on file: {appointment_date} = {appointment_local}; activity created {activity_created_date} ({activity_created_day} ET)")

    import re
    def extract_links(text):
        return set(re.findall(r'https?://[^\s\'"<>)]+', text))

    all_links = extract_links(refreshed_notes)
    drive_links = {l for l in all_links if "drive.google.com" in l}

    already_processed = any(m in refreshed_notes for m in AI_SUMMARY_MARKERS)

    # What a person typed into the notes. Captured BEFORE the agent rewrites the
    # field and re-attached server-side on every notes update (see with_rep_notes).
    rep_notes = extract_rep_notes(refreshed_notes)

    is_confirmation_rerun = False
    new_links = set()

    async def hand_off_to_consult():
        """
        CONSULT FALLBACK. On API intakes Spotio always sends the lead-created
        entry but does not reliably send the consult's own event. So when the
        entry we were handed is not the one to process, go find this lead's
        consult and process that instead. The in-flight set and the "already
        processed" check stop double runs when the consult's own event did
        arrive. Returns a status dict if it handed off, otherwise None.
        """
        if not allow_fallback:
            return None
        consult_id, consult_body = await asyncio.to_thread(find_sibling_consult, activity_id, lead_id)
        if not consult_id:
            print(f"DEBUG: consult fallback — no consult found for lead {lead_id} in the "
                  f"{CONSULT_PROBE_WINDOW} activity IDs after {activity_id} ({first_name} {last_name})")
            return None
        print(f"DEBUG: consult fallback — switching from activity {activity_id} "
              f"to consult {consult_id} for {first_name} {last_name}")
        import copy
        consult_payload = copy.deepcopy(payload)
        consult_data = consult_payload["payload"][0]["data"]
        consult_data["id"] = int(consult_id)
        consult_data["objectId"] = consult_id
        consult_data["title"] = consult_body.get("title", "")
        consult_data["notes"] = consult_body.get("notes") or ""
        if consult_body.get("date"):
            consult_data["date"] = consult_body["date"]
        # allow_fallback=False: never chain from one fallback into another.
        await process_lead_safe(consult_payload, skip_delay=True, allow_fallback=False, in_slot=True)
        return {"status": f"handed off to consult {consult_id}"}

    if research_only:
        # Roofsimple / website leads: no recording needed. Run the lookup once,
        # on the appointment activity only, so it is not repeated on every note
        # or lead-created entry for the same lead.
        if already_processed:
            print(f"DEBUG: SKIPPING — activity {activity_id} ({first_name} {last_name}) already has the customer lookup.")
            return {"status": "skipped (already processed)"}
        if not is_appointment_activity(refreshed_body):
            print(f"DEBUG: SKIPPING — {source} activity {activity_id} ({first_name} {last_name}) is not an appointment.")
            return {"status": "skipped (research-only source, not an appointment)"}
        print(f"DEBUG: RESEARCH ONLY — {source} lead, running customer/home lookup on activity {activity_id} ({first_name} {last_name})")
    elif already_processed:
        # Find which links are listed in the "Recordings processed:" section of our summary.
        processed_section = ""
        if RECORDINGS_HEADER in refreshed_notes:
            processed_section = refreshed_notes.split(RECORDINGS_HEADER)[1]
        processed_links = extract_links(processed_section)

        new_links = drive_links - processed_links
        if not new_links:
            print(f"DEBUG: SKIPPING — activity {activity_id} ({first_name} {last_name}) already processed, no new recordings.")
            return {"status": "skipped (already processed, no new recordings)"}

        is_confirmation_rerun = True
        print(f"DEBUG: RERUN — {len(new_links)} new recording(s) found on already-processed activity {activity_id}: {new_links}")
    else:
        if not drive_links and "http" not in refreshed_notes:
            print(f"DEBUG: SKIPPING — no recording link in notes after delay. activity_id={activity_id} ({first_name} {last_name})")
            handed_off = await hand_off_to_consult()
            return handed_off or {"status": "skipped (no recording link in notes)"}

    notes = refreshed_notes
    print(f"DEBUG: Notes after delay: {notes[:200]}")

    if research_only:
        prompt = f"""A Spotio appointment was created/updated for a {source} lead. There is no call
recording to review for this lead source.

Customer Name: {first_name} {last_name}
Address on file: {address}
Appointment on file: {appointment_local}
Notes entered by the rep (context only, e.g. to help identify the right person): {rep_notes or "(none)"}
Activity ID: {activity_id}
Related Lead ID: {lead_id}

Your job (LIMITED SCOPE — customer and home lookup only). Do NOT transcribe anything, and
do NOT change the appointment, the address, the utility, or any other Spotio field.

1. RESEARCH THE CUSTOMER'S EMPLOYER AND PERSONALITY
   Use web_search to try to match this customer's name (and location, to disambiguate) to a
   Facebook or LinkedIn profile, to determine who they work for / what company.
   If a profile is found, use web_fetch to open it and scan its content (posts, bio, about
   section, job history, interests). Write a two-sentence personality/life summary based on
   what you find — e.g. their lifestyle, interests, family situation, career, or community
   involvement. Keep it factual and observational, not evaluative.
   If the profile is blocked or inaccessible (login wall, bot block), note that access was
   blocked and skip the personality summary. If no profile is found at all, note "not found."

2. RESEARCH THE HOME SALE HISTORY
   Use web_search to find out when this home was last sold and for how much (e.g. via Zillow,
   Redfin, or county property records). Note what you find (or nothing reliable was found).

3. ASK GROK FOR THE CUSTOMER'S AGE
   Use ask_grok, giving it the customer's name and location, and ask it to find the customer's
   current age. Require it to cite a source for any age/birth year — no guessing. If it can't
   find a sourced answer, note "no verifiable age found."

4. WRITE A CLEAN, STRUCTURED SUMMARY using EXACTLY this format and structure:

Customer information:
- Employment: [One short phrase, or "Not found"]
- Personality profile: [Two sentences from social media scan, or "Profile blocked" or "Not found"]
- Age estimate: [Either "Unverified" if Grok found nothing, or the estimate with source in parentheses]
- Social media presence: [e.g. "None found" or "LinkedIn: [profile name/title]"]
- Home sale history: [Key property facts in one sentence, then sale price/date if found. 2-3 sentences max.]

   STRICT FORMATTING RULES:
   - Plain text only. No emojis, no arrows, no decorative symbols.
   - No divider lines (no "====", "----", "***") and no banner headers.
   - Every bullet starts with a simple dash and a space.
   - Keep answers short. No source citations, no methodology, no "I searched..." language.
   - If something was not found, just say "Not found" or "Unverified."
   - Do NOT copy the rep's notes into your summary and do NOT write a "Notes entered by rep:"
     section. The rep's original notes are re-attached below your summary automatically.

5. Update the ACTIVITY's notes field (NOT the lead) with this summary, using
   update_activity_notes with activity_id={activity_id}.

6. Confirm the update succeeded by checking the response status code is 200.
"""
    elif is_confirmation_rerun:
        prompt = f"""A confirmation/follow-up call was added to a Spotio activity that was already processed.

Customer Name: {first_name} {last_name}
Address on file: {address}
Appointment date/time on file: {appointment_date} — in local terms this is {appointment_local}. This conversion (including the day of the week) was computed programmatically and is authoritative; do NOT re-derive it.
Activity created date: {activity_created_date} ({activity_created_day}, Eastern Time) — this is when the webhook fired, already converted to Eastern. The day of the week was computed programmatically and is authoritative.
Current activity notes (contains the previous AI summary): {notes}
NEW recording link(s) to process: {', '.join(new_links)}
Activity ID: {activity_id}
Related Lead ID: {lead_id}

Your job (LIMITED SCOPE — this is a follow-up call check, not a full workup):

1. TRANSCRIBE ONLY THE NEW RECORDING(S) listed above. Use web_fetch to resolve the Google
   Drive link to a direct download URL, then transcribe_audio.

2. CHECK FOR APPOINTMENT OR ADDRESS CHANGES in the new call.
   - Compare against the appointment date/time and address on file above.
   - CRITICAL TIMEZONE RULE: Spotio stores all dates in UTC. All appointments are Eastern
     Time (ET). During EDT (Mar-Nov): ET = UTC-4. During EST (Nov-Mar): ET = UTC-5. ALWAYS
     convert the time said on the call (Eastern) to UTC before comparing.
     MATCH example: call says "10 AM", Spotio shows 14:00 UTC (EDT) — these MATCH (both
     10 AM ET). Do NOT correct.
     MISMATCH example: call agrees on "11:30 AM", Spotio shows 16:00 UTC (EDT) = 12:00 PM
     ET — these DIFFER by 30 minutes. CORRECT Spotio to 15:30:00 UTC. Half-hour and
     quarter-hour differences are real mistakes, not rounding — never treat a 15- or
     30-minute discrepancy as "close enough".
   - GROUNDING REQUIREMENT: before declaring the appointment time a match OR a mismatch,
     quote verbatim (in your reasoning) the exact sentence(s) from the transcript where the
     time is agreed, and identify the FINAL agreed time. If the call is a negotiation
     ("could we do X instead of Y?"), the final agreed time is what counts, not the first
     time mentioned. If no sentence in the transcript states the time, say so explicitly —
     do not claim the recording "confirmed" the on-file value.
   - CRITICAL DAY-OF-WEEK RULE: Never rely on your own mental calculation of what day of the
     week a date falls on. The day-of-week facts provided above (for the created date and the
     on-file appointment) are computed programmatically and are AUTHORITATIVE — trust them
     over any assumption or search result. If the call mentions a day name (e.g. "this
     Friday"), use web_search to confirm which calendar date it maps to, counting forward
     from the created date {activity_created_date} ({activity_created_day}).
     NOTE: the created date is when the recording was uploaded, which can be a day AFTER
     the call itself — do not assume the call happened on the created date, and never infer
     a date's day-of-week from what day you believe the call took place.
   - DAY-NAME SANITY CHECK (required before ANY date change): the on-file appointment's
     day-of-week is stated above. If the day name agreed on the call (e.g. "Monday at
     5 PM") MATCHES the on-file appointment's day-of-week, the appointment is CORRECT —
     do NOT move it. Only change the date if the agreed day name genuinely differs from
     the on-file day-of-week, and state both in your reasoning.
   - If the appointment genuinely changed, update it with update_spotio_field
     (record_type="activity", record_id={activity_id}, fields={{"date": "..."}}).
   - If the address genuinely changed, update it with update_spotio_field
     (record_type="lead", record_id={lead_id}).

3. UPDATE THE NOTES using update_activity_notes with activity_id={activity_id}:
   - Keep the existing summary largely intact.
   - Update the "Corrections made:" line if you made a change (plain language dates only).
   - Add a short "Confirmation call:" line under Call details noting the outcome (e.g.
     "Confirmed for July 20th at 6:30 PM" or "Rescheduled to July 22nd at 5:00 PM").
   - Update the "Recordings processed:" section at the bottom to include ALL recording
     links (previous ones plus the new one(s)).
   - Same formatting rules as before: plain text, no emojis, no dividers, no ISO dates.
   - Leave the "Notes entered by rep:" section alone. It is re-attached automatically,
     word for word, so do not edit, summarize, or remove it.

4. Confirm the update succeeded (status 200). Do NOT redo employer research, home sale
   history, Grok age lookup, or personality profile — those are already done.
"""
    else:
        prompt = f"""A Spotio activity was created/updated:

Customer Name: {first_name} {last_name}
Address on file: {address}
Appointment date/time on file: {appointment_date} — in local terms this is {appointment_local}. This conversion (including the day of the week) was computed programmatically and is authoritative; do NOT re-derive it.
Activity created date: {activity_created_date} ({activity_created_day}, Eastern Time) — this is when the webhook fired, already converted to Eastern. The day of the week was computed programmatically and is authoritative.
Activity notes (may contain a link): {notes}
Activity ID: {activity_id}
Related Lead ID: {lead_id}

Your job:

1. TRANSCRIBE THE CALL
   If the activity notes contain a link, fetch it (web_fetch). If it points to an audio file
   (e.g. a Google Drive share link), figure out the direct download URL and use transcribe_audio
   to get the call transcript.

2. CHECK FOR MISTAKES
   Compare what's said in the call transcript against the address and appointment date/time
   on file above.
   - If the call clearly states a DIFFERENT address than what's on file, and it's an obvious,
     unambiguous mistake (not just you guessing), correct it using update_spotio_field with
     record_type="lead", record_id={lead_id}, fields={{"address": {{"fullAddress": "..."}}}}.
   - If the call clearly states a DIFFERENT appointment date/time than what's on file, and it's
     an obvious, unambiguous mistake, correct it using update_spotio_field with
     record_type="activity", record_id={activity_id}, fields={{"date": "..."}} (use ISO 8601
     format matching the original, e.g. 2026-06-25T14:00:00+00:00).

     CRITICAL TIMEZONE RULE: Spotio stores all dates in UTC. All appointments in this
     territory are Eastern Time (ET). During EDT (Mar-Nov): ET = UTC-4, so 10:00 AM ET =
     14:00 UTC. During EST (Nov-Mar): ET = UTC-5, so 10:00 AM ET = 15:00 UTC. ALWAYS
     convert what the customer/rep says on the call (Eastern) to UTC before comparing to
     the Spotio value. Only correct if the Eastern times genuinely differ after converting
     both to the same timezone.
     MATCH example: call says "10 AM", Spotio shows 14:00 UTC (EDT) — these MATCH (both
     are 10 AM ET). Do NOT correct this.
     MISMATCH example: call agrees on "11:30 AM", Spotio shows 16:00 UTC (EDT) = 12:00 PM
     ET — these DIFFER by 30 minutes. CORRECT Spotio to 15:30:00 UTC. Half-hour and
     quarter-hour differences are real mistakes, not rounding — never treat a 15- or
     30-minute discrepancy as "close enough".

     GROUNDING REQUIREMENT: before declaring the appointment time a match OR a mismatch,
     quote verbatim (in your reasoning) the exact sentence(s) from the transcript where
     the time is agreed, and identify the FINAL agreed time. If multiple times are
     discussed ("could we do eleven thirty instead of twelve?"), the final agreed time is
     what counts, not the first time mentioned. If more than one recording exists, the
     latest call wins. If no sentence in the transcript states a time, say so explicitly
     in the notes — do not claim the recording "confirmed" the on-file value.

     CRITICAL DAY-OF-WEEK RULE: Never rely on your own mental calculation of what day of
     the week a specific date falls on — this is error-prone. The day-of-week facts
     provided above (for the created date and the on-file appointment) are computed
     programmatically and are AUTHORITATIVE — trust them over any assumption or search
     result. If the call mentions a day name (e.g. "this Friday", "next Monday"), you MUST
     use web_search to confirm exactly which calendar date that corresponds to, counting
     forward from the created date {activity_created_date} ({activity_created_day}). Only
     after confirming the exact date should you compare it to the Spotio value and decide
     if a correction is needed.
     NOTE: the created date is when the recording was uploaded, which can be a day AFTER
     the call itself — do not assume the call happened on the created date, and never
     infer a date's day-of-week from what day you believe the call took place.

     DAY-NAME SANITY CHECK (required before ANY date change): the on-file appointment's
     day-of-week is stated above. If the day name agreed on the call (e.g. "Monday at
     5 PM") MATCHES the on-file appointment's day-of-week, the appointment is CORRECT —
     do NOT move it. Only change the date if the agreed day name genuinely differs from
     the on-file day-of-week, and your correction note must state both the old and new
     dates WITH their day names.

   - Only make a correction if you're confident it's a real mistake. If you make any
     correction, note exactly what was changed in the notes in plain human-readable format
     (e.g. "July 10th at 5:00 PM"), never ISO format.

3. EXTRACT THESE SPECIFIC DETAILS FROM THE CALL (answer briefly, simply):
   - Was solar mentioned? If so, how many times?
   - Is the customer expecting someone to come in person?
   - Does the customer plan to be home?
   - Are they expecting a call beforehand?
   - What does the customer think their average electric bill is?
   - What is the customer's electric utility provider? Match it to the closest option from
     this list: Dominion, NOVEC, REC, SVEC, Potomac Edison WV, Potomac Edison MD, BG&E,
     PEPCO, Other. If the utility is mentioned but doesn't clearly match any option, use
     "Other". If it's not mentioned at all, leave it blank.

3b. UPDATE THE UTILITY FIELD
   If you identified the utility in step 3, call update_lead_utility with
   lead_id={lead_id} and the matched utility value. Only skip this if the utility
   was not mentioned at all in the call.

4. RESEARCH THE CUSTOMER'S EMPLOYER AND PERSONALITY
   Use web_search to try to match this customer's name (and location, to disambiguate) to a
   Facebook or LinkedIn profile, to determine who they work for / what company.
   If a profile is found, use web_fetch to open it and scan its content (posts, bio, about
   section, job history, interests). Write a two-sentence personality/life summary based on
   what you find — e.g. their lifestyle, interests, family situation, career, or community
   involvement. Keep it factual and observational, not evaluative.
   If the profile is blocked or inaccessible (login wall, bot block), note that access was
   blocked and skip the personality summary. If no profile is found at all, note "not found."

5. RESEARCH THE HOME SALE HISTORY
   Use web_search to find out when this home was last sold and for how much (e.g. via Zillow,
   Redfin, or county property records). Note what you find (or nothing reliable was found).

6. ASK GROK FOR THE CUSTOMER'S AGE
   Use ask_grok, giving it the customer's name and location, and ask it to find the customer's
   current age. Require it to cite a source for any age/birth year — no guessing. If it can't
   find a sourced answer, note "no verifiable age found."

7. WRITE A CLEAN, STRUCTURED SUMMARY using EXACTLY this format and structure:

Corrections made:
- [One short sentence: either "No corrections were necessary." followed by one sentence stating the exact appointment date/time you heard agreed on the call (plain language) and confirming it matches what's on file, OR describe what was changed in plain language. If the call never states a time, write "Appointment time not stated on the call — could not verify." instead of claiming it was confirmed.]

Call details:
- Solar mentioned: [Yes/No and count, very brief]
- In person visit expected: [Yes/No]
- Does the customer plan to be home: [Answer, include relevant detail if they won't be home e.g. who will be there instead]
- Confirmation call expected: [Yes/No]
- Average electric bill: [Dollar amount or range only, no extra explanation]
- Utility: [Matched option from allowed list, or "Not mentioned"]

Customer information:
- Employment: [One short phrase, or "Not found"]
- Personality profile: [Two sentences from social media scan, or "Profile blocked" or "Not found"]
- Age estimate: [Either "Unverified" if Grok found nothing, or the estimate with source in parentheses]
- Social media presence: [e.g. "None found" or "LinkedIn: [profile name/title]"]
- Home sale history: [Key property facts in one sentence, then sale price/date if found. 2-3 sentences max.]

Recordings processed:
- [List every recording link you transcribed, one full URL per line. This section is REQUIRED — it is used to detect new recordings added later.]

   STRICT FORMATTING RULES:
   - Plain text only. No emojis, no arrows, no decorative symbols.
   - No divider lines (no "====", "----", "***") and no banner headers.
   - Every bullet starts with a simple dash and a space.
   - Dates/times in plain language only (e.g. "July 6th at 5:00 PM"), never ISO format.
   - Keep answers short. No source citations, no methodology, no "I searched..." language.
   - If something was not found, just say "Not found" or "Unverified."
   - Do NOT write a "Notes entered by rep:" section. Whatever the rep or call center typed
     in the original notes is re-attached to your summary automatically, word for word.

8. Update the ACTIVITY's notes field (NOT the lead) with this summary, using
   update_activity_notes with activity_id={activity_id}.

9. Confirm the update succeeded by checking the response status code is 200.
"""

    print(f"DEBUG: raw payload: {payload}")
    print(f"DEBUG: prompt sent to Claude: {prompt}")

    # Research-only runs get the lookup tools and the notes writer, nothing that
    # can change an appointment, address, or lead field.
    if research_only:
        research_tool_names = {"web_search", "web_fetch", "ask_grok", "update_activity_notes"}
        active_tools = [t for t in tools if t.get("name") in research_tool_names]
    else:
        active_tools = tools

    messages = [{"role": "user", "content": prompt}]
    response = await asyncio.to_thread(
        client.messages.create,
        model="claude-sonnet-4-6", max_tokens=4096, tools=active_tools, messages=messages
    )
    print(f"DEBUG: Claude stop_reason: {response.stop_reason}")
    for block in response.content:
        if block.type == "text":
            print(f"DEBUG: Claude said: {block.text}")

    loop_count = 0
    while response.stop_reason == "tool_use" and loop_count < 15:
        loop_count += 1
        tool_use_blocks = [b for b in response.content if b.type == "tool_use"]

        tool_results = []
        for tool_use in tool_use_blocks:
            print(f"DEBUG: Claude called tool: {tool_use.name} with input: {tool_use.input}")

            if tool_use.name == "transcribe_audio":
                result = await asyncio.to_thread(transcribe_audio, tool_use.input["url"])
                result_limit = None
            elif tool_use.name == "update_lead_utility":
                # webhook_field_snapshot is injected server-side (not passed by the
                # model) — it carries the First/Last Name fields that the GET
                # endpoint never returns, so they survive the customFields patch.
                result = await asyncio.to_thread(
                    update_lead_utility,
                    tool_use.input["lead_id"],
                    tool_use.input["utility_value"],
                    webhook_fields=webhook_field_snapshot
                )
                result_limit = 1000
            elif tool_use.name == "ask_grok":
                result = await asyncio.to_thread(ask_grok, tool_use.input["question"])
                result_limit = 3000
            elif tool_use.name == "update_spotio_field":
                result = await asyncio.to_thread(
                    update_spotio_field,
                    tool_use.input["record_type"],
                    tool_use.input["record_id"],
                    tool_use.input["fields"]
                )
                result_limit = 1000
            elif tool_use.name == "update_activity_notes":
                # Rep notes are re-attached here, in code, so they are kept verbatim
                # no matter what the model wrote.
                result = await asyncio.to_thread(
                    update_activity_notes,
                    tool_use.input["activity_id"],
                    with_rep_notes(tool_use.input["notes"], rep_notes)
                )
                result_limit = 1000
            elif tool_use.name == "spotio_api_call":
                result = await asyncio.to_thread(
                    spotio_api_call,
                    tool_use.input["method"],
                    tool_use.input["path"],
                    tool_use.input.get("body")
                )
                result_limit = 1500
            else:
                result = "handled automatically"
                result_limit = MAX_TOOL_RESULT_CHARS

            tool_results.append({
                "type": "tool_result",
                "tool_use_id": tool_use.id,
                "content": str(result) if result_limit is None else truncate_result(result, result_limit)
            })

        messages.append({"role": "assistant", "content": response.content})
        messages.append({"role": "user", "content": tool_results})
        response = await asyncio.to_thread(
            client.messages.create,
            model="claude-sonnet-4-6", max_tokens=4096, tools=active_tools, messages=messages
        )
        print(f"DEBUG: Claude stop_reason: {response.stop_reason}")
        for block in response.content:
            if block.type == "text":
                print(f"DEBUG: Claude said: {block.text}")

    return {"status": "done"}


@app.get("/lead-fields")
async def lead_fields(lead_id: str = ""):
    """
    TEMPORARY diagnostic: shows exactly what the Spotio API returns for a lead's
    fields right now. Usage: /lead-fields?lead_id=<LEAD_ID>
    Use this to compare the API's view against what the Spotio UI shows.
    """
    if not lead_id:
        return {"error": "required: lead_id"}
    token = get_spotio_token()
    r = http_get(f"{SPOTIO_BASE}/api/leads/{lead_id}", headers={"Authorization": f"Bearer {token}"})
    if r.status_code != 200:
        return {"error": f"GET returned {r.status_code}", "body": r.text[:500]}
    body = r.json()
    return {
        "lead_id": body.get("id"),
        "updatedAt": body.get("updatedAt"),
        "fields": body.get("fields"),
        "address": (body.get("pin") or {}).get("address"),
    }


@app.get("/schema-test")
async def schema_test(lead_id: str = "", value: str = "", confirm: str = ""):
    """
    TEMPORARY diagnostic endpoint to discover Spotio's real lead-field patch schema.

    Usage (browser): /schema-test?lead_id=<LEAD_ID>&value=<NEW_UTILITY>&confirm=yes

    Setup before running:
      1. Pick a TEST lead. Restore its name in the Spotio UI.
      2. Set its Utility in the UI to something DIFFERENT from <value>
         (so a successful write is distinguishable from a no-op).
      3. Hit this endpoint, then CHECK THE LEAD'S NAME IN THE UI.

    It tries candidate patch bodies in order (least risky first), verifies each
    via GET, and stops at the first one that (a) returns 200, (b) actually set
    field 20 to <value>, and (c) dropped no visible fields. The customFields
    {"id","values"} format is deliberately NOT tried — it is the known
    name-wiping format.
    """
    if not lead_id or not value or confirm != "yes":
        return {"error": "required: lead_id, value, confirm=yes"}

    token = get_spotio_token()
    headers = {"Authorization": f"Bearer {token}"}
    patch_headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/merge-patch+json",
        "Accept": "text/plain"
    }

    def get_fields():
        r = http_get(f"{SPOTIO_BASE}/api/leads/{lead_id}", headers=headers)
        if r.status_code != 200:
            return None
        return {str(f.get("fieldId")): f.get("value") for f in (r.json().get("fields") or [])}

    pre = get_fields()
    if pre is None:
        return {"error": "could not GET the lead"}
    if pre.get("20") == value:
        return {"error": f"field 20 is ALREADY '{value}' — set it to something different in the UI first, otherwise success can't be distinguished from a no-op"}

    # Build the base field set (visible fields with utility swapped in)
    base_native_str = [{"fieldId": fid, "value": (value if fid == "20" else v)} for fid, v in pre.items()]
    if "20" not in pre:
        base_native_str.append({"fieldId": "20", "value": value})
    base_native_int = [{"fieldId": int(f["fieldId"]), "value": f["value"]} for f in base_native_str]
    base_values_shape = [{"fieldId": f["fieldId"], "values": [f["value"]]} for f in base_native_str]

    candidates = [
        ("fields key, string fieldId, value (no name fields)", {"fields": base_native_str}),
        ("fields key, integer fieldId, value (no name fields)", {"fields": base_native_int}),
        ("fields key, string fieldId, values-list (no name fields)", {"fields": base_values_shape}),
        ("customFields key, fieldId/value native shape (no name fields)", {"customFields": base_native_str}),
        ("fields key, ONLY the utility entry", {"fields": [{"fieldId": "20", "value": value}]}),
    ]

    results = []
    winner = None
    for label, body in candidates:
        resp = http_patch(f"{SPOTIO_BASE}/api/leads/{lead_id}", headers=patch_headers, json=body)
        print(f"DEBUG: schema-test '{label}': {resp.status_code} {resp.text[:200]}")
        entry = {"candidate": label, "status": resp.status_code, "body_sent": body}

        if resp.status_code == 200:
            post = get_fields() or {}
            entry["utility_after"] = post.get("20")
            entry["fields_dropped"] = sorted(set(pre.keys()) - set(post.keys()))
            if post.get("20") == value and not entry["fields_dropped"]:
                entry["verdict"] = "SUCCESS — utility updated, no visible fields dropped"
                winner = label
                results.append(entry)
                break
            elif entry["fields_dropped"]:
                entry["verdict"] = "DANGEROUS — 200 but dropped fields; stopping test"
                results.append(entry)
                break
            else:
                entry["verdict"] = "no-op (200 but utility unchanged)"
        else:
            entry["verdict"] = "rejected — no changes made (safe)"
        results.append(entry)

    return {
        "winner": winner,
        "next_step": ("CHECK THE LEAD'S NAME IN THE SPOTIO UI NOW. If it survived, tell Claude the "
                      "winning candidate and the pipeline will be switched to that format."
                      if winner else
                      "No candidate worked. Send these results to Claude."),
        "results": results
    }


@app.get("/")
async def health_check():
    return {"status": "alive"}
