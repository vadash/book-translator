"""Remote OpenAI-compatible model entries, read from one JSON object per .env line.

The file is the only remote configuration. A role keeps using its local Ollama
model until the database maps that role to an ordered list of entry names.
"""

import json
import os
import sqlite3
import stat
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import requests

from monitoring import logger

ROLES = ('translation', 'glossary-prep', 'refinement', 'verifier', 'judge')
SCHEMA = '''
    CREATE TABLE IF NOT EXISTS remote_role_entries (
        role TEXT PRIMARY KEY,
        entries TEXT NOT NULL DEFAULT '[]'
    );
'''
DEFAULT_TEMPERATURE = 0.2
DEFAULT_MAX_OUTPUT_TOKENS = 4096
DEFAULT_MAX_INPUT_TOKENS = 128000
# A shared proxy that refuses a burst answers with ProxyError/Timeout, not a
# denial: the same entry works a few seconds later. Each entry is retried
# this many times with a doubling delay before the run fails over to the
# next one. Statuses fail over at once — a 4xx/5xx is an answer, not a flake.
RETRY_ATTEMPTS = 3
RETRY_BASE_DELAY = 5.0


class RemoteEntryError(RuntimeError):
    """A .env line is unusable, or every entry for a role failed."""


@dataclass(frozen=True)
class Entry:
    name: str
    type: str
    url: str
    key: str = field(repr=False)
    model: str
    temperature: float = DEFAULT_TEMPERATURE
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS
    chat_template_kwargs: Dict = field(
        default_factory=lambda: {'enable_thinking': False}
    )


class Health:
    """Entries that answered 401/403, and the sticky first choice per role."""

    def __init__(self):
        self.retired = set()
        self.preferred: Dict[str, int] = {}

    def reset(self) -> None:
        self.retired.clear()
        self.preferred.clear()


_entries: Dict[str, Entry] = {}
_db_path = 'translations.db'
_health = Health()


def configure(path: str, db_path: Optional[str] = None) -> Dict[str, Entry]:
    global _entries, _db_path
    if db_path is not None:
        _db_path = db_path
    _entries = load_entries(path)
    return _entries


def entries() -> Dict[str, Entry]:
    return _entries


def reset_health() -> None:
    _health.reset()


def load_entries(path: str) -> Dict[str, Entry]:
    if os.path.islink(path):
        raise RemoteEntryError(f'{path} must be a regular file, not a symbolic link')
    if not os.path.exists(path):
        return {}
    info = os.stat(path)
    if not stat.S_ISREG(info.st_mode):
        raise RemoteEntryError(f'{path} must be a regular file')
    if os.name != 'nt':
        mode = stat.S_IMODE(info.st_mode)
        if mode & 0o077:
            raise RemoteEntryError(
                f'{path} permissions are too open; run chmod 600 {path}'
            )

    loaded: Dict[str, Entry] = {}
    with open(path, encoding='utf-8') as handle:
        for number, raw in enumerate(handle, 1):
            line = raw.strip()
            if not line:
                continue
            entry = _parse_line(path, number, line)
            if entry.name in loaded:
                raise RemoteEntryError(
                    f'{path} line {number}: duplicate entry name {entry.name!r}'
                )
            loaded[entry.name] = entry
    return loaded


def _parse_line(path: str, number: int, line: str) -> Entry:
    where = f'{path} line {number}'
    try:
        data = json.loads(line)
    except ValueError:
        raise RemoteEntryError(f'{where}: invalid JSON') from None
    if not isinstance(data, dict):
        raise RemoteEntryError(f'{where}: entry must be a JSON object')

    for name in ('name', 'type', 'url', 'key', 'model'):
        value = data.get(name)
        if not isinstance(value, str) or not value.strip():
            raise RemoteEntryError(f'{where}: missing field {name!r}')
    if data['type'] != 'openai':
        raise RemoteEntryError(
            f'{where}: unsupported type {data["type"]!r}; only "openai" is accepted'
        )

    temperature = data.get('temperature', DEFAULT_TEMPERATURE)
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise RemoteEntryError(f'{where}: temperature must be a number')
    max_output = data.get('max_output_tokens', DEFAULT_MAX_OUTPUT_TOKENS)
    max_input = data.get('max_input_tokens', DEFAULT_MAX_INPUT_TOKENS)
    for label, value in (
        ('max_output_tokens', max_output), ('max_input_tokens', max_input),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise RemoteEntryError(f'{where}: {label} must be an integer')
    kwargs = data.get('chat_template_kwargs', {'enable_thinking': False})
    if not isinstance(kwargs, dict):
        raise RemoteEntryError(f'{where}: chat_template_kwargs must be an object')

    return Entry(
        name=data['name'],
        type=data['type'],
        url=data['url'],
        key=data['key'],
        model=data['model'],
        temperature=float(temperature),
        max_output_tokens=max_output,
        max_input_tokens=max_input,
        chat_template_kwargs=kwargs,
    )


def role_set(db_path: str, role: str) -> List[str]:
    with sqlite3.connect(db_path) as conn:
        try:
            row = conn.execute(
                'SELECT entries FROM remote_role_entries WHERE role = ?', (role,),
            ).fetchone()
        except sqlite3.OperationalError:
            return []
    if not row:
        return []
    names = json.loads(row[0] or '[]')
    return names if isinstance(names, list) else []


def set_role_set(db_path: str, role: str, names: Sequence[str]) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            'INSERT INTO remote_role_entries (role, entries) VALUES (?, ?) '
            'ON CONFLICT(role) DO UPDATE SET entries = excluded.entries',
            (role, json.dumps(list(names))),
        )


def _post(entry: Entry, messages: List[Dict], read_timeout: int, session) -> requests.Response:
    """POST to one entry, retrying connection-level failures in place.

    ProxyError and Timeout mean the request never got an answer — the same
    entry works a few seconds later — so they wait out a doubling delay and
    try again. Anything else, including HTTP statuses, is for chat() to
    fail over on: those are answers, not flakes.
    """
    delay = RETRY_BASE_DELAY
    for attempt in range(RETRY_ATTEMPTS):
        try:
            return session.post(
                entry.url,
                json=_payload(entry, messages),
                headers={
                    'Authorization': f'Bearer {entry.key}',
                    'Content-Type': 'application/json',
                },
                timeout=(30, read_timeout),
            )
        # ProxyError subclasses ConnectionError; named here so the next
        # reader sees the failure this was written for.
        except (requests.exceptions.ProxyError,
                requests.exceptions.ConnectionError,
                requests.exceptions.Timeout) as error:
            if attempt == RETRY_ATTEMPTS - 1:
                raise
            logger.api_logger.warning(
                'Remote entry %s: %s, retrying in %.0fs (attempt %d/%d)',
                entry.name, type(error).__name__, delay, attempt + 1, RETRY_ATTEMPTS,
            )
            time.sleep(delay)
            delay *= 2


def chat(
    role: str,
    messages: List[Dict],
    *,
    names: Optional[Sequence[str]] = None,
    read_timeout: int = 300,
    session=requests,
    health: Optional[Health] = None,
) -> str:
    names = list(names) if names is not None else role_set(_db_path, role)
    tracker = health or _health
    start = tracker.preferred.get(role, 0)
    if start >= len(names) or names[start] not in _entries or names[start] in tracker.retired:
        start = 0

    failures = []
    order = list(range(start, len(names))) + list(range(0, start))
    for index in order:
        name = names[index]
        entry = _entries.get(name)
        if entry is None:
            failures.append(f'{name}: not in .env')
            continue
        if name in tracker.retired:
            continue
        try:
            response = _post(entry, messages, read_timeout, session)
        except requests.exceptions.RequestException as error:
            failures.append(f'{name}: {type(error).__name__}')
            continue

        status = response.status_code
        if status in (401, 403):
            tracker.retired.add(name)
            logger.api_logger.error(
                'Remote entry %s retired for this run: role %s got HTTP %s',
                name, role, status,
            )
            failures.append(f'{name}: HTTP {status}')
            continue
        if not 200 <= status < 300:
            failures.append(f'{name}: HTTP {status} {response.text[:200].strip()}'.rstrip())
            continue
        try:
            data = response.json()
        except ValueError:
            failures.append(f'{name}: invalid JSON reply')
            continue
        content = ((data.get('choices') or [{}])[0].get('message') or {}).get('content')
        if not isinstance(content, str):
            failures.append(f'{name}: no message content')
            continue
        tracker.preferred[role] = index
        return content

    raise RemoteEntryError(
        f'role {role!r} has no usable remote entries ({", ".join(names)}): '
        + '; '.join(failures)
    )


def _payload(entry: Entry, messages: List[Dict]) -> Dict:
    # 'think' is Ollama's switch, not an OpenAI field: strict endpoints
    # (NVIDIA's router among them) answer 400 to unknown parameters, so it
    # goes out only when the entry explicitly enables thinking.
    payload = {
        'model': entry.model,
        'messages': messages,
        'temperature': entry.temperature,
        'max_tokens': entry.max_output_tokens,
    }
    if entry.chat_template_kwargs.get('enable_thinking'):
        payload['think'] = True
    return payload
