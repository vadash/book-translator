"""Remote entries: one JSON object per line, role sets in the database, and
R7 failover. Every model call uses a fake session, so these tests stay offline.
"""

import json
import os
import sqlite3

import pytest

import remote_entries
import translator

ENTRY = {
    'name': 'nvidia-01',
    'type': 'openai',
    'url': 'https://nvidia.example/v1/chat/completions',
    'key': 'fake-key-01',
    'model': 'nvidia/model-01',
}
SECOND = {
    'name': 'nvidia-02',
    'type': 'openai',
    'url': 'https://nvidia-two.example/v1/chat/completions',
    'key': 'fake-key-02',
    'model': 'nvidia/model-02',
}


def write_lines(tmp_path, *lines):
    path = tmp_path / '.env'
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    if os.name != 'nt':
        os.chmod(path, 0o600)
    return str(path)


def write_env(tmp_path, *entries):
    return write_lines(tmp_path, *(json.dumps(entry) for entry in entries))


def configure(tmp_path, *entries):
    remote_entries.configure(write_env(tmp_path, *entries))


class FakeResponse:
    def __init__(self, status_code, content=None, text=''):
        self.status_code = status_code
        self._content = content
        self.text = text

    def json(self):
        if self._content is None:
            raise ValueError('no json body')
        return {'choices': [{'message': {'content': self._content}}]}


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


@pytest.fixture(autouse=True)
def isolated_remote_state(monkeypatch):
    monkeypatch.setattr(remote_entries, '_entries', {})
    monkeypatch.setattr(remote_entries, '_health', remote_entries.Health())


def test_each_line_is_one_entry_and_defaults_fill_optional_fields(tmp_path):
    entry = remote_entries.load_entries(write_env(tmp_path, ENTRY))['nvidia-01']

    assert entry.model == 'nvidia/model-01'
    assert entry.temperature == 0.2
    assert entry.max_output_tokens == 4096
    assert entry.max_input_tokens == 128000
    assert entry.chat_template_kwargs == {'enable_thinking': False}
    assert 'fake-key-01' not in repr(entry)


def test_optional_fields_override_the_defaults(tmp_path):
    entry = remote_entries.load_entries(write_env(tmp_path, {
        **ENTRY,
        'temperature': 0.7,
        'max_output_tokens': 512,
        'max_input_tokens': 8000,
        'chat_template_kwargs': {'enable_thinking': True},
    }))['nvidia-01']

    assert entry.temperature == 0.7
    assert entry.max_output_tokens == 512
    assert entry.max_input_tokens == 8000
    assert entry.chat_template_kwargs == {'enable_thinking': True}


@pytest.mark.parametrize('second_line', [
    '{not json',
    json.dumps({key: value for key, value in ENTRY.items() if key != 'model'}),
    json.dumps(ENTRY),
    json.dumps({**ENTRY, 'type': 'anthropic'}),
])
def test_a_malformed_line_stops_startup_naming_its_line_number(tmp_path, second_line):
    path = write_lines(tmp_path, json.dumps(ENTRY), second_line)

    with pytest.raises(remote_entries.RemoteEntryError, match=r'line 2') as error:
        remote_entries.load_entries(path)

    assert 'fake-key-01' not in str(error.value)


def test_an_absent_or_empty_file_means_no_remote_entries(tmp_path):
    assert remote_entries.load_entries(str(tmp_path / 'missing.env')) == {}

    empty = tmp_path / 'empty.env'
    empty.write_text('\n\n', encoding='utf-8')
    if os.name != 'nt':
        os.chmod(empty, 0o600)
    assert remote_entries.load_entries(str(empty)) == {}


def test_a_symbolic_link_is_refused(tmp_path):
    real = write_env(tmp_path, ENTRY)
    link = tmp_path / 'link.env'
    try:
        os.symlink(real, link)
    except (OSError, NotImplementedError):
        pytest.skip('symbolic links are not available for this user')

    with pytest.raises(remote_entries.RemoteEntryError, match='symbolic link'):
        remote_entries.load_entries(str(link))


def test_open_permissions_are_refused_on_posix(tmp_path):
    if os.name == 'nt':
        pytest.skip('POSIX file modes do not exist on Windows')
    path = write_env(tmp_path, ENTRY)
    os.chmod(path, 0o644)

    with pytest.raises(remote_entries.RemoteEntryError, match='chmod 600'):
        remote_entries.load_entries(path)

    os.chmod(path, 0o600)
    assert 'nvidia-01' in remote_entries.load_entries(path)


def test_role_sets_persist_in_their_own_table(tmp_path, monkeypatch):
    db = str(tmp_path / 'translations.db')
    monkeypatch.setattr(translator, 'DB_PATH', db)
    translator.init_db()

    assert remote_entries.role_set(db, 'translation') == []

    remote_entries.set_role_set(db, 'translation', ['nvidia-01', 'nvidia-02'])
    remote_entries.set_role_set(db, 'judge', ['nvidia-02'])

    assert remote_entries.role_set(db, 'translation') == ['nvidia-01', 'nvidia-02']
    assert remote_entries.role_set(db, 'judge') == ['nvidia-02']
    assert remote_entries.role_set(db, 'verifier') == []


def test_the_openai_payload_uses_the_entry_budget_and_thinking_rules(tmp_path):
    configure(tmp_path, {
        **ENTRY,
        'temperature': 0.3,
        'max_output_tokens': 777,
        'max_input_tokens': 9000,
    })
    session = FakeSession([FakeResponse(200, 'answer')])

    assert remote_entries.chat(
        'translation',
        [{'role': 'user', 'content': 'Hello'}],
        names=['nvidia-01'],
        session=session,
    ) == 'answer'

    payload = session.calls[0][1]['json']
    assert payload['model'] == 'nvidia/model-01'
    assert payload['messages'] == [{'role': 'user', 'content': 'Hello'}]
    assert payload['temperature'] == 0.3
    assert payload['max_tokens'] == 777
    assert 'think' not in payload
    assert 'max_input_tokens' not in payload
    assert 'chat_template_kwargs' not in payload
    assert session.calls[0][1]['headers']['Authorization'] == 'Bearer fake-key-01'


def test_think_is_only_sent_when_thinking_is_enabled(tmp_path):
    configure(tmp_path, {**ENTRY, 'chat_template_kwargs': {'enable_thinking': True}})
    session = FakeSession([FakeResponse(200, 'answer')])

    assert remote_entries.chat(
        'translation',
        [{'role': 'user', 'content': 'Hi'}],
        names=['nvidia-01'],
        session=session,
    ) == 'answer'

    assert session.calls[0][1]['json']['think'] is True


def test_a_400_names_the_endpoint_complaint(tmp_path):
    configure(tmp_path, ENTRY)

    with pytest.raises(remote_entries.RemoteEntryError, match='Unsupported parameter') as error:
        remote_entries.chat(
            'translation',
            [{'role': 'user', 'content': 'Hi'}],
            names=['nvidia-01'],
            session=FakeSession([FakeResponse(400, text='Unsupported parameter')]),
        )
    assert 'nvidia-01' in str(error.value)


def test_a_429_moves_only_that_call_to_the_next_entry(tmp_path):
    configure(tmp_path, ENTRY, SECOND)
    session = FakeSession([FakeResponse(429), FakeResponse(200, 'ok')])

    assert remote_entries.chat(
        'translation', [{'role': 'user', 'content': 'Hi'}],
        names=['nvidia-01', 'nvidia-02'], session=session,
    ) == 'ok'

    assert [url for url, _ in session.calls] == [ENTRY['url'], SECOND['url']]


def test_the_entry_that_answered_stays_first_for_the_run(tmp_path):
    configure(tmp_path, ENTRY, SECOND)
    first = FakeSession([FakeResponse(429), FakeResponse(200, 'ok')])
    remote_entries.chat(
        'translation', [{'role': 'user', 'content': 'Hi'}],
        names=['nvidia-01', 'nvidia-02'], session=first,
    )

    second = FakeSession([FakeResponse(200, 'again')])
    assert remote_entries.chat(
        'translation', [{'role': 'user', 'content': 'Hi'}],
        names=['nvidia-01', 'nvidia-02'], session=second,
    ) == 'again'
    assert [url for url, _ in second.calls] == [SECOND['url']]


@pytest.mark.parametrize('status', [401, 403])
def test_a_401_or_403_retires_the_entry_for_the_run(tmp_path, status):
    configure(tmp_path, ENTRY, SECOND)
    with pytest.raises(remote_entries.RemoteEntryError):
        remote_entries.chat(
            'translation', [{'role': 'user', 'content': 'Hi'}],
            names=['nvidia-01', 'nvidia-02'],
            session=FakeSession([FakeResponse(status), FakeResponse(503)]),
        )

    second = FakeSession([FakeResponse(200, 'ok')])
    assert remote_entries.chat(
        'translation', [{'role': 'user', 'content': 'Hi'}],
        names=['nvidia-01', 'nvidia-02'], session=second,
    ) == 'ok'
    assert [url for url, _ in second.calls] == [SECOND['url']]


def test_a_timeout_retries_the_same_entry_before_failing_over(tmp_path, monkeypatch):
    configure(tmp_path, ENTRY, SECOND)
    slept = []
    monkeypatch.setattr(remote_entries.time, 'sleep', slept.append)
    session = FakeSession([remote_entries.requests.exceptions.Timeout(), FakeResponse(200, 'ok')])

    assert remote_entries.chat(
        'translation', [{'role': 'user', 'content': 'Hi'}],
        names=['nvidia-01', 'nvidia-02'], session=session,
    ) == 'ok'

    assert [url for url, _ in session.calls] == [ENTRY['url'], ENTRY['url']]
    assert slept == [remote_entries.RETRY_BASE_DELAY]


def test_persistent_proxy_errors_exhaust_retries_then_fail_over(tmp_path, monkeypatch):
    configure(tmp_path, ENTRY, SECOND)
    monkeypatch.setattr(remote_entries.time, 'sleep', lambda seconds: None)
    failures = [remote_entries.requests.exceptions.ProxyError('boom')]
    session = FakeSession(failures * remote_entries.RETRY_ATTEMPTS + [FakeResponse(200, 'ok')])

    assert remote_entries.chat(
        'translation', [{'role': 'user', 'content': 'Hi'}],
        names=['nvidia-01', 'nvidia-02'], session=session,
    ) == 'ok'

    assert [url for url, _ in session.calls] == (
        [ENTRY['url']] * remote_entries.RETRY_ATTEMPTS + [SECOND['url']]
    )


def test_exhausting_a_role_set_fails_loudly_with_role_and_entries(tmp_path):
    configure(tmp_path, ENTRY, SECOND)

    with pytest.raises(remote_entries.RemoteEntryError) as error:
        remote_entries.chat(
            'translation', [{'role': 'user', 'content': 'Hi'}],
            names=['nvidia-01', 'nvidia-02'],
            session=FakeSession([FakeResponse(429), FakeResponse(503)]),
        )

    message = str(error.value)
    assert 'translation' in message
    assert 'nvidia-01' in message and 'nvidia-02' in message


def test_a_remote_refinement_does_not_capture_the_local_verifier(tmp_path, monkeypatch):
    db = str(tmp_path / 'translations.db')
    monkeypatch.setattr(translator, 'DB_PATH', db)
    translator.init_db()
    configure(tmp_path, ENTRY)
    remote_entries.set_role_set(db, 'refinement', ['nvidia-01'])

    instance = translator.BookTranslator(model_name='local-model', role='refinement')

    assert instance.verifier is not instance
    assert instance.verifier.role == 'verifier'
    assert instance.verifier._remote_names == []


def test_a_remote_verifier_gets_its_own_entry_set(tmp_path, monkeypatch):
    db = str(tmp_path / 'translations.db')
    monkeypatch.setattr(translator, 'DB_PATH', db)
    translator.init_db()
    configure(tmp_path, ENTRY, SECOND)
    remote_entries.set_role_set(db, 'refinement', ['nvidia-02'])
    remote_entries.set_role_set(db, 'verifier', ['nvidia-01'])
    calls = []

    def post(url, **kwargs):
        calls.append((url, kwargs))
        return FakeResponse(200, 'answer')

    monkeypatch.setattr(remote_entries.requests, 'post', post)
    instance = translator.BookTranslator(
        model_name='local-model', verifier_model='local-model', role='refinement',
    )

    assert instance._call_model('review') == 'answer'
    assert instance.verifier._call_model('verdict') == 'answer'
    assert [url for url, _ in calls] == [SECOND['url'], ENTRY['url']]


def test_a_mapped_role_calls_the_remote_entry_instead_of_ollama(tmp_path, monkeypatch):
    db = str(tmp_path / 'translations.db')
    monkeypatch.setattr(translator, 'DB_PATH', db)
    translator.init_db()
    configure(tmp_path, ENTRY)
    remote_entries.set_role_set(db, 'translation', ['nvidia-01'])

    calls = []

    def post(url, **kwargs):
        calls.append((url, kwargs))
        return FakeResponse(200, 'remote answer')

    monkeypatch.setattr(remote_entries.requests, 'post', post)
    instance = translator.BookTranslator(model_name='local-model')
    instance.session.post = lambda *args, **kwargs: pytest.fail('Ollama was called')

    text, warning = instance.stage1_primary_translation('Hello', 'english', 'russian')

    assert (text, warning) == ('remote answer', None)
    assert calls[0][0] == ENTRY['url']
    assert calls[0][1]['json']['model'] == 'nvidia/model-01'


def test_an_unmapped_role_still_calls_ollama(tmp_path, monkeypatch):
    db = str(tmp_path / 'translations.db')
    monkeypatch.setattr(translator, 'DB_PATH', db)
    translator.init_db()
    configure(tmp_path, ENTRY)

    class OllamaResponse:
        text = json.dumps({'response': 'local answer'})

        def raise_for_status(self):
            pass

    calls = []

    def post(url, **kwargs):
        calls.append((url, kwargs))
        return OllamaResponse()

    instance = translator.BookTranslator(model_name='local-model')
    instance.session.post = post

    text, warning = instance.stage1_primary_translation('Hello', 'english', 'russian')

    assert (text, warning) == ('local answer', None)
    assert calls[0][0] == 'http://localhost:11434/api/generate'
    assert calls[0][1]['json']['model'] == 'local-model'


def _app_with_draft(tmp_path, monkeypatch):
    """A refine-able translation row, with the model call stubbed out."""
    database_path = tmp_path / 'translations.db'
    monkeypatch.setattr(translator, 'DB_PATH', str(database_path))
    translator.init_db()
    with sqlite3.connect(database_path) as conn:
        cursor = conn.execute(
            '''INSERT INTO translations
               (filename, source_lang, target_lang, model, status,
                original_chunks, draft_chunks)
               VALUES (?, ?, ?, ?, ?, ?, ?)''',
            ('book.txt', 'english', 'russian', 'local-model', 'stage1_completed',
             json.dumps(['Hello.']), json.dumps(['Привет.'])),
        )
        translation_id = cursor.lastrowid

    class StubTranslator:
        def __init__(self, *args, **kwargs):
            self.model_name = kwargs.get('model_name', 'local-model')
            self.verifier_model = kwargs.get('verifier_model') or self.model_name

        def translate_stage2(self, *args, **kwargs):
            yield {'progress': 100, 'stage': 'completed'}

    monkeypatch.setattr(translator, 'BookTranslator', StubTranslator)

    class AvailableOllama:
        def raise_for_status(self):
            pass

    monkeypatch.setattr(translator.requests, 'get', lambda *a, **k: AvailableOllama())
    translator.app.config.update(TESTING=True)
    translator.ACTIVE_RUNS.clear()
    return translator.app.test_client(), translation_id


def test_a_new_run_gets_a_retired_entry_back(tmp_path, monkeypatch):
    """R7: a 401/403 retires an entry for its run, not for the server process."""
    configure(tmp_path, ENTRY, SECOND)
    client, translation_id = _app_with_draft(tmp_path, monkeypatch)
    with pytest.raises(remote_entries.RemoteEntryError):
        remote_entries.chat(
            'refinement', [{'role': 'user', 'content': 'Hi'}],
            names=['nvidia-01', 'nvidia-02'],
            session=FakeSession([FakeResponse(401), FakeResponse(503)]),
        )

    response = client.post(f'/refine/{translation_id}', json={'model': 'local-model'})
    assert response.status_code == 200
    response.get_data()

    session = FakeSession([FakeResponse(200, 'ok')])
    assert remote_entries.chat(
        'refinement', [{'role': 'user', 'content': 'Hi'}],
        names=['nvidia-01', 'nvidia-02'], session=session,
    ) == 'ok'
    assert [url for url, _ in session.calls] == [ENTRY['url']]


def test_the_smallest_input_budget_in_a_role_set_sizes_the_chunks(tmp_path, monkeypatch):
    """R9: max_input_tokens bounds what one chunk may send, ~4 chars per token."""
    database_path = str(tmp_path / 'translations.db')
    monkeypatch.setattr(translator, 'DB_PATH', database_path)
    translator.init_db()
    configure(tmp_path, ENTRY, {**SECOND, 'max_input_tokens': 100})
    remote_entries.set_role_set(
        database_path, 'translation', ['nvidia-01', 'nvidia-02'],
    )

    instance = translator.BookTranslator(model_name='local-model')
    chunks = instance.split_into_chunks('\n\n'.join(['a' * 300] * 3))

    assert [len(chunk) for chunk in chunks] == [300, 300, 300]
