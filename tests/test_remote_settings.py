"""Settings UI's remote entry mapping: names only, five fixed roles.

Every test uses fake entries and the Flask test client, so nothing here reads
a real .env or calls a model.
"""

import pytest

import remote_entries
import translator as app_module

ROLE_KEYS = tuple(remote_entries.ROLES)
LOCAL = {role: [] for role in ROLE_KEYS}


def _entry(name, key):
    return remote_entries.Entry(
        name=name,
        type='openai',
        url=f'https://{name}.example/v1/chat/completions',
        key=key,
        model=f'model-{name}',
    )


@pytest.fixture
def client(tmp_path, monkeypatch):
    database_path = tmp_path / 'translations.db'
    monkeypatch.setattr(app_module, 'DB_PATH', str(database_path))
    app_module.init_db()
    monkeypatch.setattr(
        remote_entries,
        '_entries',
        {
            'nvidia-01': _entry('nvidia-01', 'fake-key-01'),
            'nvidia-02': _entry('nvidia-02', 'fake-key-02'),
        },
    )
    app_module.app.config.update(TESTING=True)
    return app_module.app.test_client()


def test_a_fresh_database_is_all_local_and_lists_entry_names_without_keys(client):
    response = client.get('/remote-settings')

    assert response.status_code == 200
    assert response.get_json() == {
        'entries': ['nvidia-01', 'nvidia-02'],
        'roles': LOCAL,
    }
    assert 'fake-key' not in response.get_data(as_text=True)


def test_put_stores_the_mapping_and_get_reflects_it_immediately(client):
    roles = {
        'translation': ['nvidia-01', 'nvidia-02'],
        'glossary-prep': ['nvidia-02'],
        'refinement': [],
        'verifier': ['nvidia-01'],
        'judge': ['nvidia-02', 'nvidia-01'],
    }

    response = client.put('/remote-settings', json={'roles': roles})

    assert response.status_code == 200
    assert response.get_json() == {'roles': roles}
    assert client.get('/remote-settings').get_json()['roles'] == roles


@pytest.mark.parametrize(
    'roles',
    [
        {'translation': 'nvidia-01'},
        {'translation': ['nvidia-01', 'nvidia-01']},
        {'translation': ['not-an-entry']},
        {'translation': [1]},
        {'not-a-role': []},
    ],
)
def test_put_rejects_an_invalid_mapping_and_writes_nothing(client, roles):
    response = client.put('/remote-settings', json={'roles': roles})

    assert response.status_code == 400
    assert 'error' in response.get_json()
    assert client.get('/remote-settings').get_json()['roles'] == LOCAL


@pytest.mark.parametrize('body', [[], {}, {'roles': []}, {'roles': 'nvidia-01'}])
def test_put_rejects_a_body_without_a_roles_object(client, body):
    assert client.put('/remote-settings', json=body).status_code == 400


def test_a_rejected_put_leaves_the_stored_mapping_untouched(client):
    roles = {
        'translation': ['nvidia-01'],
        'glossary-prep': [],
        'refinement': [],
        'verifier': [],
        'judge': [],
    }
    client.put('/remote-settings', json={'roles': roles})

    response = client.put(
        '/remote-settings',
        json={'roles': {'translation': ['nvidia-02'], 'judge': ['missing']}},
    )

    assert response.status_code == 400
    assert client.get('/remote-settings').get_json()['roles'] == roles
