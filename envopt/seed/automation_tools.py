"""Local HTTP semantics embedded into each Automation seed; never opens a URL.

This source is stored in World tool bodies by build_automation.py. Its only
inputs are the episode database and the actor's actual API arguments. Resource
schemas live in the discoverable API catalog, not in a hidden target selector.
"""


def _object(value):
    if value is None or value == '':
        return {}
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError('params and body must be JSON objects, JSON object strings, or null')
    return value


def _catalog(conn):
    return [dict(row) for row in conn.execute('SELECT * FROM api_catalog ORDER BY endpoint_id')]


def _document(row):
    fields = json.loads(row['fields'])
    required = json.loads(row['required'])
    if row['resource'] == 'sent_emails':
        fields, required = {'raw': 'base64url RFC 5322 email with To, Subject, blank line and body'}, ['raw']
    return {'id': row['endpoint_id'], 'method': row['method'], 'url': row['url'],
            'description': row['description'], 'parameters': json.loads(row['parameters']),
            'request': {'fields': fields, 'required': required},
            'response': row['response']}


def _words(text):
    words = ''.join(char.lower() if char.isalnum() else ' ' for char in str(text)).split()
    return {word[:-1] if len(word) > 3 and word.endswith('s') and not word.endswith('ss') else word
            for word in words if len(word) > 1}


def api_search(conn, query, top_k=5):
    words = _words(query)
    documents = []
    frequencies = {}
    for row in _catalog(conn):
        names = _words(row['endpoint_id'] + ' ' + row['resource'] + ' ' + row['url'].replace('{record_id}', ''))
        fields = _words(' '.join(json.loads(row['fields'])))
        description = _words(row['description'])
        documents.append((row, names, fields, description))
        for word in names | fields | description:
            frequencies[word] = frequencies.get(word, 0) + 1
    scored = []
    for row, names, fields, description in documents:
        score = sum((4 * (word in names) + 2 * (word in fields) + (word in description))
                    / (1 + frequencies.get(word, 0)) for word in words)
        if score:
            scored.append((score, row))
    # Query relevance wins; otherwise expose an ID-free read before a write or
    # an endpoint requiring an as-yet-undiscovered record ID. No task/row data.
    scored.sort(key=lambda pair: (-pair[0], pair[1]['method'] != 'GET',
                                  '{record_id}' in pair[1]['url'], pair[1]['endpoint_id']))
    results = [_document(row) for score, row in scored[:top_k]]
    return {'results': results, 'count': len(results)}


def _row(row, fields):
    result = dict(row)
    for key, kind in fields.items():
        if kind in ('array', 'object') and isinstance(result.get(key), str):
            result[key] = json.loads(result[key])
        elif kind == 'boolean' and result.get(key) is not None:
            result[key] = bool(result[key])
    return result


def _matches(row, filters):
    for field, wanted in filters.items():
        if field in ('q', 'limit', 'offset'):
            continue
        actual = row.get(field)
        if isinstance(actual, (dict, list)):
            if actual != wanted:
                return False
        elif str(actual).lower() != str(wanted).lower():
            return False
    query = str(filters.get('q', '')).lower().strip()
    return not query or query in json.dumps(row, ensure_ascii=False).lower()


def _email(raw):
    text = base64.urlsafe_b64decode(raw + '=' * (-len(raw) % 4)).decode('utf-8')
    text = text.replace('\r\n', '\n')
    headers, separator, body = text.partition('\n\n')
    if not separator:
        raise ValueError('raw must encode an email with headers, a blank line, and body')
    fields = {}
    for line in headers.splitlines():
        key, colon, value = line.partition(':')
        if colon:
            fields[key.lower()] = value.strip()
    if not fields.get('to') or not fields.get('subject') or not body.strip():
        raise ValueError('Email needs To, Subject, and a nonempty body')
    return {'to': fields['to'], 'subject': fields['subject'], 'body': body,
            'cc': fields.get('cc', ''), 'bcc': fields.get('bcc', '')}


def api_fetch(conn, method, url, params=None, body=None):
    try:
        params, body = _object(params), _object(body)
        parsed = urlsplit(url)
        address = parsed.scheme + '://' + parsed.netloc + parsed.path.rstrip('/')
        query = dict(parse_qsl(parsed.query))
        query.update(params)
        endpoint, identity = None, None
        for entry in _catalog(conn):
            if entry['method'] != method.upper():
                continue
            template = entry['url']
            if '{record_id}' in template:
                prefix = template.split('{record_id}')[0]
                if address.startswith(prefix) and '/' not in address[len(prefix):] and address[len(prefix):]:
                    endpoint, identity = entry, address[len(prefix):]
                    break
            elif address == template.rstrip('/'):
                endpoint = entry
                break
        if endpoint is None:
            return {'error': 'Unsupported method or URL. Discover the exact endpoint with api_search; no network request was made.'}
        resource = endpoint['resource']
        fields = json.loads(endpoint['fields'])
        allowed = json.loads(endpoint['parameters'])
        if set(query) - set(allowed):
            return {'error': 'Unsupported query fields: ' + ', '.join(sorted(set(query) - set(allowed)))}
        if method.upper() == 'GET':
            rows = [_row(row, fields) for row in conn.execute('SELECT * FROM "' + resource + '" ORDER BY id')]
            rows = [row for row in rows if (identity is None or row['id'] == identity) and _matches(row, query)]
            if identity is not None:
                return rows[0] if rows else {'error': 'Record not found: ' + identity}
            offset, limit = int(query.get('offset', 0)), int(query.get('limit', 50))
            if offset < 0 or not 1 <= limit <= 100:
                return {'error': 'offset must be nonnegative; limit must be 1..100'}
            return {'records': rows[offset:offset + limit], 'count': len(rows),
                    'next_offset': offset + limit if offset + limit < len(rows) else None}
        if query:
            return {'error': 'Writes use their documented body and record URL, not query filters'}
        if resource == 'sent_emails':
            if set(body) != {'raw'} or not isinstance(body['raw'], str):
                return {'error': 'Gmail send requires only raw: a base64url-encoded RFC 5322 email'}
            body = _email(body['raw'])
        if set(body) - set(fields) or 'id' in body:
            return {'error': 'Unsupported or immutable body fields: ' + ', '.join(sorted(set(body) - (set(fields) - {'id'})))}
        required = json.loads(endpoint['required'])
        if any(key not in body or body[key] is None or body[key] == '' for key in required):
            return {'error': 'Required creation fields: ' + ', '.join(required)}
        for key, value in body.items():
            kind = fields[key]
            valid = (isinstance(value, str) if kind == 'string' else
                     type(value) is bool if kind == 'boolean' else
                     type(value) is int if kind == 'integer' else
                     type(value) in (int, float) if kind == 'number' else
                     isinstance(value, list) if kind == 'array' else isinstance(value, dict))
            if not valid:
                return {'error': 'Field ' + key + ' must have type ' + kind}
        if method.upper() == 'POST':
            sequence = conn.execute('SELECT count(*) FROM "' + resource + '"').fetchone()[0] + 1
            identity = resource + '-' + str(sequence)
            while conn.execute('SELECT 1 FROM "' + resource + '" WHERE id=?', (identity,)).fetchone():
                sequence += 1
                identity = resource + '-' + str(sequence)
            values = dict(body, id=identity)
            columns = list(values)
            conn.execute('INSERT INTO "' + resource + '" (' + ','.join('"' + key + '"' for key in columns) + ') VALUES (' + ','.join('?' for key in columns) + ')',
                         [json.dumps(values[key]) if isinstance(values[key], (list, dict)) else values[key] for key in columns])
        else:
            current = conn.execute('SELECT * FROM "' + resource + '" WHERE id=?', (identity,)).fetchone()
            if current is None:
                return {'error': 'Record not found: ' + str(identity)}
            if method.upper() == 'DELETE':
                conn.execute('DELETE FROM "' + resource + '" WHERE id=?', (identity,))
                return {'id': identity, 'deleted': True}
            if not body:
                return {'error': 'Update body is empty'}
            columns = list(body)
            conn.execute('UPDATE "' + resource + '" SET ' + ','.join('"' + key + '"=?' for key in columns) + ' WHERE id=?',
                         [json.dumps(body[key]) if isinstance(body[key], (list, dict)) else body[key] for key in columns] + [identity])
        row = conn.execute('SELECT * FROM "' + resource + '" WHERE id=?', (identity,)).fetchone()
        return {'id': identity, 'success': True, 'record': _row(row, fields)}
    except (ValueError, TypeError, KeyError) as error:
        return {'error': str(error)}


def base64_encode(conn, text, urlsafe=True):
    encoded = base64.urlsafe_b64encode(text.encode('utf-8')) if urlsafe else base64.b64encode(text.encode('utf-8'))
    return {'encoded': encoded.decode('ascii')}
