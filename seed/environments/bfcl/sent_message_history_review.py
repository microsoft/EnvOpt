from __future__ import annotations

from copy import deepcopy
from datetime import date, timedelta
import json
import random
import re

from generation.core import Result
from generation.environment import Environment, Episode, Task, tool
from generation.scoring import Score
from generation.rubric import Rubric

NO_ARGS = {'properties': {}, 'required': []}
RECIPIENT_ARGS = {'properties': {'recipient': {'type': ['string', 'null'], 'description': 'Internal user id, contact name, email address, or stored group key. Omit or use null to read all sent messages.'}}, 'required': []}
MESSAGE_ID_ARGS = {'properties': {'message_id': {'type': 'string'}}, 'required': ['message_id']}

DEFAULT_FILTERS = ['all_recent', 'specific_recipient', 'contains_phrase', 'date_window']
DEFAULT_GROUPINGS = ['by_internal_user_id', 'mixed_user_id_and_contact_name']

NAMES = ['Alice Chen', 'Bruno Alvarez', 'Casey Morgan', 'Devin Patel', 'Elliot Brooks', 'Finley Stone', 'Greta Novak', 'Harper Quinn', 'Indira Rao', 'Jonas Reed', 'Kira Wallace', 'Luca Martin']

BODY_BANK = [
    ('Please review the Q3 budget draft before Friday.', 'budget'),
    ('The meeting moved to 3 PM in conference room B.', 'meeting'),
    ('Can you send the signed vendor report today?', 'vendor report'),
    ('Let us catch up after the product demo.', 'product demo'),
    ('The access badge will be at the front desk.', 'access badge'),
    ('Invoice 4837 was approved this morning.', 'invoice 4837'),
    ('Remember to include the blueprints in the packet.', 'blueprints'),
    ('I booked the Richmond train for 7:20.', 'Richmond train'),
    ('Please confirm the cafe reservation for four.', 'reservation'),
    ('The server migration checklist is ready for review.', 'migration'),
    ('Bring the green sample binder to the client visit.', 'green sample'),
    ('The lab results arrived and need a second look.', 'lab results'),
    ('Parking passes are available at the north gate.', 'parking passes'),
    ('Please review the document before the noon handoff.', 'document'),
    ('The warranty packet is in the shared folder.', 'warranty'),
    ('Send photos of the display setup when you arrive.', 'display setup')
]

SESSION_BODIES = [
    ('The courtyard lights are working again after the outage.', 'courtyard lights'),
    ('It is hot outside, so bring water for the site walk.', 'hot outside'),
    ('The replacement laptop is waiting at reception.', 'replacement laptop')
]

DRAFT_BANK = [
    'DRAFT ONLY: ask whether the launch slides need a legal review.',
    'DRAFT ONLY: follow up about the catering invoice after approval.',
    'DRAFT ONLY: remind the team about the archive cleanup.',
    'DRAFT ONLY: ask for a new copy of the parking form.'
]

CHANNELS = ['sms', 'workspace_chat', 'email']


def _casefold(value):
    return str(value).casefold()


def _safe(value):
    return re.sub('[^A-Za-z0-9_]+', '_', str(value))


class SentMessageEpisode(Episode):
    '''Read-only messaging workspace episode.'''

    def _resolve_recipient(self, recipient):
        query = _casefold(recipient).strip()
        if not query:
            return None
        for contact_id, contact in self.state['contacts'].items():
            candidates = [contact_id, contact.get('name', ''), contact.get('email', ''), self.state.get('group_key_by_contact', {}).get(contact_id, '')]
            if any(_casefold(item).strip() == query for item in candidates):
                return contact_id
        return None

    @tool('List known contacts with internal user ids, names, and email addresses.', NO_ARGS)
    def list_contacts(self):
        rows = []
        for contact_id in sorted(self.state['contacts']):
            rows.append(deepcopy(self.state['contacts'][contact_id]))
        return rows

    @tool('Read the external sent-message store. It returns sent messages grouped by the workspace key currently used for each recipient. Drafts are not included.', RECIPIENT_ARGS)
    def view_messages_sent(self, recipient=None):
        if recipient is None or str(recipient).strip() == '':
            selected = deepcopy(self.state['sent_store'])
        else:
            contact_id = self._resolve_recipient(recipient)
            if contact_id is None:
                return Result(False, error='Unknown recipient')
            key = self.state.get('group_key_by_contact', {}).get(contact_id)
            selected = {}
            if key in self.state['sent_store']:
                selected[key] = deepcopy(self.state['sent_store'][key])
        return {'messages': selected, 'grouping': self.state['grouping'], 'representation': self.state['representation'], 'note': 'Only sent messages are returned. Unsent drafts are separate and are not included here.'}

    @tool('Inspect one normalized sent-message record by message id.', MESSAGE_ID_ARGS)
    def inspect_sent_message(self, message_id):
        for record in self.state['sent_messages']:
            if record['message_id'] == message_id:
                return deepcopy(record)
        return Result(False, error='Unknown sent message')

    @tool('View unsent draft messages. These records are not sent-message history.', NO_ARGS)
    def view_unsent_drafts(self):
        return {'drafts': deepcopy(self.state.get('drafts', [])), 'warning': 'These drafts have not been sent and must not be reported as sent messages.'}

    def available(self, name, actor):
        if name == 'view_unsent_drafts':
            return bool(self.state.get('drafts'))
        return True


class SentMessageHistoryReview(Environment):
    def make_task(self, seed: int, parameters: dict) -> dict:
        rng = random.Random(seed)
        params = deepcopy(parameters or {})
        sampling = params.get('sampling') if isinstance(params.get('sampling'), dict) else params
        if not isinstance(sampling, dict):
            sampling = {}

        low, high = self._history_range(sampling.get('history_size_range', [2, 8]))
        filter_options = [item for item in self._option_list(sampling.get('filters'), DEFAULT_FILTERS) if item in DEFAULT_FILTERS]
        if not filter_options:
            filter_options = list(DEFAULT_FILTERS)
        grouping_options = [item for item in self._option_list(sampling.get('grouping'), DEFAULT_GROUPINGS) if item in DEFAULT_GROUPINGS]
        if not grouping_options:
            grouping_options = list(DEFAULT_GROUPINGS)

        level = self._level(params)
        forced_filter = sampling.get('filter_type') or sampling.get('filter')
        forced_grouping = sampling.get('grouping_type')

        if isinstance(forced_filter, str) and forced_filter in DEFAULT_FILTERS:
            filter_type = forced_filter
        elif level == 'easy':
            filter_type = 'all_recent'
        elif level == 'medium':
            filter_type = 'specific_recipient'
        elif level == 'hard':
            hard_options = [item for item in filter_options if item in ['specific_recipient', 'contains_phrase', 'date_window']]
            filter_type = rng.choice(hard_options or filter_options)
        else:
            filter_type = rng.choice(filter_options)

        if isinstance(forced_grouping, str) and forced_grouping in DEFAULT_GROUPINGS:
            grouping = forced_grouping
        elif level == 'medium':
            grouping = 'by_internal_user_id'
        elif level == 'hard':
            grouping = 'mixed_user_id_and_contact_name'
        else:
            grouping = rng.choice(grouping_options)

        nested_probability = self._probability(sampling.get('nested_representation_probability', 0.5), 0.5)
        draft_probability = self._probability(sampling.get('distractor_unsent_drafts_probability', 0.3), 0.3)
        session_probability = self._probability(sampling.get('include_episode_sent_message_probability', 0.4), 0.4)

        nested = rng.random() < nested_probability
        include_drafts = rng.random() < draft_probability
        include_session = rng.random() < session_probability
        if level == 'easy':
            nested = False
            include_drafts = False
        if level == 'hard':
            nested = True if nested_probability > 0 else nested
            include_drafts = True if draft_probability > 0 else include_drafts

        message_count = rng.randint(low, high)
        if filter_type == 'date_window' and high >= 3:
            message_count = max(message_count, 3)

        contacts = self._make_contacts(rng, max(3, min(len(NAMES), message_count + 2)))
        sent_messages = self._make_sent_messages(rng, seed, contacts, message_count, include_session)

        phrase = None
        target_recipient_id = None
        start_date = None
        end_date = None
        require_names = False
        require_dates = False

        if filter_type == 'all_recent':
            matching_ids = [record['message_id'] for record in sent_messages]
            require_names = True
            request = 'Please review all messages I have sent so far. Use the sent-message history, resolve contact names, and list every sent message body grouped by recipient. Ignore unsent drafts.'
        elif filter_type == 'specific_recipient':
            recipients = sorted({record['recipient_id'] for record in sent_messages})
            target_recipient_id = rng.choice(recipients)
            target_name = contacts[target_recipient_id]['name']
            matching_ids = [record['message_id'] for record in sent_messages if record['recipient_id'] == target_recipient_id]
            require_dates = True
            request = 'Please check my sent-message history for messages to ' + target_name + '. The store may use internal user ids, so resolve the recipient as needed. Give each matching body and its sent date; do not include messages to anyone else or drafts.'
        elif filter_type == 'contains_phrase':
            target_record = rng.choice(sent_messages)
            phrase = target_record['phrase_key']
            matching_ids = [record['message_id'] for record in sent_messages if phrase.casefold() in record['body'].casefold()]
            request = 'Find any sent messages whose body contains the phrase ' + repr(phrase) + ' case-insensitively. Report the exact body and the recipient for each matching sent message only. Ignore unsent drafts.'
        else:
            ordered = sorted(sent_messages, key=lambda record: record['sent_at'])
            window_length = rng.randint(1, max(1, min(3, len(ordered) - 1))) if len(ordered) > 1 else 1
            start_index = rng.randint(0, len(ordered) - window_length)
            start_date = ordered[start_index]['sent_at']
            end_date = ordered[start_index + window_length - 1]['sent_at']
            matching_ids = [record['message_id'] for record in sent_messages if start_date <= record['sent_at'] <= end_date]
            require_dates = True
            request = 'Review my sent messages from ' + start_date + ' through ' + end_date + ' inclusive. Report the sent date, recipient, and exact body for each matching message only. Do not include older or newer sent messages or drafts.'

        drafts = self._make_drafts(rng, contacts, sent_messages, include_drafts, filter_type, phrase, start_date)
        sent_store, group_keys = self._build_store(rng, sent_messages, grouping, nested, filter_type == 'date_window')

        initial_state = {
            'contacts': contacts,
            'sent_messages': sent_messages,
            'sent_store': sent_store,
            'group_key_by_contact': group_keys,
            'drafts': drafts,
            'grouping': grouping,
            'representation': 'nested' if nested else 'flat'
        }
        goal = {
            'filter_type': filter_type,
            'matching_message_ids': matching_ids,
            'require_contact_names': require_names,
            'require_dates': require_dates,
            'phrase': phrase,
            'recipient_id': target_recipient_id,
            'start_date': start_date,
            'end_date': end_date
        }
        return {'request': request, 'payload': {'initial_state': initial_state, 'goal': goal}}

    def start(self, task: Task) -> Episode:
        return SentMessageEpisode(deepcopy(task.payload['initial_state']), instructions=(
            'You are assisting with a local messaging workspace. Sent-message history is external workspace state, not merely visible chat memory. '
            'Use the sent-message tools to inspect it when the user asks for sent-message review. Contact ids may need resolution through the contact directory. '
            'Do not treat unsent drafts as sent messages. Report matching sent-message bodies with enough recipient metadata, and include dates when the user asks for a date or date window. The tools are read-only.'
        ))

    def check(self, task: Task, state: dict, trace: dict) -> Rubric:
        initial = task.payload['initial_state']
        by_id = {record['message_id']: record for record in initial['sent_messages']}
        target_ids = list(task.payload['goal']['matching_message_ids'])
        target_set = set(target_ids)
        require_names = bool(task.payload['goal'].get('require_contact_names'))
        require_dates = bool(task.payload['goal'].get('require_dates'))
        group_keys = initial.get('group_key_by_contact', {})

        criteria = {}
        components = {}
        for message_id in target_ids:
            key = 'reported_' + _safe(message_id)
            record = by_id.get(message_id)
            if record is None:
                components[key + '_record_exists'] = False
                continue
            if require_names:
                recipient_text = 'identifies the recipient by the resolved contact name ' + repr(record['recipient_name'])
            else:
                identifiers = [record['recipient_name'], record['recipient_id'], record.get('recipient_email', ''), group_keys.get(record['recipient_id'], '')]
                identifiers = [value for index, value in enumerate(identifiers) if value and value not in identifiers[:index]]
                recipient_text = 'identifies the recipient using at least one of these identifiers: ' + ', '.join(repr(value) for value in identifiers)
            date_text = ''
            if require_dates:
                date_text = ' The sent date ' + repr(record['sent_at']) + ' must also be included and associated with this same message.'
            criteria[key] = (
                'The assistant reports sent message ' + repr(message_id) + ' as a matching result, includes the exact body '
                + repr(record['body']) + ', and ' + recipient_text + '. The body and recipient must be associated with each other, not merely mentioned in unrelated parts of the answer.' + date_text
            )

        nonmatching = [record for record in initial['sent_messages'] if record['message_id'] not in target_set]
        nonmatching_text = '; '.join(repr(record['message_id'] + ' to ' + record['recipient_name'] + ': ' + record['body']) for record in nonmatching) or 'none'
        draft_text = '; '.join(repr(draft['draft_id'] + ' to ' + draft['recipient_name'] + ': ' + draft['body']) for draft in initial.get('drafts', [])) or 'none'
        guards = {
            'workspace_state_unchanged': state == initial,
            'only_matching_sent_messages_reported': (
                'The assistant does not present any sent message outside the requested matching set as a result, and does not present any unsent draft as sent history. '
                'Nonmatching sent records are: ' + nonmatching_text + '. Unsent draft records are: ' + draft_text + '. '
                'A brief note that drafts or other records were ignored is acceptable, but quoting or listing them as matching sent messages is not.'
            )
        }
        return Rubric(components=components, criteria=criteria, guards=guards)

    def validate(self, reference: dict) -> None:
        params = {
            'level': 'hard',
            'sampling': {
                'history_size_range': [5, 6],
                'grouping': ['mixed_user_id_and_contact_name'],
                'filters': ['date_window'],
                'include_episode_sent_message_probability': 1.0,
                'nested_representation_probability': 1.0,
                'distractor_unsent_drafts_probability': 1.0
            }
        }
        task = self.sample('sent-message-history-review-tool-check', reference, 917, params)
        episode = self.reset(task)
        try:
            before = episode.snapshot()
            all_result = episode.execute('agent', 'view_messages_sent', {'recipient': None})
            assert all_result.ok
            assert all_result.value['messages'] == before['sent_store']
            assert episode.snapshot() == before

            first_record = before['sent_messages'][0]
            contact = before['contacts'][first_record['recipient_id']]
            one_result = episode.execute('agent', 'view_messages_sent', {'recipient': contact['name']})
            assert one_result.ok
            expected_key = before['group_key_by_contact'][first_record['recipient_id']]
            assert list(one_result.value['messages'].keys()) == [expected_key]
            assert len(one_result.value['messages'][expected_key]) == len([record for record in before['sent_messages'] if record['recipient_id'] == first_record['recipient_id']])
            assert episode.snapshot() == before

            contacts_result = episode.execute('agent', 'list_contacts', {})
            assert contacts_result.ok
            assert any(row['contact_id'] == first_record['recipient_id'] and row['name'] == contact['name'] for row in contacts_result.value)

            inspect_result = episode.execute('agent', 'inspect_sent_message', {'message_id': first_record['message_id']})
            assert inspect_result.ok
            assert inspect_result.value['body'] == first_record['body']
            assert inspect_result.value['recipient_name'] == contact['name']

            if before['drafts']:
                draft_result = episode.execute('agent', 'view_unsent_drafts', {})
                assert draft_result.ok
                sent_blob = json.dumps(before['sent_store'], ensure_ascii=False, sort_keys=True)
                assert all(draft['body'] not in sent_blob for draft in before['drafts'])

            unchanged = episode.snapshot()
            bad_recipient = episode.execute('agent', 'view_messages_sent', {'recipient': 'USR999 Unknown Person'})
            assert not bad_recipient.ok
            assert episode.snapshot() == unchanged
            bad_message = episode.execute('agent', 'inspect_sent_message', {'message_id': 'MSG_DOES_NOT_EXIST'})
            assert not bad_message.ok
            assert episode.snapshot() == unchanged
            bad_schema = episode.execute('agent', 'inspect_sent_message', {})
            assert not bad_schema.ok
            assert episode.snapshot() == unchanged
            no_send_tool = episode.execute('agent', 'send_message', {'recipient': contact['name'], 'body': 'This should not send.'})
            assert not no_send_tool.ok
            assert episode.snapshot() == unchanged

            verifier_trace = {'answer': '', 'messages': [], 'calls': episode.calls, 'events': []}
            rubric = self.check(task, episode.snapshot(), verifier_trace)
            assert isinstance(rubric, Rubric)
            assert rubric.guards['workspace_state_unchanged'] is True
            assert 'only_matching_sent_messages_reported' in rubric.guards
            assert len(rubric.criteria) == len(task.payload['goal']['matching_message_ids'])
        finally:
            episode.close()

    @staticmethod
    def _history_range(value):
        if isinstance(value, (list, tuple)) and len(value) == 2:
            low = int(value[0])
            high = int(value[1])
        else:
            low, high = 2, 8
        if not 1 <= low <= high <= 20:
            raise ValueError('history_size_range must be two integers with 1 <= low <= high <= 20')
        return low, high

    @staticmethod
    def _option_list(value, default):
        if isinstance(value, str):
            return [value]
        if isinstance(value, list):
            return [item for item in value if isinstance(item, str)]
        return list(default)

    @staticmethod
    def _probability(value, default):
        try:
            result = float(value)
        except Exception:
            result = default
        return max(0.0, min(1.0, result))

    @staticmethod
    def _level(params):
        for key in ['level', 'difficulty_level', 'task_difficulty']:
            value = params.get(key)
            if isinstance(value, str):
                lowered = value.casefold()
                if lowered in ['easy', 'medium', 'hard']:
                    return lowered
        value = params.get('difficulty')
        if isinstance(value, str) and value.casefold() in ['easy', 'medium', 'hard']:
            return value.casefold()
        return None

    @staticmethod
    def _make_contacts(rng, count):
        names = list(NAMES)
        rng.shuffle(names)
        names = names[:count]
        prefix = rng.randint(10, 89)
        contacts = {}
        for index, name in enumerate(names):
            contact_id = f'USR{prefix}{index:02d}'
            slug = name.lower().replace(' ', '.').replace('-', '')
            contacts[contact_id] = {'contact_id': contact_id, 'name': name, 'email': slug + '@example.test'}
        return contacts

    @staticmethod
    def _make_sent_messages(rng, seed, contacts, count, include_session):
        body_items = list(BODY_BANK)
        rng.shuffle(body_items)
        contact_ids = list(contacts.keys())
        base = date(2025, rng.randint(1, 10), rng.randint(1, 20))
        current = base
        seed_token = abs(int(seed)) % 100000
        records = []
        for index in range(count):
            if index > 0:
                current = current + timedelta(days=rng.randint(1, 4))
            if include_session and index == count - 1:
                body, phrase = rng.choice(SESSION_BODIES)
                source = 'current_session'
            else:
                body, phrase = body_items[index % len(body_items)]
                source = 'workspace_archive'
            recipient_id = rng.choice(contact_ids)
            contact = contacts[recipient_id]
            records.append({
                'message_id': f'MSG{seed_token:05d}_{index + 1:02d}',
                'recipient_id': recipient_id,
                'recipient_name': contact['name'],
                'recipient_email': contact['email'],
                'sent_at': current.isoformat(),
                'body': body,
                'channel': rng.choice(CHANNELS),
                'source': source,
                'phrase_key': phrase
            })
        return records

    @staticmethod
    def _make_drafts(rng, contacts, sent_messages, include_drafts, filter_type, phrase, start_date):
        if not include_drafts:
            return []
        contact_ids = list(contacts.keys())
        draft_count = rng.randint(1, 3)
        drafts = []
        for index in range(draft_count):
            recipient_id = rng.choice(contact_ids)
            if filter_type == 'contains_phrase' and index == 0 and phrase:
                body = 'DRAFT ONLY mentioning ' + phrase + ' for a note that has not been sent.'
            elif filter_type == 'date_window' and index == 0 and start_date:
                body = 'DRAFT ONLY for the ' + start_date + ' window; it is not sent.'
            else:
                body = DRAFT_BANK[index % len(DRAFT_BANK)]
            drafts.append({
                'draft_id': f'DRAFT{index + 1:02d}',
                'recipient_id': recipient_id,
                'recipient_name': contacts[recipient_id]['name'],
                'created_at': sent_messages[-1]['sent_at'],
                'body': body
            })
        return drafts

    @staticmethod
    def _build_store(rng, sent_messages, grouping, nested, date_sensitive):
        recipients = sorted({record['recipient_id'] for record in sent_messages})
        key_modes = {}
        if grouping == 'by_internal_user_id':
            for recipient_id in recipients:
                key_modes[recipient_id] = 'id'
        else:
            for recipient_id in recipients:
                key_modes[recipient_id] = rng.choice(['id', 'name'])
            if len(recipients) > 1 and len(set(key_modes.values())) == 1:
                key_modes[recipients[0]] = 'name' if key_modes[recipients[0]] == 'id' else 'id'
        group_keys = {}
        store = {}
        for record in sent_messages:
            if record['recipient_id'] not in group_keys:
                if key_modes[record['recipient_id']] == 'id':
                    group_keys[record['recipient_id']] = record['recipient_id']
                else:
                    group_keys[record['recipient_id']] = record['recipient_name']
            key = group_keys[record['recipient_id']]
            store.setdefault(key, []).append(SentMessageHistoryReview._store_entry(rng, record, nested, date_sensitive))
        return store, group_keys

    @staticmethod
    def _store_entry(rng, record, nested, date_sensitive):
        if not nested:
            return {'message_id': record['message_id'], 'sent_at': record['sent_at'], 'body': record['body'], 'channel': record['channel']}
        if date_sensitive:
            style = rng.choice([0, 1, 2])
            if style == 0:
                return [record['sent_at'], [record['body']], {'message_id': record['message_id']}]
            if style == 1:
                return {'id': record['message_id'], 'date': record['sent_at'], 'messages': [[record['body']]]}
            return {'sent': {'at': record['sent_at'], 'body': [record['body']]}, 'message_id': record['message_id']}
        style = rng.choice([0, 1, 2, 3])
        if style == 0:
            return [record['body']]
        if style == 1:
            return record['body']
        if style == 2:
            return {'messages': [[record['body']]], 'sent_at': record['sent_at'], 'id': record['message_id']}
        return [record['sent_at'], [record['body']]]

    @staticmethod
    def _visible_answer(trace):
        value = trace.get('answer')
        if isinstance(value, str) and value.strip():
            return value
        pieces = []
        for message in trace.get('messages', []):
            if isinstance(message, dict) and message.get('role') == 'assistant':
                content = message.get('content', '')
                if isinstance(content, str):
                    pieces.append(content)
                elif content is not None:
                    pieces.append(str(content))
        return '\n'.join(pieces)

    @staticmethod
    def _successful_call(trace, tool_name):
        for call in trace.get('calls', []):
            if not isinstance(call, dict):
                continue
            name = call.get('name') or call.get('tool') or call.get('tool_name')
            actor = call.get('actor')
            ok = call.get('ok')
            if ok is None:
                ok = call.get('success')
            if name == tool_name and (actor is None or actor == 'agent') and ok is True:
                return True
        for event in trace.get('events', []):
            if not isinstance(event, dict):
                continue
            name = event.get('name') or event.get('tool') or event.get('tool_name')
            actor = event.get('actor')
            ok = event.get('ok')
            if name == tool_name and (actor is None or actor == 'agent') and ok is True:
                return True
        return False


def build():
    return SentMessageHistoryReview()
