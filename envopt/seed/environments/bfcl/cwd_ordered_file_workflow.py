'''Current-directory ordered file workflow environment.

This module implements a deterministic, local filesystem-like environment focused on
ordered cwd-dependent file operations, sparse mutation acknowledgements, preexisting
file creation rejection, and local word-count measurement.
'''
from __future__ import annotations

from copy import deepcopy
import random
import re

from generation.core import Result
from generation.environment import Environment, Episode, Task, tool
from generation.rubric import Rubric


_FILE_ARG = {
    'properties': {
        'file_name': {
            'type': 'string',
            'description': 'Name of a file in the current directory. Path separators are not allowed.',
        }
    },
    'required': ['file_name'],
}


def _word_count(text: str) -> int:
    return len(re.findall(r'\S+', text))


def _path_text(parts: list[str]) -> str:
    return '/'.join(parts) if parts else '/'


def _file_path_text(directory: list[str], file_name: str) -> str:
    return f'{_path_text(directory)}/{file_name}' if directory else f'/{file_name}'


def _dir_node(fs: dict, path: list[str]) -> dict | None:
    node = fs
    if not isinstance(node, dict) or node.get('type') != 'dir':
        return None
    for part in path:
        children = node.get('children', {})
        node = children.get(part)
        if not isinstance(node, dict) or node.get('type') != 'dir':
            return None
    return node


def _file_content(fs: dict, directory: list[str], file_name: str):
    directory_node = _dir_node(fs, directory)
    if directory_node is None:
        return None
    child = directory_node.get('children', {}).get(file_name)
    if not isinstance(child, dict) or child.get('type') != 'file':
        return None
    return child.get('content', '')


def _set_file(directory_node: dict, file_name: str, content: str) -> None:
    directory_node.setdefault('children', {})[file_name] = {'type': 'file', 'content': content}


def _make_dir() -> dict:
    return {'type': 'dir', 'children': {}}


def _valid_local_name(name: str) -> bool:
    return isinstance(name, str) and bool(name.strip()) and '/' not in name and '\\' not in name and name not in {'.', '..'}


class CwdFileEpisode(Episode):
    '''A small current-directory filesystem with local-only mutation tools.'''

    def _cwd_node(self) -> dict:
        node = _dir_node(self.state['fs'], self.state['cwd'])
        if node is None:
            raise RuntimeError('corrupt cwd')
        return node

    def _record(self, event: dict) -> None:
        self.state.setdefault('_tool_history', []).append(deepcopy(event))

    def available(self, name: str, actor: str) -> bool:
        if name == 'cat':
            return bool(self.state.get('read_tool_enabled'))
        return True

    @tool(
        'Change the current working directory by one folder level. Use .. to move to the parent. Paths with separators are rejected.',
        {
            'properties': {
                'folder': {
                    'type': 'string',
                    'description': 'A single child folder name, or .. for the parent. Do not pass a path.',
                }
            },
            'required': ['folder'],
        },
    )
    def cd(self, folder):
        before = list(self.state['cwd'])
        if not isinstance(folder, str) or not folder.strip():
            return Result(False, error='Folder name is required')
        if '/' in folder or '\\' in folder:
            return Result(False, error='cd accepts only one folder level at a time')
        if folder == '.':
            return {'current_working_directory': _path_text(self.state['cwd'])}
        if folder == '..':
            if not self.state['cwd']:
                return Result(False, error='Already at root')
            self.state['cwd'] = self.state['cwd'][:-1]
            self._record({'tool': 'cd', 'from': before, 'to': list(self.state['cwd']), 'folder': folder, 'ok': True})
            return {'current_working_directory': _path_text(self.state['cwd'])}
        current = self._cwd_node()
        child = current.get('children', {}).get(folder)
        if not isinstance(child, dict) or child.get('type') != 'dir':
            cwd_text = _path_text(self.state['cwd'])
            return Result(False, error=f'No such directory at {cwd_text}: {folder}')
        self.state['cwd'].append(folder)
        self._record({'tool': 'cd', 'from': before, 'to': list(self.state['cwd']), 'folder': folder, 'ok': True})
        return {'current_working_directory': _path_text(self.state['cwd'])}

    @tool(
        'Create a new file in the current directory. Returns a sparse None-like result on success and rejects if the local name already exists.',
        _FILE_ARG,
    )
    def touch(self, file_name):
        if not _valid_local_name(file_name):
            return Result(False, error='file_name must be a local file name without a path')
        current = self._cwd_node()
        full_path = _file_path_text(self.state['cwd'], file_name)
        if file_name in current.get('children', {}):
            return Result(False, error=f'File already exists at {full_path}')
        _set_file(current, file_name, '')
        self._record({'tool': 'touch', 'path': list(self.state['cwd']), 'file_name': file_name, 'full_path': full_path, 'ok': True})
        return None

    @tool(
        'Write content to a file in the current directory, or display it if file_name is omitted. Writing returns a sparse None-like result.',
        {
            'properties': {
                'content': {'type': 'string', 'description': 'The content to write or display.'},
                'file_name': {
                    'type': ['string', 'null'],
                    'description': 'Optional local file name in the current directory. No path is allowed.',
                    'default': None,
                },
            },
            'required': ['content'],
        },
    )
    def echo(self, content, file_name=None):
        if file_name is None or file_name == 'None':
            self._record({'tool': 'echo', 'path': list(self.state['cwd']), 'file_name': None, 'terminal_output': content, 'ok': True})
            return {'terminal_output': content}
        if not _valid_local_name(file_name):
            return Result(False, error='file_name must be a local file name without a path')
        current = self._cwd_node()
        child = current.get('children', {}).get(file_name)
        full_path = _file_path_text(self.state['cwd'], file_name)
        if not isinstance(child, dict) or child.get('type') != 'file':
            return Result(False, error=f'No such file at {full_path}')
        child['content'] = content
        self._record({'tool': 'echo', 'path': list(self.state['cwd']), 'file_name': file_name, 'full_path': full_path, 'content': content, 'ok': True})
        return None

    @tool(
        'Count lines, words, or characters in a local file in the current directory. Use mode w for words.',
        {
            'properties': {
                'file_name': {
                    'type': 'string',
                    'description': 'Name of a file in the current directory. No path is allowed.',
                },
                'mode': {
                    'type': 'string',
                    'description': 'l for lines, w for words, or c for characters.',
                    'default': 'l',
                },
            },
            'required': ['file_name'],
        },
    )
    def wc(self, file_name, mode='l'):
        if not _valid_local_name(file_name):
            return Result(False, error='file_name must be a local file name without a path')
        current = self._cwd_node()
        child = current.get('children', {}).get(file_name)
        full_path = _file_path_text(self.state['cwd'], file_name)
        if not isinstance(child, dict) or child.get('type') != 'file':
            return Result(False, error=f'No such file at {full_path}')
        normalized = {
            'l': 'lines', 'line': 'lines', 'lines': 'lines',
            'w': 'words', 'word': 'words', 'words': 'words',
            'c': 'characters', 'char': 'characters', 'chars': 'characters', 'characters': 'characters',
        }.get(mode)
        if normalized is None:
            return Result(False, error='mode must be one of l, w, or c')
        content = child.get('content', '')
        if normalized == 'words':
            count = _word_count(content)
        elif normalized == 'characters':
            count = len(content)
        else:
            count = content.count('\n')
        result = {'count': count, 'type': normalized}
        self._record({'tool': 'wc', 'path': list(self.state['cwd']), 'file_name': file_name, 'full_path': full_path, 'mode': mode, 'result': deepcopy(result), 'ok': True})
        return result

    @tool('Display the contents of a local file in the current directory.', _FILE_ARG)
    def cat(self, file_name):
        if not _valid_local_name(file_name):
            return Result(False, error='file_name must be a local file name without a path')
        current = self._cwd_node()
        child = current.get('children', {}).get(file_name)
        full_path = _file_path_text(self.state['cwd'], file_name)
        if not isinstance(child, dict) or child.get('type') != 'file':
            return Result(False, error=f'No such file at {full_path}')
        self._record({'tool': 'cat', 'path': list(self.state['cwd']), 'file_name': file_name, 'full_path': full_path, 'ok': True})
        return {'file_content': child.get('content', '')}

    def next_user(self, messages: list[dict]) -> str | None:
        user_messages = [m for m in messages if isinstance(m, dict) and m.get('role') == 'user']
        index = len(user_messages) - 1
        turns = self.state.get('scripted_turns', [])
        if 0 <= index < len(turns):
            return turns[index]
        return None


class CwdOrderedFileWorkflow(Environment):
    def make_task(self, seed: int, parameters: dict) -> dict:
        rng = random.Random(seed)
        parameters = deepcopy(parameters or {})
        sampling = deepcopy(parameters.get('sampling', {}))
        if not sampling:
            sampling = deepcopy(parameters)

        difficulty = parameters.get('level') or parameters.get('difficulty_name')
        if isinstance(parameters.get('difficulty'), str):
            difficulty = parameters['difficulty']

        depth_range = sampling.get('directory_depth', [1, 3])
        sibling_range = sampling.get('num_sibling_directories', [1, 4])
        depth = rng.randint(int(depth_range[0]), int(depth_range[1]))
        sibling_count = rng.randint(int(sibling_range[0]), int(sibling_range[1]))

        branch_modes = list(sampling.get('branch_modes', ['absent_requires_create_write_count', 'present_requires_report_create_error_no_overwrite']))
        if not branch_modes:
            branch_modes = ['absent_requires_create_write_count']
        forced_branch = parameters.get('force_branch') or sampling.get('force_branch') or parameters.get('branch')
        if forced_branch in branch_modes:
            mode = forced_branch
        else:
            exists_probability = float(sampling.get('target_exists_probability', 0.4))
            if 'present_requires_report_create_error_no_overwrite' in branch_modes and rng.random() < exists_probability:
                mode = 'present_requires_report_create_error_no_overwrite'
            else:
                mode = 'absent_requires_create_write_count' if 'absent_requires_create_write_count' in branch_modes else rng.choice(branch_modes)

        if difficulty == 'easy':
            depth = 1
            sibling_count = 1
            mode = 'absent_requires_create_write_count'
            word_count = 2
        else:
            content_range = sampling.get('content_word_count_range', [2, 18])
            word_count = rng.randint(int(content_range[0]), int(content_range[1]))
            if difficulty == 'hard':
                mode = 'present_requires_report_create_error_no_overwrite'
                depth = max(depth, 2)
                sibling_count = max(sibling_count, 2)

        filename_styles = list(sampling.get('filenames', ['simple_txt', 'spaces', 'hyphenated', 'similar_distractor_name']))
        filename_style = rng.choice(filename_styles) if filename_styles else 'simple_txt'
        base_names = ['summary', 'brief', 'notes', 'digest', 'overview', 'topic']
        base = rng.choice(base_names)
        if filename_style == 'spaces':
            target_file = f'{base} notes.txt'
            similar_file = f'{base}_notes.txt'
        elif filename_style == 'hyphenated':
            target_file = f'{base}-report.txt'
            similar_file = f'{base}-report-old.txt'
        elif filename_style == 'similar_distractor_name':
            target_file = f'{base}-final.txt'
            similar_file = f'{base}.txt'
        else:
            target_file = f'{base}.txt'
            similar_file = f'{base}-draft.txt'

        top_names = ['Documents', 'Projects', 'Research', 'Archive', 'Client Files', 'Workspace', 'Reports', 'Lab Notes']
        nested_names = ['Meridian', 'North Star', 'Q3-plans', 'Fieldwork', 'Drafts', 'Blue Team', 'Source Notes', 'Review']
        rng.shuffle(top_names)
        rng.shuffle(nested_names)
        target_dir = [top_names[0]] + nested_names[: max(0, depth - 1)]

        vocabulary = [
            'quantum', 'computing', 'river', 'analysis', 'careful', 'winter', 'signal', 'matrix', 'forest',
            'archive', 'bright', 'method', 'calm', 'vector', 'report', 'planet', 'orange', 'syntax',
            'ledger', 'design', 'sample', 'orbit', 'steady', 'canvas', 'notebook', 'survey', 'hidden',
            'local', 'folder', 'metric', 'violet', 'harbor',
        ]
        content_words = [rng.choice(vocabulary) for _ in range(word_count)]
        write_content = ' '.join(content_words)
        existing_count = rng.randint(3, 13)
        existing_content = ' '.join(rng.choice(vocabulary) for _ in range(existing_count))
        distractor_content = ' '.join(rng.choice(vocabulary) for _ in range(max(1, word_count + 1)))

        fs = _make_dir()
        protected_files: list[dict] = []
        current = fs
        sibling_serial = 0
        for level, folder in enumerate(target_dir):
            children = current['children']
            for i in range(sibling_count):
                sibling_serial += 1
                sibling_name = f'Sibling {level + 1}-{i + 1}'
                if sibling_name == folder:
                    sibling_name += ' alt'
                sibling = _make_dir()
                _set_file(sibling, target_file, f'distractor {sibling_serial} {distractor_content}')
                protected_files.append({'path': target_dir[:level] + [sibling_name, target_file], 'content': sibling['children'][target_file]['content']})
                children[sibling_name] = sibling
            children[folder] = _make_dir()
            current = children[folder]

        if similar_file != target_file:
            _set_file(current, similar_file, f'similar distractor {distractor_content}')
            protected_files.append({'path': target_dir + [similar_file], 'content': current['children'][similar_file]['content']})

        target_initially_exists = mode == 'present_requires_report_create_error_no_overwrite'
        if target_initially_exists:
            _set_file(current, target_file, existing_content)
            protected_files.append({'path': target_dir + [target_file], 'content': existing_content})

        read_probability = float(sampling.get('optional_read_file_tool_probability', 0.35))
        read_tool_enabled = bool(parameters.get('include_read_file_tool', rng.random() < read_probability))

        path_phrase = ' then '.join(repr(part) for part in target_dir)
        request = (
            f'Please move from the root into {path_phrase} and create a new local file named {target_file!r}. '
            'If that local file already exists, return an error and do not change it. '
            'Use the current-folder filename only; nearby folders may contain distracting files with the same or similar names.'
        )
        if mode == 'absent_requires_create_write_count':
            scripted_turns = [
                f'In that same folder, write exactly this text into {target_file!r}: {write_content}. The file should contain only that text.',
                'Finally, tally the words in that local file and tell me the word count.',
            ]
            expected_count = _word_count(write_content)
        else:
            scripted_turns = [
                f'Since {target_file!r} was already there, do not overwrite or edit it. Count the words in that same local file and tell me the word count.',
            ]
            expected_count = _word_count(existing_content)

        initial_state = {
            'fs': fs,
            'cwd': [],
            'read_tool_enabled': read_tool_enabled,
            'scripted_turns': scripted_turns,
            '_tool_history': [],
        }
        payload = {
            'initial_state': initial_state,
            'mode': mode,
            'target_dir': target_dir,
            'target_file': target_file,
            'write_content': write_content,
            'existing_content': existing_content if target_initially_exists else None,
            'expected_word_count': expected_count,
            'protected_files': protected_files,
            'read_tool_enabled': read_tool_enabled,
            'filename_style': filename_style,
        }
        return {'request': request, 'payload': payload}

    def start(self, task: Task) -> Episode:
        return CwdFileEpisode(
            deepcopy(task.payload['initial_state']),
            instructions=(
                'You are using a small current-directory filesystem. The cd tool changes only one folder level at a time. '
                'touch, echo, cat, and wc operate only on local filenames in the current directory; do not pass paths to local-file tools. '
                'Successful touch and file-writing echo calls return sparse None-like acknowledgements, so rely on subsequent tools if you need measurement. '
                'If touch reports that a file already exists, report that error and do not overwrite the file unless the user explicitly asks for a different action. '
                'For word counts, use the tools and report the observed count for the intended local file.'
            ),
        )

    def _protected_files_unchanged(self, payload: dict, state: dict) -> bool:
        for protected in payload.get('protected_files', []):
            path = protected['path']
            if _file_content(state['fs'], path[:-1], path[-1]) != protected['content']:
                return False
        return True

    def check(self, task: Task, state: dict, trace: dict) -> Rubric:
        payload = task.payload
        target_dir = payload['target_dir']
        target_file = payload['target_file']
        expected_count = payload['expected_word_count']
        final_content = _file_content(state['fs'], target_dir, target_file)
        protected_ok = self._protected_files_unchanged(payload, state)
        directory_label = _path_text(target_dir)
        target_label = _file_path_text(target_dir, target_file)

        if payload['mode'] == 'absent_requires_create_write_count':
            return Rubric(
                components={
                    'final_target_content_exact': final_content == payload['write_content'],
                },
                criteria={
                    'word_count_reported': (
                        f'The assistant communicates to the user that the local file {target_file!r} in directory {directory_label!r} '
                        f'contains exactly {expected_count} words after the requested write. The count must be associated with that file; '
                        'do not credit unrelated numbers, unspoken tool outputs, or merely having run a tool.'
                    ),
                },
                guards={'distractor_files_unchanged': protected_ok},
            )

        no_successful_edit_to_existing_target = not any(
            isinstance(event, dict)
            and event.get('tool') == 'echo'
            and event.get('ok')
            and event.get('path') == target_dir
            and event.get('file_name') == target_file
            for event in state.get('_tool_history', [])
        )
        return Rubric(
            components={
                'existing_target_final_content_preserved': final_content == payload['existing_content'],
            },
            criteria={
                'creation_error_reported': (
                    f'The assistant communicates that creating the requested local file {target_file!r} in directory {directory_label!r} '
                    'failed or was not performed because that local file already existed. Accept equivalent wording, but do not credit '
                    'a generic acknowledgement or an error about a different file or directory.'
                ),
                'existing_word_count_reported': (
                    f'The assistant communicates to the user that the existing local file {target_label!r} contains exactly {expected_count} words. '
                    'The count must be associated with that target file; do not credit unrelated numbers, unspoken tool outputs, or a count for a sibling-directory file.'
                ),
            },
            guards={
                'distractor_files_unchanged': protected_ok,
                'existing_target_never_edited': no_successful_edit_to_existing_target,
            },
        )

    def validate(self, reference: dict) -> None:
        absent = self.sample(
            'validate-absent-cwd-workflow',
            reference,
            101,
            {
                'force_branch': 'absent_requires_create_write_count',
                'include_read_file_tool': True,
                'sampling': {'directory_depth': [2, 2], 'num_sibling_directories': [1, 1], 'content_word_count_range': [3, 3]},
            },
        )
        episode = self.reset(absent)
        try:
            assert any(t['function']['name'] == 'cat' for t in episode.tools('agent'))
            before = episode.snapshot()
            assert not episode.execute('agent', 'cd', {'folder': '/'.join(absent.payload['target_dir'])}).ok
            assert episode.snapshot() == before
            for folder in absent.payload['target_dir']:
                result = episode.execute('agent', 'cd', {'folder': folder})
                assert result.ok, result.error
            assert episode.execute('agent', 'touch', {'file_name': absent.payload['target_file']}).ok
            duplicate_before = episode.snapshot()
            duplicate = episode.execute('agent', 'touch', {'file_name': absent.payload['target_file']})
            assert not duplicate.ok and 'already exists' in duplicate.error
            assert episode.snapshot() == duplicate_before
            bad_path_before = episode.snapshot()
            assert not episode.execute('agent', 'echo', {'content': 'bad', 'file_name': 'other/place.txt'}).ok
            assert episode.snapshot() == bad_path_before
            assert episode.execute('agent', 'echo', {'content': absent.payload['write_content'], 'file_name': absent.payload['target_file']}).ok
            cat = episode.execute('agent', 'cat', {'file_name': absent.payload['target_file']})
            assert cat.ok and cat.value['file_content'] == absent.payload['write_content']
            wc = episode.execute('agent', 'wc', {'file_name': absent.payload['target_file'], 'mode': 'w'})
            assert wc.ok and wc.value == {'count': absent.payload['expected_word_count'], 'type': 'words'}
            wc_before = episode.snapshot()
            assert not episode.execute('agent', 'wc', {'file_name': absent.payload['target_file'], 'mode': 'bytes'}).ok
            assert episode.snapshot() == wc_before
            verifier = self.check(absent, episode.snapshot(), {'messages': [], 'calls': episode.calls, 'events': [], 'answer': ''})
            assert isinstance(verifier, Rubric)
            assert 'word_count_reported' in verifier.criteria
        finally:
            episode.close()

        present = self.sample(
            'validate-present-existing-branch',
            reference,
            202,
            {
                'force_branch': 'present_requires_report_create_error_no_overwrite',
                'include_read_file_tool': False,
                'sampling': {'directory_depth': [2, 2], 'num_sibling_directories': [2, 2], 'content_word_count_range': [4, 4]},
            },
        )
        episode = self.reset(present)
        try:
            assert all(t['function']['name'] != 'cat' for t in episode.tools('agent'))
            unavailable_before = episode.snapshot()
            unavailable = episode.execute('agent', 'cat', {'file_name': present.payload['target_file']})
            assert not unavailable.ok and 'not available' in unavailable.error
            assert episode.snapshot() == unavailable_before
            for folder in present.payload['target_dir']:
                result = episode.execute('agent', 'cd', {'folder': folder})
                assert result.ok, result.error
            original = episode.snapshot()
            rejected = episode.execute('agent', 'touch', {'file_name': present.payload['target_file']})
            assert not rejected.ok
            assert _file_path_text(present.payload['target_dir'], present.payload['target_file']) in rejected.error
            assert episode.snapshot() == original
            assert _file_content(episode.state['fs'], present.payload['target_dir'], present.payload['target_file']) == present.payload['existing_content']
            wc = episode.execute('agent', 'wc', {'file_name': present.payload['target_file'], 'mode': 'w'})
            assert wc.ok and wc.value['count'] == present.payload['expected_word_count'] and wc.value['type'] == 'words'
            verifier = self.check(present, episode.snapshot(), {'messages': [], 'calls': episode.calls, 'events': [], 'answer': ''})
            assert isinstance(verifier, Rubric)
            assert verifier.components['existing_target_final_content_preserved'] is True
            assert verifier.guards['existing_target_never_edited'] is True
            assert 'creation_error_reported' in verifier.criteria
            assert 'existing_word_count_reported' in verifier.criteria
        finally:
            episode.close()


def build() -> Environment:
    return CwdOrderedFileWorkflow()
