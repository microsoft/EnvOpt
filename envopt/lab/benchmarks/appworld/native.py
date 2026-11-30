"""Run the official FC agent in one fresh process/world per evaluated task."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from functools import wraps
import json
import multiprocessing
import os
from pathlib import Path
import time
import traceback


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + '\n')
    temporary.replace(path)


def clock():
    return time.clock_gettime(time.CLOCK_MONOTONIC)


def visible(message):
    return {k: deepcopy(message[k]) for k in ('role', 'content', 'tool_calls', 'tool_call_id', 'name')
            if message.get(k) is not None}


def public_message(message):
    """Canonical visible history, including a valid empty reasoning-only turn."""
    result = visible(message)
    if result.get('tool_calls') == []:
        result.pop('tool_calls')
    if result.get('role') == 'assistant' and not result.get('tool_calls') and result.get('content') is None:
        result['content'] = ''
    return result


def run_case(task, cfg, output):
    os.environ['APPWORLD_ROOT'] = cfg['upstream']
    os.environ['OPENAI_API_KEY'] = 'local'
    os.environ['MODEL_SERVER_URL'] = cfg['base_url']
    from appworld import AppWorld
    from appworld_agents.code.simplified.function_calling_agent import SimplifiedFunctionCallingAgent
    from appworld_agents.code.simplified.agent import ExecutionIO
    from openai.resources.chat.completions import Completions

    task_id, category = task['id'], task['split']
    started = clock()
    calls, wire, steps = [], [], []
    retain_raw = cfg.get('retain_raw_api_requests', True)
    project = public_message if cfg.get('message_transport') == 'public_messages_v2' else visible
    directory = Path(output) / 'cases' / task_id
    directory.mkdir(parents=True, exist_ok=True)
    record = {'id': task_id, 'category': category, 'state': 'running', 'calls': calls, 'steps': steps,
              ('wire_requests' if retain_raw else 'request_status'): wire, 'termination': 'unknown',
              'python_hash_seed': os.environ.get('PYTHONHASHSEED')}
    write(directory / 'record.json', record)
    create = Completions.create
    @wraps(create)
    def observed_create(self, *args, **kwargs):
        kwargs['timeout'] = cfg['request_timeout']
        kwargs.update(deepcopy(cfg.get('policy_request', {})))
        if cfg.get('request_protocol') == 'single_retry_layer_v1':
            self._client.max_retries = 0
            headers = dict(kwargs.get('extra_headers') or {})
            headers['X-Envopt-Upstream-Timeout'] = str(max(1, cfg['request_timeout'] - 10))
            kwargs['extra_headers'] = headers
        if cfg.get('message_transport') == 'public_messages_v2':
            kwargs['messages'] = [public_message(m) for m in kwargs['messages']]
        event = {'request': {k: deepcopy(v) for k, v in kwargs.items()
                 if k in ('model', 'messages', 'tools', 'tool_choice', 'temperature', 'top_p', 'max_tokens',
                          'max_completion_tokens', 'seed', 'parallel_tool_calls', 'extra_body')}} if retain_raw else {}
        wire.append(event)
        when = clock()
        try:
            response = create(self, *args, **kwargs)
            if retain_raw:
                event['response'] = response.model_dump(mode='json')
            if cfg.get('message_transport') == 'public_messages_v2':
                response = deepcopy(response)
                for choice in response.choices:
                    cls = type(choice.message)
                    choice.message = cls.model_validate(public_message(choice.message.model_dump(mode='json')))
            return response
        except Exception as error:
            event['error_type'], event['error'] = type(error).__name__, str(error)
            event['http_status'] = getattr(error, 'status_code', None)
            raise
        finally:
            event['seconds'] = clock()-when
            if cfg.get('request_protocol') == 'single_retry_layer_v1':
                write(directory / 'record.json', record)
    Completions.create = observed_create

    prompts = Path(cfg['upstream']) / 'experiments/prompts'
    model = {'name': cfg['model'], 'client_name': 'openai', 'api_type': 'chat_completions',
             'api_key': 'local', 'base_url': cfg['base_url'], 'use_cache': False,
             'temperature': cfg['temperature'], 'top_p': cfg['top_p'], 'seed': cfg['seed'],
             'max_tokens': cfg['max_tokens'],
             'max_retries': cfg['max_retries'], 'retry_after_n_seconds': 2,
             'cost_per_token': {'input_cache_miss': 0.0, 'input_cache_hit': 0.0, 'input_cache_write': 0.0, 'output': 0.0}}
    try:
        agent = SimplifiedFunctionCallingAgent(
            model_config={**model, 'tool_choice': 'auto', 'parallel_tool_calls': True},
            api_predictor_config={'mode': 'predicted', 'model_config': model,
                'prompt_file_path': str(prompts / 'api_predictor.txt'),
                'demo_task_ids': cfg['demo_task_ids'], 'max_predicted_apis': cfg['max_predicted_apis']},
            prompt_file_path=str(prompts / 'function_calling_agent/instructions.txt'),
            demo_messages_file_path=str(prompts / 'function_calling_agent/demos.json'),
            max_steps=cfg['max_steps'], logger_config={'verbose': False, 'color': False},
            usage_tracker_config={'max_output_tokens_per_task': cfg['max_output_tokens_per_task']},
            appworld_config={'random_seed': cfg['seed']}, log_lm_calls=retain_raw)

        def observe(model_, phase):
            if not retain_raw:
                model_.log_calls_to = lambda *args, **kwargs: None
            original = model_.generate
            @wraps(original)
            def generate(messages, tools=None, **kwargs):
                event = {'phase': phase, 'messages': [project(m) for m in messages],
                         'tools': deepcopy(tools or [])}
                calls.append(event)
                when = clock()
                result = original(messages=messages, tools=tools, **kwargs)
                event.update(response=project(result), seconds=clock()-when)
                if result.get('error'):
                    event['error'] = result['error']
                return result
            model_.generate = generate
        observe(agent.api_predictor.language_model, 'api_selection')
        observe(agent.language_model, 'execution')
        experiment = str((Path(output) / 'worlds').resolve())
        with AppWorld(task_id=task_id, experiment_name=experiment, random_seed=cfg['seed'],
                      include_direct_functions=True, direct_function_separator='__',
                      load_ground_truth=True, ground_truth_mode='minimal') as world:
            agent.initialize(world)
            record['instruction'] = world.task.instruction
            outputs = []
            for _ in range(agent.max_steps):
                agent.step_number += 1
                inputs, usage, status = agent.next_execution_inputs_usage_and_status(outputs)
                if status.failed:
                    if 'context' in status.message.lower() and ('length' in status.message.lower() or 'window' in status.message.lower()):
                        record['termination'] = 'context_limit'
                        break
                    raise RuntimeError('Official agent request failed: ' + status.message)
                values = world.batch_execute([value.content for value in inputs])
                outputs = [ExecutionIO(content=value, metadata=input_.metadata)
                           for input_, value in zip(inputs, values, strict=True)]
                steps.append({'step': agent.step_number,
                              'inputs': [{'content': i.content, 'metadata': i.metadata} for i in inputs],
                              'outputs': [o.content for o in outputs]})
                agent.usage_tracker.add(task_id, usage)
                agent.log_usage()
                if world.task_completed():
                    record['termination'] = 'completed'
                    break
                if agent.usage_tracker.exceeded(task_id):
                    record['termination'] = 'context_limit'
                    break
            else:
                record['termination'] = 'turn_limit'
            tracker = world.evaluate()
            record.update(state='done', passed=tracker.success, reward=float(tracker.success),
                          official_tests=tracker.to_dict(), steps_taken=agent.step_number,
                          selected_tools=deepcopy(getattr(agent, 'functions', [])),
                          final_tool_results=[{'role': 'tool', 'tool_call_id': o.metadata['id'],
                                               'name': o.metadata['function_name'], 'content': o.content}
                                              for o in outputs],
                          world_output=world.output_directory)
    except Exception as error:
        statuses = [event.get('http_status') for event in wire if type(event.get('http_status')) is int]
        retryable = not (isinstance(error, (AttributeError, TypeError)) or any(400 <= status < 500 and status not in (408, 429) for status in statuses))
        record.update(state='failed', error_type=type(error).__name__, error=str(error),
                      traceback=traceback.format_exc(), termination='infrastructure_error', retryable=retryable)
    finally:
        record['seconds'] = clock()-started
        write(directory / 'record.json', record)
    return {'id': task_id, 'state': record['state'], 'seconds': record['seconds'],
            'error': (record.get('error') or '')[:300] or None, 'path': str(directory / 'record.json')}


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--tasks', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if os.environ.get('PYTHONHASHSEED') != str(cfg['seed']):
        raise ValueError('Set PYTHONHASHSEED before starting the native AppWorld process')
    tasks = json.loads(args.tasks.read_text())
    if not tasks or len({t['id'] for t in tasks}) != len(tasks):
        raise ValueError('Need explicit unique task IDs')
    records = []
    with ProcessPoolExecutor(max_workers=cfg['max_concurrent'],
                             mp_context=multiprocessing.get_context('spawn'), max_tasks_per_child=1) as pool:
        pending = {pool.submit(run_case, task, cfg, str(args.out)): task['id'] for task in tasks}
        for future in as_completed(pending):
            result = future.result()
            records.append(result)
            write(args.out / 'progress.json', {'total': len(tasks), 'complete': len(records),
                       'failed': sum(r['state'] != 'done' for r in records)})
            print('APPWORLD', len(records), '/', len(tasks), json.dumps(result), flush=True)
    write(args.out / 'generation.json', {'cases': records})
    if any(r['state'] != 'done' for r in records):
        raise RuntimeError('AppWorld has incomplete/infra cases; do not silently count them as policy failures')


if __name__ == '__main__':
    main()
