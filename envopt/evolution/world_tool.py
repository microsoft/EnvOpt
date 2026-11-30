"""Read-only client for this candidate's controller-owned check/review service."""
import argparse
import json
import os
import urllib.error
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('check', 'review'))
    args = parser.parse_args()
    request = urllib.request.Request(os.environ['ENVOPT_WORLD_TOOL_URL'],
        data=json.dumps({'action': args.action}).encode(),
        headers={'Content-Type': 'application/json',
                 'Authorization': 'Bearer '+os.environ['ENVOPT_WORLD_TOOL_TOKEN']})
    try:
        with urllib.request.urlopen(request, timeout=1500) as response:
            value = json.loads(response.read())
    except urllib.error.HTTPError as error:
        value = json.loads(error.read())
    print(json.dumps(value, ensure_ascii=False, indent=2))
    raise SystemExit(0 if value.get('state') == 'ready' else 1)


if __name__ == '__main__':
    main()
