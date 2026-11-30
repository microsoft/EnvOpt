"""Request the current Reviewer's single isolated CPU contrast; never edit inputs."""
import json
import os
import sys
import urllib.request


def main():
    code = sys.stdin.read(16001)
    if not code.strip() or len(code) > 16000:
        raise SystemExit('Supply at most 16000 characters of public InteractionProbe code on stdin')
    request = urllib.request.Request(os.environ['ENVOPT_WORLD_TOOL_URL'],
        data=json.dumps({'replay_code': code}).encode(),
        headers={'Content-Type': 'application/json', 'Authorization': 'Bearer '+os.environ['ENVOPT_WORLD_TOOL_TOKEN']})
    with urllib.request.urlopen(request, timeout=50) as response:
        print(response.read().decode())


if __name__ == '__main__':
    main()
