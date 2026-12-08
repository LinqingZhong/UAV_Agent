"""Start the local fleet service and open both browser pages."""

import json
import threading
import time
import webbrowser
from urllib.request import urlopen

BASE_URL = 'http://127.0.0.1:8770'


def agent_ready():
    try:
        with urlopen(f'{BASE_URL}/api/agent', timeout=1) as response:
            state = json.load(response)
    except (OSError, ValueError):
        return False
    return isinstance(state, dict) and 'sessions' in state and bool(state.get('devices'))


def open_pages():
    opened = True
    for page in ('multi.html', 'agent.html'):
        url = f'{BASE_URL}/{page}'
        if not webbrowser.open_new_tab(url):
            print(f'请手动打开 {url}', flush=True)
            opened = False
    return opened


def wait_for_agent(stopped):
    deadline = time.monotonic() + 20
    while not stopped.is_set() and time.monotonic() < deadline:
        if agent_ready():
            if not stopped.is_set():
                open_pages()
            return
        stopped.wait(0.25)
    if not stopped.is_set():
        print(f'Agent 服务尚未就绪，请查看终端输出和设备清单。{BASE_URL}/agent.html', flush=True)


def main():
    if agent_ready():
        print(f'使用已运行的控制台 {BASE_URL}', flush=True)
        return 0 if open_pages() else 1

    from robot_sdk import fleet

    stopped = threading.Event()
    opener = threading.Thread(target=wait_for_agent, args=(stopped,), daemon=True)
    opener.start()
    try:
        return fleet.main()
    finally:
        stopped.set()


if __name__ == '__main__':
    raise SystemExit(main())
