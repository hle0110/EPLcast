import datetime
import glob
import html
import json
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leagues import LEAGUES, LEAGUE_VARIABLE
from dashboard import BASE_URL, page_shell
from live_page import write_live_page

ROOT = os.path.dirname(os.path.abspath(__file__))
STEP_TIMEOUT_SECONDS = 900
STATUS_JSON = os.path.join('docs', 'api', 'status.json')
STATUS_PAGE = os.path.join('docs', 'status.html')
OK, DEGRADED, FAILED = 'ok', 'degraded', 'failed'
STATE_TEXT = {OK: 'Up to date', DEGRADED: 'Updated without a fixture list', FAILED: 'Update failed, showing the last good version'}
UNCHANGED = 1
CHECK_DEGRADED = 3
UEFA = {'champions-league': 'Champions League', 'europa-league': 'Europa League'}


def league_target(key):
    folder = LEAGUES[key]['folder']
    if folder:
        paths = [os.path.join(root, folder) for root in ('data', 'docs', 'predictions')]
    else:
        paths = [os.path.join('data', '*.csv'), os.path.join('predictions', '*.csv'), os.path.join('docs', '*.*'),
                 os.path.join('docs', 'clubs'), os.path.join('docs', 'api')]
    return {'key': key, 'name': LEAGUES[key]['name'], 'paths': paths, 'env': {LEAGUE_VARIABLE: key},
            'steps': [('update_data.py', {0, UNCHANGED}), ('pipeline_checks.py', {0, CHECK_DEGRADED}), ('main.py', {0})],
            'outputs': [(os.path.join('docs', folder, 'api', 'projection.json'), LEAGUES[key]['teams'], 'title')],
            'pages': [(LEAGUES[key]['name'], (folder + '/' if folder else '') + 'index.html')]}


def uefa_target():
    paths = [os.path.join('data', 'uefa')] + [os.path.join(root, key) for root in ('docs', 'predictions') for key in UEFA]
    return {'key': 'uefa', 'name': 'Champions League and Europa League', 'paths': paths, 'env': {},
            'steps': [('uefa_data.py', {0, UNCHANGED}), ('uefa_main.py', {0})],
            'outputs': [(os.path.join('docs', key, 'api', 'projection.json'), 36, 'winner') for key in UEFA],
            'pages': [(name, f'{key}/index.html') for key, name in UEFA.items()]}


def targets():
    return [league_target(key) for key in LEAGUES] + [uefa_target()]


def existing_paths(patterns, root=ROOT):
    return [os.path.relpath(path, root) for pattern in patterns for path in glob.glob(os.path.join(root, pattern))]


def copy_path(source, destination):
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    if os.path.isdir(source):
        shutil.copytree(source, destination)
    else:
        shutil.copy2(source, destination)


def save_copy(patterns, store, root=ROOT):
    for path in existing_paths(patterns, root):
        copy_path(os.path.join(root, path), os.path.join(store, path))


def restore_copy(patterns, store, root=ROOT):
    for path in existing_paths(patterns, root):
        full = os.path.join(root, path)
        if os.path.isdir(full):
            shutil.rmtree(full)
        else:
            os.remove(full)
    for path in existing_paths(patterns, store):
        copy_path(os.path.join(store, path), os.path.join(root, path))


def run_step(script, env, root=ROOT):
    try:
        done = subprocess.run([sys.executable, script], cwd=root, env={**os.environ, **env}, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=STEP_TIMEOUT_SECONDS)
        return done.returncode, done.stdout or ''
    except subprocess.TimeoutExpired:
        return -1, f'::error::{script} was stopped after {STEP_TIMEOUT_SECONDS} seconds\n'


def output_problems(outputs, root=ROOT):
    problems = []
    for path, size, column in outputs:
        try:
            with open(os.path.join(root, path), encoding='utf-8') as handle:
                teams = json.load(handle)['teams']
        except (OSError, ValueError, KeyError) as exc:
            problems.append(f'{path} is unreadable ({exc})')
            continue
        chances = [team.get(column) for team in teams]
        if len(teams) != size or len({team['team'] for team in teams}) != size:
            problems.append(f'{path} lists {len(teams)} clubs instead of {size}')
        elif any(value is None or not 0 <= value <= 1 for value in chances) or abs(sum(chances) - 1) > 0.01:
            problems.append(f'{path} has winning chances that do not add up to 100%')
    return problems


def error_lines(output):
    lines = [line[len('::error::'):] for line in output.splitlines() if line.startswith('::error::')]
    tail = [line for line in output.splitlines() if line.strip()][-1:]
    return lines or tail or ['no output']


def run_target(target, root=ROOT):
    print(f"::group::{target['name']}")
    state, reasons = OK, []
    with tempfile.TemporaryDirectory() as store:
        save_copy(target['paths'], store, root)
        for script, accepted in target['steps']:
            code, output = run_step(script, target['env'], root)
            print(output, end='')
            if code not in accepted:
                state, reasons = FAILED, [f'{script}: {line}' for line in error_lines(output)]
                break
            if code == CHECK_DEGRADED:
                state, reasons = DEGRADED, error_lines(output)
        else:
            problems = output_problems(target['outputs'], root)
            if problems:
                state, reasons = FAILED, problems
        if state == FAILED:
            restore_copy(target['paths'], store, root)
    print('::endgroup::')
    if state != OK:
        print(f"::error::{target['name']}: {STATE_TEXT[state]}. {'; '.join(reasons)}")
    else:
        print(f"{target['name']}: {STATE_TEXT[state]}")
    return {'key': target['key'], 'name': target['name'], 'state': state, 'reasons': reasons, 'pages': target['pages']}


def read_status(path):
    try:
        with open(path, encoding='utf-8') as handle:
            return {entry['key']: entry for entry in json.load(handle)['competitions']}
    except (OSError, ValueError, KeyError):
        return {}


def status_entries(results, previous, today):
    entries = []
    for result in results:
        updated = today if result['state'] != FAILED else previous.get(result['key'], {}).get('last_updated')
        entries.append({'key': result['key'], 'name': result['name'], 'state': result['state'],
                        'last_updated': updated, 'last_checked': today, 'reasons': result['reasons']})
    return entries


def status_page(entries, pages, checked):
    colour = {OK: 'var(--win)', DEGRADED: 'var(--draw)', FAILED: 'var(--loss)'}
    rows = []
    for entry in entries:
        links = ', '.join(f'<a href="{BASE_URL}{path}">{html.escape(name)}</a>' for name, path in pages[entry['key']])
        rows.append(f'<tr><td class="team" style="white-space:normal">{links}</td><td class="team" style="color:{colour[entry["state"]]};white-space:normal">'
                    f'{STATE_TEXT[entry["state"]]}</td><td>{entry["last_updated"] or "unknown"}</td></tr>')
    body = (f'<h1>Update status</h1><p class="sub">Last automatic check: {checked}.</p>'
            f'<div class="scroll"><table><thead><tr><th class="team">Competition</th><th class="team">State</th><th>Last updated</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>'
            f'<p class="legend">Everything here updates itself every Tuesday and Friday, sometimes several hours late. If one competition '
            f'fails, the others still update and it keeps its last good version. If the last check is more than a week old, the '
            f'automatic updates have stopped and the figures on this site are out of date.</p>'
            f'<p class="legend">In summer each league shows its final table until the next fixture list is published, then switches '
            f'to the new season by itself. Same data as JSON: <a href="{BASE_URL}api/status.json">status</a>.</p>')
    return page_shell('EPLcast - update status', 'When each competition on EPLcast was last updated.', body, 'status.html', BASE_URL)


def write_text(path, text):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w', encoding='utf-8') as handle:
        handle.write(text)


def problem_report(entries):
    lines = [f"- **{entry['name']}**: {STATE_TEXT[entry['state']]}. {'; '.join(entry['reasons'])}" for entry in entries if entry['state'] != OK]
    return '\n'.join(lines)


def main():
    now = datetime.datetime.now(datetime.timezone.utc)
    status_path = os.path.join(ROOT, STATUS_JSON)
    previous = read_status(status_path)
    results = [run_target(target) for target in targets()]
    entries = status_entries(results, previous, now.date().isoformat())
    write_text(status_path, json.dumps({'checked': now.strftime('%Y-%m-%dT%H:%MZ'), 'competitions': entries}, indent=1) + '\n')
    write_text(os.path.join(ROOT, STATUS_PAGE), status_page(entries, {r['key']: r['pages'] for r in results},
                                                            now.strftime('%-d %B %Y, %H:%M UTC')))
    write_live_page(os.path.join(ROOT, 'docs'))
    report = problem_report(entries)
    if report and os.environ.get('PROBLEM_REPORT'):
        write_text(os.environ['PROBLEM_REPORT'], report + '\n')
    if all(result['state'] == FAILED for result in results):
        print('::error::Every competition failed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
