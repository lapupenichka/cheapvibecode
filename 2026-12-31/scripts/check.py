"""Send the same questions to cheapvibecode.ru and to Anthropic and print the answers side by side.

Usage:
    python check.py short MODEL         12 questions of materials/short_lists.json
    python check.py random MODEL [N]    N new random SimpleQA questions, 120 by default

Keys: CHEAPVIBECODE_KEY and OPENROUTER_KEY. The official side is OpenRouter pinned to Anthropic.
"""

import ast
import datetime
import json
import os
import random
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

from quiz import build, match, parse
from stats import QUESTIONS, ROOT, load_material, sign_test

SIDES = {
    'official': ('anthropic', 'https://openrouter.ai/api/v1', 'OPENROUTER_KEY'),
    'cheapvibecode': ('cheapvibecode.ru', 'https://cheapvibecode.ru/v1', 'CHEAPVIBECODE_KEY'),
}
DATASET = 'https://datasets-server.huggingface.co/rows'
DATASET_ROWS = 4326
LIST_SIZE = 40
RETRY = {402, 408, 429, 500, 502, 503, 504, 520, 522, 524, 529}
GREEN, RED, GREY = '\033[92m', '\033[91m', '\033[90m'
BOLD, RESET = '\033[1m', '\033[0m'


def random_questions(count):
    """Return new SimpleQA questions with short answers, chosen as in materials/questions.json."""
    used = {item['question'] for item in QUESTIONS}
    chosen = {}
    while len(chosen) < count:
        page = requests.get(
            DATASET,
            params={
                'dataset': 'basicv8vc/SimpleQA',
                'config': 'default',
                'split': 'test',
                'offset': random.randrange(DATASET_ROWS - 20),
                'length': 20,
            },
            timeout=60,
        )
        page.raise_for_status()
        for item in page.json()['rows']:
            question = item['row']['problem'].strip()
            answer = item['row']['answer'].strip().rstrip('.')
            about = ast.literal_eval(item['row']['metadata'])
            is_year = about['answer_type'] == 'Date' and answer.isdigit() and len(answer) == 4
            is_short = len(answer.split()) <= 4 and len(question) <= 200 and '\n' not in question
            fits = about['answer_type'] in ('Person', 'Place', 'Other') or is_year
            if fits and is_short and about['topic'] != 'Politics' and question not in used:
                chosen[question] = answer
    return [{'question': q, 'expected': a} for q, a in list(chosen.items())[:count]]


def request_body(side, model, message):
    """Return the request; only the official one names the provider."""
    body = {'messages': [{'role': 'user', 'content': message}], 'max_tokens': 4000}
    if side == 'official':
        provider = {'only': ['anthropic'], 'allow_fallbacks': False}
        return {'model': f'anthropic/claude-{model}', **body, 'provider': provider}
    return {'model': 'claude-' + model.replace('.', '-'), **body}


def ask(side, model, message):
    """Send one message and return the log record."""
    _, url, key = SIDES[side]
    body = request_body(side, model, message)
    headers = {'Authorization': f'Bearer {os.environ[key]}'}
    for pause in (3, 10, 30, 0):
        sent = datetime.datetime.now(datetime.timezone.utc)
        reply = requests.post(f'{url}/chat/completions', json=body, headers=headers, timeout=240)
        if reply.status_code not in RETRY:
            break
        time.sleep(pause)
    reply.raise_for_status()
    data = reply.json()
    return {
        'side': side,
        'model': model,
        'returned_model': data.get('model'),
        'provider': data.get('provider'),
        'sent_utc': sent.isoformat(timespec='seconds'),
        'request': body,
        'text': data['choices'][0]['message']['content'],
        'usage': data.get('usage'),
    }


def column_widths():
    """Return the widths of the question and answer columns for this window."""
    window = min(shutil.get_terminal_size((150, 40)).columns, 200)
    answer = 24 if window < 140 else 30
    return max(window - 6 - 3 * answer, 30), answer


def fit(text, width):
    """Cut or pad a text to a column."""
    return (text if len(text) < width else text[: width - 2] + '…').ljust(width)


def print_table(items, answers):
    """Print the answers and return the numbers of correct ones for each side."""
    wide, narrow = column_widths()
    names = ['expected', *[name for name, _, _ in SIDES.values()]]
    header = [fit('question', wide), *[fit(name, narrow) for name in names]]
    print(BOLD + '  #  ' + ''.join(header) + RESET)
    known = {side: set() for side in SIDES}
    for number, item in enumerate(items):
        row = f'{number + 1:>3}  ' + fit(item['question'], wide) + fit(item['expected'], narrow)
        for side in SIDES:
            answer = answers[side][number]
            is_correct = match(answer, item['expected'])
            if is_correct:
                known[side].add(number)
            colour, mark = (GREEN, '+') if is_correct else (RED, '-')
            row += colour + fit(f'{mark} {answer}', narrow) + RESET
        print(row)
    return known


def main(mode, model, count=120):
    """Run one check."""
    items = load_material('short_lists')[model] if mode == 'short' else random_questions(count)
    lists = [items[start : start + LIST_SIZE] for start in range(0, len(items), LIST_SIZE)]
    messages = [build([item['question'] for item in part]) for part in lists]
    if mode == 'short':
        print(f'{GREY}{messages[0]}{RESET}\n')
    with ThreadPoolExecutor(4) as pool:
        jobs = {side: [pool.submit(ask, side, model, text) for text in messages] for side in SIDES}
        records = {side: [job.result() for job in found] for side, found in jobs.items()}

    print(f'{BOLD}claude-{model}: {len(items)} questions, same text to both sides{RESET}')
    for side, (name, _, _) in SIDES.items():
        first = records[side][0]
        print(f'{name:18}{first["sent_utc"]}  {first["returned_model"]}')
    print()

    answers = {
        side: [answer for part, r in zip(lists, found) for answer in parse(r['text'], len(part))]
        for side, found in records.items()
    }
    known = print_table(items, answers)
    official, seller = known['official'], known['cheapvibecode']
    p = sign_test(len(official - seller), len(seller - official))
    print(f'\n{BOLD}correct: anthropic {len(official)}/{len(items)}', end='')
    print(f', cheapvibecode.ru {len(seller)}/{len(items)}, p = {p:.1e}{RESET}')

    now = datetime.datetime.now(datetime.timezone.utc)
    path = ROOT / 'logs' / f'check_{now:%Y%m%d_%H%M%S}_{mode}_{model}.json'
    log = {'questions': items, 'records': [r for found in records.values() for r in found]}
    path.write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'log: {path.name}')


if __name__ == '__main__':
    os.system('')  # enables colours in the Windows console
    sys.stdout.reconfigure(encoding='utf-8')
    try:
        main(sys.argv[1], sys.argv[2], *map(int, sys.argv[3:4]))
    except requests.RequestException as error:
        raise SystemExit(f'request failed: {error}') from None
