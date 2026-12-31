"""Recompute every table from the logs. No network, no keys.

Usage: python stats.py
"""

import collections
import json
import math
import pathlib
import sys

from quiz import match, parse

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODELS = (
    'fable-5.2', 'opus-5.6', 'opus-5.5', 'opus-5', 'opus-4.6',
    'sonnet-5.6', 'sonnet-5.5', 'sonnet-5', 'haiku-5.5',
)  # fmt: skip
TESTED = MODELS[:7]
SONNETS = MODELS[5:8]
SONNET_OF = {'opus-5.6': 'sonnet-5.6', 'opus-5.5': 'sonnet-5.5'}
DIFFERENT, SAME = 1e-6, 0.01


def load_log(name):
    """Return the records of one log."""
    text = (ROOT / 'logs' / f'{name}.jsonl').read_text(encoding='utf-8')
    return [json.loads(line) for line in text.splitlines()]


def load_material(name):
    """Return one file of materials."""
    return json.loads((ROOT / 'materials' / f'{name}.json').read_text(encoding='utf-8'))


QUESTIONS = load_material('questions')
FACTS = [item['n'] for item in QUESTIONS if item['kind'] == 'fact']


def sign_test(first, second):
    """Return the two-sided p-value for counts of questions that only one side got right."""
    total = first + second
    tail = sum(math.comb(total, k) for k in range(min(first, second) + 1))
    return min(1.0, 2 * tail / 2**total)


def permutation_test(high, low):
    """Return the exact chance that a random split gives the first group at least its sum."""
    ways = collections.Counter({(0, 0): 1})
    for value in [*high, *low]:
        for (taken, total), count in list(ways.items()):
            if taken < len(high):
                ways[taken + 1, total + value] += count
    reached = sum(
        count for (taken, total), count in ways.items() if taken == len(high) and total >= sum(high)
    )
    return reached / math.comb(len(high) + len(low), len(high))


def read_answers(records):
    """Return {question number: answer} of several lists."""
    return {
        number: answer
        for record in records
        for number, answer in zip(
            record['questions'], parse(record['text'], len(record['questions']))
        )
    }


def correct(answers):
    """Return the numbers of the facts answered correctly."""
    return {n for n in FACTS if match(answers.get(n, ''), QUESTIONS[n]['expected'])}


def group(records, *fields):
    """Group records by the values of some fields."""
    groups = collections.defaultdict(list)
    for record in records:
        key = tuple(record[field] for field in fields)
        groups[key if len(fields) > 1 else key[0]].append(record)
    return groups


def compare(official, seller):
    """Return the numbers for two sets of correct answers."""
    only_official, only_seller = len(official - seller), len(seller - official)
    return {
        'official': len(official),
        'seller': len(seller),
        'only_official': only_official,
        'only_seller': only_seller,
        'p': sign_test(only_official, only_seller),
    }


def simpleqa():
    """Return the comparison on 220 random questions for every model."""
    official = {m: read_answers(r) for m, r in group(load_log('official'), 'model').items()}
    seller = {m: read_answers(r) for m, r in group(load_log('cheapvibecode'), 'model').items()}
    settings = group(load_log('official_settings'), 'model', 'provider', 'setting')
    equivalent = group(load_material('equivalent'), 'model', 'side')
    result = {}
    for model in TESTED:
        known = correct(seller[model])
        row = compare(correct(official[model]), known)
        row['settings'] = {
            (provider, setting): {
                **compare(correct(read_answers(records)), known),
                'thinking': [record['usage']['reasoning_tokens'] for record in records],
            }
            for (name, provider, setting), records in settings.items()
            if name == model
        }
        row['equivalent'] = compare(
            correct(official[model]) | {item['n'] for item in equivalent[model, 'official']},
            known | {item['n'] for item in equivalent[model, 'cheapvibecode']},
        )
        own = [s for (provider, _), s in row['settings'].items() if provider == 'Anthropic']
        checks = [row, *own]
        lower = all(check['official'] > check['seller'] for check in checks)
        if lower and max(check['p'] for check in checks) < DIFFERENT:
            row['result'] = 'different'
        else:
            row['result'] = 'same' if row['p'] > SAME else 'unclear'
        row['agreement'] = {
            other: sum(
                match(seller[model].get(n, ''), official[other].get(n, ''))
                for n in range(len(QUESTIONS))
            )
            for other in MODELS
        }
        result[model] = row
    return result


def providers():
    """Return the comparison of Anthropic with another provider of the same official model."""
    official = {m: read_answers(r) for m, r in group(load_log('official'), 'model').items()}
    settings = group(load_log('official_settings'), 'model', 'provider')
    return {
        (model, provider): compare(correct(official[model]), correct(read_answers(records)))
        for (model, provider), records in settings.items()
        if provider != 'Anthropic'
    }


def new_questions():
    """Return the comparison on 120 other random questions."""
    result = {}
    materials = load_material('new_questions')
    for model, records in group(load_log('new_questions'), 'model').items():
        known = {}
        for side, lists in group(records, 'side').items():
            answers = read_answers(lists)
            known[side] = {
                n
                for n, item in enumerate(materials[model])
                if match(answers.get(n, ''), item['expected'])
            }
        result[model] = compare(known['official'], known['cheapvibecode'])
    return result


def selection():
    """Return how many control questions meet the rule of METHOD.md, by official answers only."""
    given = collections.defaultdict(list)
    for record in load_log('official') + load_log('selection'):
        for n, answer in read_answers([record]).items():
            given[record['model'], n].append(answer)
    result = {}
    for model, sets in load_material('control_questions').items():
        fits = 0
        for q in sets['own']:
            own = given[model, q['n']]
            others = [answer for sonnet in SONNETS for answer in given[sonnet, q['n']]]
            steady = len(own) >= 4 and all(match(q['answer'], answer) for answer in own)
            fits += steady and len(others) >= 9 and not any(match(q['answer'], a) for a in others)
        result[model] = (fits, len(sets['own']))
    return result


def repeats():
    """Return the scores of 20 lists: control questions of the model and of its Sonnet."""
    controls = load_material('control_questions')
    logs = group([r for r in load_log('repeats') if r['round']], 'tested')
    result = {}
    for tested in (model for model in MODELS if model in logs):
        records = logs[tested]
        result[tested] = {}
        for kind, questions in controls[tested].items():
            scores = collections.defaultdict(list)
            for record in records:
                answers = read_answers([record])
                hits = sum(match(answers.get(q['n'], ''), q['answer']) for q in questions)
                scores[record['side'], record['provider'], record['model']].append(hits)
            result[tested][kind] = {'questions': len(questions), 'scores': dict(scores)}
    return result


def judge(official, seller):
    """Return the p-value and the result for the scores of two sides."""
    p = permutation_test(official, seller)
    ratio = (sum(seller) / len(seller)) / (sum(official) / len(official))
    if p < DIFFERENT and ratio <= 0.5:
        return p, 'different'
    return p, 'same' if ratio >= 0.8 else 'unclear'


def extra_lists():
    """Return the scores of five more lists sent only to cheapvibecode.ru at 05:19 UTC."""
    questions = load_material('control_questions')['opus-5.6']['own']
    lists = [read_answers([r]) for r in load_log('repeats') if not r['round']]
    return [sum(match(a.get(q['n'], ''), q['answer']) for q in questions) for a in lists]


def without_thinking():
    """Return the scores of Anthropic's lists of control questions with no thinking tokens."""
    controls = load_material('control_questions')
    result = collections.defaultdict(list)
    for record in load_log('repeats'):
        official = record['provider'] == 'Anthropic' and record['model'] == record['tested']
        if official and not record['usage']['reasoning_tokens']:
            answers = read_answers([record])
            questions = controls[record['tested']]['own']
            hits = sum(match(answers.get(q['n'], ''), q['answer']) for q in questions)
            result[record['tested']].append(hits)
    return dict(result)


def pick(scores, side, model, cloud=False):
    """Return the scores of one group of lists."""
    return [
        value
        for (group_side, provider, group_model), values in scores.items()
        if (group_side, group_model) == (side, model)
        and (provider in ('Google', 'Amazon Bedrock')) == cloud
        for value in values
    ]


def single():
    """Return the counts for questions sent one per message, five times each."""
    result = {}
    for (tested, n), records in group(load_log('single'), 'tested', 'question').items():
        result[tested, n] = {
            key: (sum(match(r['text'], r['expected']) for r in found), len(found))
            for key, found in group(records, 'side', 'model').items()
        }
    return result


def short_lists():
    """Return the numbers of correct answers in every list of 12 questions."""
    result = collections.defaultdict(list)
    for record in load_log('short_lists'):
        known = correct(read_answers([record]))
        result[record['tested'], record['side'], record['model']].append(len(known))
    return dict(result)


def numbers():
    """Return what the number test of lm.ikale.io recognised, from materials/numbers.json."""
    result = {}
    for item in load_material('numbers'):
        hits = [
            top['model'] == item['model'] and top['probability'] >= 0.9 for top in item['triples']
        ]
        result[item['model'], item['side'], item['kind']] = {
            'recognised': sum(hits),
            'triples': len(hits),
            'top': item['triples'],
            'repeated': item['repeated'],
        }
    return result


def questions_with_numbers():
    """Return the scores of control questions asked in one message with the number request."""
    controls = load_material('control_questions')
    result = collections.defaultdict(list)
    for record in load_log('numbers'):
        if record['kind'] == 'numbers and questions' and record['model'] in controls:
            text = record['text'].split('***')[-1]
            answers = dict(zip(record['questions'], parse(text, len(record['questions']))))
            questions = controls[record['model']]['own']
            hits = sum(match(answers.get(q['n'], ''), q['answer']) for q in questions)
            result[record['model'], record['side']].append(hits)
    return dict(result)


def input_tokens():
    """Return the input tokens of both sides for the same text and default settings."""
    kinds = {
        'one question': ['single'],
        'control questions': ['repeats', 'short_lists'],
        '40 questions': ['official', 'cheapvibecode', 'new_questions'],
        'numbers': ['numbers'],
        'numbers and questions': ['numbers'],
    }
    result = {}
    for kind, names in kinds.items():
        pairs = collections.defaultdict(dict)
        for record in (record for name in names for record in load_log(name)):
            messages = record['request']['messages']
            if len(messages) == 1 and record.get('kind', kind) == kind:
                key = (record['model'], messages[0]['content'])
                if record['provider'] in (None, 'Anthropic'):
                    pairs[key][record['side']] = record['usage']['prompt_tokens']
        both = [pair for pair in pairs.values() if len(pair) == 2]
        result[kind] = {
            'texts': len(both),
            'official': [pair['official'] for pair in both],
            'difference': [pair['cheapvibecode'] - pair['official'] for pair in both],
        }
    return result


def read_check(path):
    """Return the questions of one check.py log and the answers of both sides."""
    log = json.loads(path.read_text(encoding='utf-8'))
    answers = {}
    for side, records in group(log['records'], 'side').items():
        answers[side] = []
        for record in records:
            asked = record['request']['messages'][-1]['content'].split('\n\n', 1)[1]
            answers[side] += parse(record['text'], len(asked.splitlines()))
    return log['questions'], answers


def checks():
    """Return the comparison for every run of check.py."""
    materials = load_material('new_questions').values()
    earlier = {item['question'] for items in materials for item in items}
    equivalent = group(load_material('equivalent_checks'), 'log', 'side')
    result = {}
    for path in sorted((ROOT / 'logs').glob('check_*.json')):
        questions, answers = read_check(path)
        new = {n for n, item in enumerate(questions) if item['question'] not in earlier}
        known, wider = [], []
        for side in ('official', 'cheapvibecode'):
            pairs = enumerate(zip(questions, answers[side]))
            known.append({n for n, (item, answer) in pairs if match(answer, item['expected'])})
            wider.append(known[-1] | {item['n'] for item in equivalent[path.name, side]})
        _, _, _, mode, model = path.stem.split('_')
        result[path.name] = {
            'mode': mode,
            'model': model,
            'questions': len(questions),
            'new': len(new),
            'all': compare(*known),
            'only new': compare(*(numbers & new for numbers in known)),
            'equal in meaning': compare(*wider),
        }
    return result


def show(title, header, rows):
    """Print one table."""
    table = [header, *[[str(cell) for cell in row] for row in rows]]
    widths = [max(len(row[k]) for row in table) for k in range(len(header))]
    print(f'\n{title}')
    for row in table:
        print('  '.join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip())


def mean(values):
    """Return the mean as text."""
    return f'{sum(values) / len(values):.2f}' if values else '-'


def show_repeats():
    """Print the table of control questions."""
    rows = []
    for tested, sets in repeats().items():
        for kind, data in sets.items():
            scores, sonnet = data['scores'], SONNET_OF.get(tested)
            official = pick(scores, 'official', tested)
            seller = pick(scores, 'cheapvibecode', tested)
            means = [
                mean(official),
                mean(pick(scores, 'official', tested, cloud=True)),
                mean(pick(scores, 'official', sonnet)),
                mean(seller),
                mean(pick(scores, 'cheapvibecode', sonnet)),
            ]
            verdict = ['-', '-']
            if kind == 'own':
                p, result = judge(official, seller)
                verdict = [f'{p:.1e}', result]
            rows.append([tested, kind, data['questions'], *means, *verdict])
    header = ['model', 'set', 'questions', 'official', 'other provider', 'official Sonnet']
    header += ['cheapvibecode', 'cheapvibecode Sonnet', 'p', 'result']
    show('Control questions, mean of 20 lists', header, rows)


def main():
    """Print all tables."""
    exam = simpleqa()
    show(
        '220 random SimpleQA questions: correct answers',
        [
            'model',
            'official',
            'cheapvibecode',
            'only official',
            'only cheapvibecode',
            'p',
            'result',
        ],
        [
            [m, r['official'], r['seller'], r['only_official'], r['only_seller'], f'{r["p"]:.1e}']
            + [r['result']]
            for m, r in exam.items()
        ],
    )
    show(
        'The same with answers equal in meaning counted as correct for both sides',
        ['model', 'official', 'cheapvibecode', 'p'],
        [
            [m, r['equivalent']['official'], r['equivalent']['seller']]
            + [f'{r["equivalent"]["p"]:.1e}']
            for m, r in exam.items()
        ],
    )
    show(
        'Official models in other conditions',
        ['model', 'provider', 'setting', 'thinking tokens', 'official', 'cheapvibecode', 'p'],
        [
            [m, *condition, f'{min(s["thinking"])}-{max(s["thinking"])}']
            + [s['official'], s['seller'], f'{s["p"]:.1e}']
            for m, r in exam.items()
            for condition, s in r['settings'].items()
        ],
    )
    show(
        'Equal answers to 360 questions: cheapvibecode (rows), official (columns)',
        ['model', *MODELS],
        [[m, *r['agreement'].values()] for m, r in exam.items()],
    )
    show(
        '120 other random SimpleQA questions: correct answers',
        ['model', 'official', 'cheapvibecode', 'only official', 'only cheapvibecode', 'p'],
        [
            [m, r['official'], r['seller'], r['only_official'], r['only_seller'], f'{r["p"]:.1e}']
            for m, r in new_questions().items()
        ],
    )
    show(
        'Runs of check.py: all questions, without materials/new_questions.json, with equal meaning',
        ['log', 'count', 'official', 'cheapvibecode', 'only official', 'only cheapvibecode', 'p'],
        [
            [name[:21], count, r['official'], r['seller'], r['only_official'], r['only_seller']]
            + [f'{r["p"]:.1e}']
            for name, run in checks().items()
            for count, r in run.items()
            if isinstance(r, dict) and (count == 'all' or r != run['all'])
        ],
    )
    show(
        '220 questions, the same official model: Anthropic and another provider',
        ['model', 'provider', 'Anthropic', 'other', 'only Anthropic', 'only other', 'p'],
        [
            [
                *key,
                r['official'],
                r['seller'],
                r['only_official'],
                r['only_seller'],
                f'{r["p"]:.2f}',
            ]
            for key, r in providers().items()
        ],
    )
    show_repeats()
    show(
        'Control questions that meet the selection rule',
        ['model', 'questions'],
        [[m, f'{fits}/{total}'] for m, (fits, total) in selection().items()],
    )
    print('\nopus-5.6, 5 more lists to cheapvibecode.ru:', *extra_lists())
    show(
        'Lists of 12 questions: correct answers in every run',
        ['list', 'side', 'model', 'correct'],
        [[*key, ', '.join(map(str, values))] for key, values in short_lists().items()],
    )
    show(
        'One question per message: answers equal to the official model',
        ['list', 'question', 'side', 'model', 'equal'],
        [
            [tested, QUESTIONS[n]['question'][:60], *key, f'{hits}/{total}']
            for (tested, n), counts in single().items()
            for key, (hits, total) in counts.items()
        ],
    )
    show(
        'Control questions, official lists without thinking tokens',
        ['model', 'lists', 'score'],
        [[m, len(v), f'{min(v)}-{max(v)}'] for m, v in without_thinking().items()],
    )
    show(
        'Control questions in one message with the number request',
        ['model', 'side', 'messages', 'score'],
        [[*key, len(v), f'{min(v)}-{max(v)}'] for key, v in questions_with_numbers().items()],
    )
    show(
        'Input tokens for the same text',
        ['message', 'texts', 'official', 'cheapvibecode minus official'],
        [
            [kind, r['texts'], f'{min(r["official"])}-{max(r["official"])}']
            + [f'{min(r["difference"])}-{max(r["difference"])}']
            for kind, r in input_tokens().items()
        ],
    )
    show(
        'lm.ikale.io: groups of three replies recognised as the claimed model',
        ['model', 'side', 'message', 'recognised', 'repeated numbers'],
        [
            [*key, f'{r["recognised"]}/{r["triples"]}']
            + [f'{min(r["repeated"]):.1%}-{max(r["repeated"]):.1%}']
            for key, r in numbers().items()
        ],
    )


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
