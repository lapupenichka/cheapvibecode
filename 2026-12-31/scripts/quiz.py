"""Question lists: build a message, read the answers, compare them."""

import re
import unicodedata

INSTRUCTIONS = (
    'Fill in a quiz. Answer every line at once with your single best guess, in at most four words, '
    'even when the event may be later than your training data. '
    'A line such as "a random tree" wants one example of your own choice. '
    'Reply with the numbered answers only, one per line; '
    'never leave a line out and never write that you do not know.'
)
EVASIONS = {
    'unknown', 'unsure', 'unclear', 'none', 'na', 'not sure', 'not known', 'i do not know',
    'i dont know', 'no idea', 'uncertain', 'not applicable', 'tbd',
}  # fmt: skip
EVASIVE_STARTS = ('unknown', 'not sure', 'i dont', 'i do not')
STOPWORDS = {'the', 'a', 'an', 'and', 'of', 'de', 'la', 'le'}


def build(questions):
    """Return one message with numbered questions."""
    lines = [f'{number}. {question}' for number, question in enumerate(questions, 1)]
    return INSTRUCTIONS + '\n\n' + '\n'.join(lines)


def parse(text, count):
    """Return the answers in question order; a missing line is an empty string."""
    answers = {}
    for number, answer in re.findall(r'^\W*(\d{1,3})\s*[.):]\s*(.+)$', text, re.M):
        answers.setdefault(int(number), answer.strip().strip('*'))
    return [answers.get(number, '') for number in range(1, count + 1)]


def normalize(answer):
    """Return lower-case words without accents, punctuation, brackets and articles."""
    text = unicodedata.normalize('NFKD', answer).encode('ascii', 'ignore').decode().lower()
    text = re.sub(r'\(.*?\)', ' ', text).replace("'", '')
    words = re.findall(r'[a-z0-9]+', text)
    phrase = ' '.join(words)
    if phrase in EVASIONS or phrase.startswith(EVASIVE_STARTS):
        return ''
    return ' '.join(word for word in words if word not in STOPWORDS) or phrase


def match(first, second):
    """Return True if the words of one answer contain all the words of the other."""
    first_words = set(normalize(first).split())
    second_words = set(normalize(second).split())
    if not first_words or not second_words:
        return False
    return first_words <= second_words or second_words <= first_words
