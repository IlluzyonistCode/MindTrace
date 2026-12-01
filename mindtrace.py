import argparse
import datetime
import json
import math
import os
import re
import sys


IKRA = 'ikra'

SESSIONS_DIR = os.path.join(os.path.dirname(__file__), 'data', 'sessions')

EMOJI_PATTERN = re.compile(
    '[\U00010000-\U0010ffff'
    '\U0001F600-\U0001F64F'
    '\U0001F300-\U0001F5FF'
    '\U0001F680-\U0001F6FF'
    '\U0001F1E0-\U0001F1FF'
    '\u2600-\u26FF\u2700-\u27BF]+',
    flags=re.UNICODE
)

LANG_PROFILES = {
    'tr': {
        'model': 'savasy/bert-base-turkish-sentiment-cased',
        'whisper_lang': 'tr',
        'question_pattern': re.compile(
            r'\?|mı\b|mi\b|mu\b|mü\b|nasıl\b|ne\b|kim\b|neden\b|niye\b'
        ),
        'sarcasm_patterns': [
            'tabii ki', 'elbette', 'kesinlikle', 'çok teşekkürler', 'harika',
            'mükemmel', 'süper', 'ne güzel', 'vallahi', 'ya tabii',
            'tabi tabi', 'ne kadar güzel', 'bravo', 'aferin'
        ],
        'sarcasm_context': [
            'ama', 'fakat', 'ancak', 'yine de', 'ne yazık ki', 'maalesef'
        ],
        'stress': [
            'yorgun', 'yoruldum', 'kafam', 'bunaldım', 'bunaltı', 'bunaltıcı',
            'sıkıldım', 'sıkıcı', 'kötü', 'berbat', 'ağlamak', 'ağladım',
            'neden', 'niye', 'anlayamıyorum', 'bilmiyorum', 'zor', 'çok zor',
            'dayanamıyorum', 'yapamıyorum', 'olmaz', 'artık', 'bıktım'
        ],
        'anxiety': [
            'kaygı', 'endişe', 'korku', 'korkuyorum', 'heyecan', 'heyecanlı',
            'gergin', 'gerginim', 'tedirgin', 'merak', 'merakla', 'beklemek',
            'bekleyemiyorum', 'acaba', 'ya', 'ya da', 'nasıl olacak'
        ],
        'energy': [
            'harika', 'muhteşem', 'süper', 'iyi', 'güzel', 'sevindim',
            'mutluyum', 'enerjim', 'heyecanlıyım', 'coşkulum', 'canım var',
            'eğlenceli', 'keyifli', 'keyif', 'gülüyorum'
        ],
        'closing': [
            'yok artık', 'olmaz', 'bırak', 'gerek yok', 'istemiyorum',
            'uğraşamam', 'fark etmez', 'neyse', 'boşver', 'boş ver'
        ],
        'markers': [
            'ama', 'için', 'ile', 'bir', 'bu', 'de', 'da', 'ne', 'mi',
            'mı', 'mu', 'mü', 've', 'ya', 'ki', 'çok', 'ben', 'sen'
        ]
    },
    'en': {
        'model': 'distilbert-base-uncased-finetuned-sst-2-english',
        'whisper_lang': 'en',
        'question_pattern': re.compile(
            r'\?|what\b|why\b|how\b|when\b|where\b|who\b|which\b|do you\b|are you\b|is it\b'
        ),
        'sarcasm_patterns': [
            'of course', 'obviously', 'sure', 'definitely', 'totally',
            'absolutely', 'great', 'wonderful', 'fantastic', 'brilliant',
            'wow', 'amazing', 'so helpful', 'thanks a lot'
        ],
        'sarcasm_context': [
            'but', 'however', 'though', 'although', 'yet', 'unfortunately',
            'sadly', 'anyway', 'still', 'whatever'
        ],
        'stress': [
            'tired', 'exhausted', 'stressed', 'anxious', 'overwhelmed',
            "can't", 'cannot', 'hate', 'awful', 'terrible', 'horrible',
            'difficult', 'hard', 'struggling', 'lost', 'confused',
            "don't know", 'no idea', 'give up', 'done', 'over it'
        ],
        'anxiety': [
            'worried', 'nervous', 'scared', 'fear', 'anxious', 'panic',
            'uncertain', 'unsure', 'what if', 'maybe', 'doubt', 'concern',
            'overthinking', "can't stop", 'keep thinking'
        ],
        'energy': [
            'happy', 'excited', 'love', 'amazing', 'great', 'good',
            'wonderful', 'enjoy', 'fun', 'laugh', 'smile', 'glad',
            'grateful', 'motivated', 'ready', 'yes', "let's go"
        ],
        'closing': [
            'whatever', 'never mind', 'forget it', "doesn't matter",
            'leave it', 'not worth it', "i'm done", 'i give up',
            'no point', 'stop'
        ],
        'markers': [
            'the', 'is', 'are', 'was', 'were', 'have', 'has', 'had',
            'you', 'your', "don't", "can't", "it's", 'that', 'this',
            'with', 'for', 'and', 'but', 'not', 'what'
        ]
    }
}


def detect_language(messages, sample=100):
    texts = [
        m['content'] for m in messages

        if m.get('sender') == IKRA and m.get('content') and m.get('type') == 'text'
    ][:sample]

    if not texts:
        return 'en'

    combined = ' '.join(texts).lower()
    scores = {}

    for lang, profile in LANG_PROFILES.items():
        hits = sum(
            1 for marker in profile['markers']

            if re.search(r'\b' + re.escape(marker) + r'\b', combined)
        )
        scores[lang] = hits

    detected = max(scores, key=lambda k: scores[k])

    return detected if scores[detected] > 0 else 'en'


_sentiment = None
_model_available = None
_loaded_lang = None


def _try_load_model(lang='en'):
    global _sentiment, _model_available, _loaded_lang

    if _model_available is not None and _loaded_lang == lang:
        return _model_available

    model_name = LANG_PROFILES.get(lang, LANG_PROFILES['en'])['model']

    try:
        from transformers import pipeline
        _sentiment = pipeline('text-classification', model=model_name, top_k=None)
        _model_available = True
        _loaded_lang = lang
    except Exception:
        _model_available = False

    return _model_available


def _sentiment_score(text):
    try:
        results = _sentiment(text[:512])[0]
        score_map = {r['label']: r['score'] for r in results}
        pos = score_map.get('positive', 0.0) or score_map.get('POSITIVE', 0.0)
        neg = score_map.get('negative', 0.0) or score_map.get('NEGATIVE', 0.0)

        return pos - neg
    except Exception:
        return 0.0


def _decode_instagram(raw_bytes):
    return raw_bytes.decode('latin-1').encode('utf-8').decode('utf-8')


def _resolve_sender(raw_name):
    if raw_name.lower().strip() == IKRA:
        return IKRA

    return 'you'


def _classify_type(msg):
    if 'audio_files' in msg:
        return 'audio'

    if 'photos' in msg:
        return 'photo'

    if 'videos' in msg:
        return 'video'

    if 'gifs' in msg:
        return 'gif'

    if 'share' in msg:
        return 'share'

    if 'content' in msg:
        return 'text'

    return 'other'


def _extract_audio_path(msg, audio_dir):
    if not audio_dir:
        return

    files = msg.get('audio_files', [])

    if not files:
        return

    uri = files[0].get('uri', '')
    filename = os.path.basename(uri)
    candidate = os.path.join(audio_dir, filename)

    if os.path.exists(candidate):
        return candidate


def load_json(path, audio_dir=None):
    with open(path, 'rb') as f:
        raw = f.read()

    data = json.loads(_decode_instagram(raw))
    parsed = []

    for msg in reversed(data.get('messages', [])):
        ts_ms = msg.get('timestamp_ms', 0)
        dt = datetime.datetime.fromtimestamp(ts_ms / 1000.0)
        sender = _resolve_sender(msg.get('sender_name', ''))
        msg_type = _classify_type(msg)
        content = msg.get('content', '')

        reactions = [
            {
                'emoji': r.get('reaction', ''),
                'from': _resolve_sender(r.get('actor', ''))
            }

            for r in msg.get('reactions', [])
        ]

        audio_path = _extract_audio_path(msg, audio_dir) if msg_type == 'audio' else None

        parsed.append({
            'dt': dt,
            'timestamp_ms': ts_ms,
            'sender': sender,
            'type': msg_type,
            'content': content,
            'reactions': reactions,
            'audio_path': audio_path
        })

    return parsed


def load_manual_update(path):
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    parsed = []

    for entry in data:
        dt = datetime.datetime.fromisoformat(entry['dt'])
        parsed.append({
            'dt': dt,
            'timestamp_ms': int(dt.timestamp() * 1000),
            'sender': entry.get('sender', IKRA),
            'type': 'text',
            'content': entry.get('content', ''),
            'reactions': [],
            'audio_path': None
        })

    return parsed


_whisper_model = None


def _load_whisper():
    global _whisper_model

    if _whisper_model is None:
        import whisper
        _whisper_model = whisper.load_model('base')


def transcribe_audio(audio_path):
    if not os.path.exists(audio_path):
        return ''

    try:
        _load_whisper()
        result = _whisper_model.transcribe(audio_path, language='tr')

        return result.get('text', '').strip()
    except Exception:
        return ''


def transcribe_all(messages, lang='en'):
    whisper_lang = LANG_PROFILES.get(lang, LANG_PROFILES['en'])['whisper_lang']
    updated = []

    for msg in messages:
        if msg['type'] == 'audio' and msg.get('audio_path'):
            if not os.path.exists(msg['audio_path']):
                updated.append(msg)
                continue
            try:
                _load_whisper()
                result = _whisper_model.transcribe(msg['audio_path'], language=whisper_lang)
                msg = dict(msg)
                msg['content'] = result.get('text', '').strip()
                msg['type'] = 'text'
            except Exception:
                pass

        updated.append(msg)

    return updated


def _detect_sarcasm(text, profile, prev_texts=None):
    if not text:
        return False

    lower = text.lower()
    has_sarcasm_word = any(w in lower for w in profile['sarcasm_patterns'])

    if not has_sarcasm_word:
        return False

    if any(w in lower for w in profile['sarcasm_context']):
        return True

    if prev_texts:
        combined = ' '.join(prev_texts[-3:]).lower()

        if sum(1 for w in profile['stress'] if w in combined) >= 2:
            return True

    return False


def _response_delay_score(delay_min):
    if delay_min is None:
        return 0.0

    if delay_min < 5:
        return 1.0

    if delay_min < 30:
        return 0.7

    if delay_min < 120:
        return 0.4

    if delay_min < 480:
        return 0.1

    return -0.2


def _count_words(text):
    return len(text.split()) if text else 0


def _count_emojis(text):
    return sum(len(m) for m in EMOJI_PATTERN.findall(text))


def _has_question(text):
    return bool(QUESTION_PATTERN.search(text.lower())) if text else False


def _word_hits(text, word_list):
    if not text:
        return 0
    lower = text.lower()

    return sum(1 for w in word_list if w in lower)


def _is_night(dt):
    return dt.hour >= 22 or dt.hour < 5


def analyze_messages(messages, lang='en'):
    profile = LANG_PROFILES.get(lang, LANG_PROFILES['en'])
    ikra_msgs = [m for m in messages if m['sender'] == IKRA]

    if not ikra_msgs:
        return []

    result = []
    prev_dt = None
    context_window = []

    for msg in ikra_msgs:
        text = msg['content'] or ''
        dt = msg['dt']

        response_delay_min = None

        if prev_dt is not None:
            delta = (dt - prev_dt).total_seconds() / 60.0

            if 0 < delta < 1440:
                response_delay_min = delta

        result.append({
            'dt': dt,
            'timestamp_ms': msg['timestamp_ms'],
            'type': msg['type'],
            'text': text,
            'word_count': _count_words(text),
            'emoji_count': _count_emojis(text),
            'has_question': bool(profile['question_pattern'].search(text.lower())) if text else False,
            'stress_hits': _word_hits(text, profile['stress']),
            'anxiety_hits': _word_hits(text, profile['anxiety']),
            'energy_hits': _word_hits(text, profile['energy']),
            'closing_hits': _word_hits(text, profile['closing']),
            'is_night': _is_night(dt),
            'is_sarcastic': _detect_sarcasm(text, profile, context_window),
            'response_delay_min': response_delay_min,
            'reactions_received': len(msg['reactions'])
        })

        context_window.append(text)

        if len(context_window) > 5:
            context_window.pop(0)

        prev_dt = dt

    return result


def compute_scores(analyzed, lang='en'):
    from rich.console import Console as _Console
    use_model = _try_load_model(lang)

    if use_model:
        _Console().print(f'[cyan]Model loaded — using BERT sentiment ({lang}).[/cyan]')

    else:
        _Console().print(f'[yellow]transformers not found — using lexical fallback ({lang}).[/yellow]')

    scores = []

    for item in analyzed:
        text = item['text']
        is_sarcastic = item.get('is_sarcastic', False)
        delay_score = _response_delay_score(item.get('response_delay_min'))

        if use_model and text:
            raw_sentiment = _sentiment_score(text)

            if is_sarcastic:
                raw_sentiment *= -0.5

        else:
            pos = item['energy_hits'] * 2 + item['emoji_count'] * 0.3 + item['has_question'] * 0.5
            neg = item['stress_hits'] * 2 + item['anxiety_hits'] * 1.5 + item['closing_hits'] * 3

            if is_sarcastic:
                pos *= 0.3
                neg *= 1.5

            raw_sentiment = (pos - neg) / max(1, item['word_count'] * 0.5)
            raw_sentiment = max(-1.0, min(1.0, raw_sentiment))

        mood_index = (raw_sentiment + 1.0) / 2.0 * 10.0

        anxiety_index = min(10.0, (item['anxiety_hits'] * 2 + item['stress_hits'] + item['is_night'] * 0.5) * 1.5)

        word_len = item['word_count']
        energy_base = 6.0 if word_len > 30 else (5.0 if word_len > 10 else (4.0 if word_len > 3 else 2.5))
        energy_index = min(10.0, energy_base + (item['energy_hits'] * 2 + item['emoji_count'] * 0.5) * 0.5 + delay_score * 0.5)

        openness_raw = (
            item['has_question'] * 1.5
            + item['word_count'] * 0.05
            + item['emoji_count'] * 0.3
            - item['closing_hits'] * 2
            + delay_score * 0.3
        )
        openness_index = min(10.0, max(0.0, 5.0 + openness_raw))

        scores.append({
            'dt': item['dt'],
            'timestamp_ms': item['timestamp_ms'],
            'mood': round(mood_index, 2),
            'anxiety': round(anxiety_index, 2),
            'energy': round(energy_index, 2),
            'openness': round(openness_index, 2),
            'word_count': item['word_count'],
            'emoji_count': item['emoji_count'],
            'is_night': item['is_night'],
            'response_delay_min': item['response_delay_min']
        })

    return scores


def aggregate_by_day(scores):
    days = {}

    for s in scores:
        day = s['dt'].date()

        if day not in days:
            days[day] = {'mood': [], 'anxiety': [], 'energy': [], 'openness': []}

        for key in ('mood', 'anxiety', 'energy', 'openness'):
            days[day][key].append(s[key])

    result = []

    for day in sorted(days.keys()):
        d = days[day]
        result.append({
            'date': day,
            'mood': round(sum(d['mood']) / len(d['mood']), 2),
            'anxiety': round(sum(d['anxiety']) / len(d['anxiety']), 2),
            'energy': round(sum(d['energy']) / len(d['energy']), 2),
            'openness': round(sum(d['openness']) / len(d['openness']), 2),
            'msg_count': len(d['mood'])
        })

    return result


def current_window(scores, hours=72):
    if not scores:
        return {}

    cutoff = scores[-1]['dt'] - datetime.timedelta(hours=hours)
    window = [s for s in scores if s['dt'] >= cutoff] or scores[-20:]

    def avg(key):
        vals = [s[key] for s in window]

        return round(sum(vals) / len(vals), 2)

    return {
        'mood': avg('mood'),
        'anxiety': avg('anxiety'),
        'energy': avg('energy'),
        'openness': avg('openness'),
        'sample_size': len(window)
    }


def _linear_trend(values):
    n = len(values)

    if n < 2:
        return 0.0

    x_mean = (n - 1) / 2.0
    y_mean = sum(values) / n
    num = sum((i - x_mean) * (values[i] - y_mean) for i in range(n))
    den = sum((i - x_mean) ** 2 for i in range(n))

    return num / den if den else 0.0


def _moving_average(values, window=5):
    window = max(1, min(window, len(values)))
    result = []

    for i in range(len(values)):
        chunk = values[max(0, i - window + 1):i + 1]
        result.append(sum(chunk) / len(chunk))

    return result


def _std(values):
    if len(values) < 2:
        return 0.0

    mean = sum(values) / len(values)

    return math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))


def forecast(daily_scores, days_ahead=7):
    if not daily_scores or len(daily_scores) < 3:
        return []

    metrics = ['mood', 'anxiety', 'energy', 'openness']
    last_date = daily_scores[-1]['date']
    recent = daily_scores[-min(14, len(daily_scores)):]
    forecasts = []

    for d in range(1, days_ahead + 1):
        entry = {'date': last_date + datetime.timedelta(days=d)}

        for metric in metrics:
            values = [r[metric] for r in recent]
            smoothed = _moving_average(values, window=5)
            trend = _linear_trend(smoothed)
            projected = max(0.0, min(10.0, smoothed[-1] + trend * d))
            uncertainty = min(3.0, _std(values) * math.sqrt(d) * 0.5)

            entry[metric] = round(projected, 2)
            entry[f'{metric}_low'] = round(max(0.0, projected - uncertainty), 2)
            entry[f'{metric}_high'] = round(min(10.0, projected + uncertainty), 2)

        forecasts.append(entry)

    return forecasts


def spike_risk(daily_scores):
    if len(daily_scores) < 5:
        return {'decline_probability': None, 'reason': 'not enough data'}

    recent = daily_scores[-5:]
    mood_trend = _linear_trend([r['mood'] for r in recent])
    anxiety_trend = _linear_trend([r['anxiety'] for r in recent])

    risk = 0.0

    if mood_trend < -0.3:
        risk += 0.4

    if mood_trend < -0.6:
        risk += 0.2

    if anxiety_trend > 0.3:
        risk += 0.2

    if recent[-1]['mood'] < 4.0:
        risk += 0.2

    direction = 'rising' if mood_trend > 0.1 else ('falling' if mood_trend < -0.1 else 'stable')

    return {
        'decline_probability': round(min(1.0, risk), 2),
        'mood_trend': round(mood_trend, 3),
        'anxiety_trend': round(anxiety_trend, 3),
        'direction': direction
    }


def _session_path(name):
    os.makedirs(SESSIONS_DIR, exist_ok=True)

    return os.path.join(SESSIONS_DIR, f'{name}.json')


def _serialize(obj):
    if isinstance(obj, (datetime.date, datetime.datetime)):
        return obj.isoformat()
    raise TypeError(f'Not serializable: {type(obj)}')


def save_session(name, messages, daily, current, risk, forecasts):
    data = {
        'name': name,
        'saved_at': datetime.datetime.now().isoformat(),
        'message_count': len(messages),
        'daily': daily,
        'current': current,
        'risk': risk,
        'forecasts': forecasts
    }

    path = _session_path(name)

    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=_serialize)

    return path


def load_session(name):
    path = _session_path(name)

    if not os.path.exists(path):
        return

    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def list_sessions():
    os.makedirs(SESSIONS_DIR, exist_ok=True)

    return sorted(f[:-5] for f in os.listdir(SESSIONS_DIR) if f.endswith('.json'))


try:
    from rich.console import Console as _RichConsole
    from rich.table import Table as _RichTable
    from rich import box as _rich_box
    _RICH_OK = True
except ImportError:
    _RICH_OK = False

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as _mpl
    import matplotlib.dates as _mdates
    _MPL_OK = True
except ImportError:
    _MPL_OK = False


_console = _RichConsole() if _RICH_OK else None


def _bar(value, max_val=10.0, width=20):
    filled = max(0, min(width, int((value / max_val) * width)))

    return '█' * filled + '░' * (width - filled)


def _trend_arrow(values):
    if len(values) < 2:
        return '→'
    delta = values[-1] - (values[-3] if len(values) >= 3 else values[0])

    return '↗' if delta > 0.5 else ('↘' if delta < -0.5 else '→')


def print_current_state(current, daily, risk):
    _console.print()
    _console.rule('[bold cyan]MindTrace[/bold cyan]')
    _console.print()

    mood_arrow = _trend_arrow([d['mood'] for d in daily])
    anx_arrow = _trend_arrow([d['anxiety'] for d in daily])
    energy_arrow = _trend_arrow([d['energy'] for d in daily])
    open_arrow = _trend_arrow([d['openness'] for d in daily])

    _console.print('[bold]Current State[/bold]  (last 72 hours)\n')
    _console.print(f"  Mood        {_bar(current['mood'])}  {current['mood']:.1f}/10  {mood_arrow}")
    _console.print(f"  Anxiety     {_bar(current['anxiety'])}  {current['anxiety']:.1f}/10  {anx_arrow}")
    _console.print(f"  Energy      {_bar(current['energy'])}  {current['energy']:.1f}/10  {energy_arrow}")
    _console.print(f"  Openness    {_bar(current['openness'])}  {current['openness']:.1f}/10  {open_arrow}")
    _console.print()

    direction = risk.get('direction', 'stable')
    prob = risk.get('decline_probability')
    prob_str = f'{int(prob * 100)}%' if prob is not None else 'n/a'
    color = 'green' if direction == 'rising' else ('red' if direction == 'falling' else 'yellow')

    _console.print(
        f'[bold]Trend:[/bold]  [{color}]{direction.upper()}[/{color}]    '
        f'[bold]Decline risk:[/bold]  {prob_str}'
    )
    _console.print()


def print_events(daily):
    if len(daily) < 3:
        return

    _console.print('[bold]Key Events[/bold]\n')

    events = []

    for i in range(1, len(daily)):
        delta = daily[i]['mood'] - daily[i - 1]['mood']

        if abs(delta) >= 1.5:
            events.append((daily[i]['date'], '↑' if delta > 0 else '↓', abs(delta), daily[i]['mood']))

    for date, arrow, magnitude, mood in events[-5:]:
        color = 'green' if arrow == '↑' else 'red'
        _console.print(
            f'  [{color}]{arrow}[/{color}]  {date}  '
            f'mood shift  {magnitude:.1f} pts  →  {mood:.1f}/10'
        )

    if not events:
        _console.print('  No significant mood shifts detected.')

    _console.print()


def print_forecast(forecasts):
    if not forecasts:
        return

    _console.print('[bold]Forecast[/bold]\n')

    table = _RichTable(box=_rich_box.SIMPLE, show_header=True, header_style='bold')
    table.add_column('Date')
    table.add_column('Mood', justify='right')
    table.add_column('Anxiety', justify='right')
    table.add_column('Energy', justify='right')
    table.add_column('Openness', justify='right')

    for f in forecasts:
        table.add_row(
            str(f['date']),
            f"{f['mood']:.1f}  [{f['mood_low']:.1f}–{f['mood_high']:.1f}]",
            f"{f['anxiety']:.1f}",
            f"{f['energy']:.1f}",
            f"{f['openness']:.1f}"
        )

    _console.print(table)
    _console.print()


def plot_terminal(daily):
    if not daily:
        return

    _console.print('[bold]Daily Overview[/bold]\n')

    for d in daily:
        _console.print(f"  {d['date']}  {_bar(d['mood'], width=15)}  mood {d['mood']:.1f}  anxiety {d['anxiety']:.1f}")

    _console.print()


def export_png(daily, forecasts, output_path):
    if not _MPL_OK:
        _console.print('[yellow]matplotlib not installed — skipping PNG export.[/yellow]')
        return

    fig, axes = _mpl.subplots(2, 2, figsize=(14, 8))
    fig.patch.set_facecolor('#0d0d0d')
    fig.suptitle('MindTrace — Mental State Analysis', color='white', fontsize=14, y=0.98)

    metrics = [
        ('mood', 'Mood', '#4fc3f7', axes[0][0]),
        ('anxiety', 'Anxiety', '#ef5350', axes[0][1]),
        ('energy', 'Energy', '#66bb6a', axes[1][0]),
        ('openness', 'Openness', '#ab47bc', axes[1][1])
    ]

    hist_dates = [d['date'] for d in daily]
    fore_dates = [f['date'] for f in forecasts]

    for key, label, color, ax in metrics:
        ax.set_facecolor('#1a1a1a')
        ax.tick_params(colors='gray')
        ax.spines[:].set_color('#333333')
        ax.plot(hist_dates, [d[key] for d in daily], color=color, linewidth=1.5, label='History')

        if forecasts:
            fore_vals = [f[key] for f in forecasts]
            ax.plot(fore_dates, fore_vals, color=color, linewidth=1.5, linestyle='--', label='Forecast')
            ax.fill_between(fore_dates, [f[f'{key}_low'] for f in forecasts],
                            [f[f'{key}_high'] for f in forecasts], alpha=0.2, color=color)

        ax.set_title(label, color='white')
        ax.set_ylim(0, 10)
        ax.xaxis.set_major_formatter(_mdates.DateFormatter('%m-%d'))
        ax.xaxis.set_major_locator(_mdates.WeekdayLocator(interval=1))
        _mpl.setp(ax.xaxis.get_majorticklabels(), rotation=30, color='gray')
        ax.legend(fontsize=8, facecolor='#1a1a1a', labelcolor='white')

    _mpl.tight_layout()
    _mpl.savefig(output_path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    _mpl.close(fig)

    _console.print(f'[green]Chart saved:[/green]  {output_path}')


def _fix_session_dates(data):
    def fix_list(lst, key):
        result = []

        for item in lst:
            item = dict(item)

            if isinstance(item.get(key), str):
                try:
                    item[key] = datetime.date.fromisoformat(item[key])
                except Exception:
                    pass
            result.append(item)

        return result

    data['daily'] = fix_list(data['daily'], 'date')
    data['forecasts'] = fix_list(data.get('forecasts', []), 'date')

    return data


def cmd_analyze(args):
    if not os.path.exists(args.file):
        _console.print(f'[red]File not found:[/red]  {args.file}')
        sys.exit(1)

    _console.print(f'[cyan]Loading[/cyan]  {args.file}')

    messages = load_json(args.file, audio_dir=args.audio_dir)

    if args.transcribe and args.audio_dir:
        _console.print('[cyan]Transcribing audio...[/cyan]')
        lang = detect_language(messages)
        messages = transcribe_all(messages, lang=lang)

    if args.update:
        extra = load_manual_update(args.update)
        messages = sorted(messages + extra, key=lambda m: m['timestamp_ms'])

    lang = detect_language(messages)
    _console.print(f'[cyan]Analyzing[/cyan]  {len(messages)} messages  [dim](language: {lang})[/dim]')

    analyzed = analyze_messages(messages, lang=lang)
    scores = compute_scores(analyzed, lang=lang)
    daily = aggregate_by_day(scores)
    cur = current_window(scores)
    risk = spike_risk(daily)
    forecasts = forecast(daily, days_ahead=args.forecast_days)

    print_current_state(cur, daily, risk)
    print_events(daily)

    if args.forecast_days > 0:
        print_forecast(forecasts)

    if not args.no_chart:
        plot_terminal(daily)

    if args.export:
        export_png(daily, forecasts, args.export)

    if args.session:
        path = save_session(args.session, messages, daily, cur, risk, forecasts)
        _console.print(f'[green]Session saved:[/green]  {path}')


def cmd_update(args):
    if args.interactive:
        _console.print('[cyan]Interactive update mode. Blank line to finish.[/cyan]\n')
        entries = []

        while True:
            content = input('Message (blank to stop): ').strip()

            if not content:
                break
            time_str = input('Time (YYYY-MM-DD HH:MM, blank = now): ').strip()
            dt = datetime.datetime.fromisoformat(time_str) if time_str else datetime.datetime.now()
            sender = input('Sender (ikra / you, blank = ikra): ').strip() or IKRA
            entries.append({'dt': dt.isoformat(), 'content': content, 'sender': sender})

        if not entries:
            return

        tmp = '/tmp/mindtrace_update.json'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(entries, f, ensure_ascii=False)
        extra = load_manual_update(tmp)

    elif args.message:
        dt = datetime.datetime.fromisoformat(args.time) if args.time else datetime.datetime.now()
        extra = [{
            'dt': dt,
            'timestamp_ms': int(dt.timestamp() * 1000),
            'sender': args.sender or IKRA,
            'type': 'text',
            'content': args.message,
            'reactions': [],
            'audio_path': None
        }]

    else:
        _console.print('[red]Provide --message or --interactive.[/red]')
        sys.exit(1)

    scores = compute_scores(analyze_messages(extra))

    if scores:
        latest = scores[-1]
        _console.print()
        _console.print('[bold]Added message.[/bold]  New score snapshot:')
        _console.print(f"  Mood      {latest['mood']:.1f}/10")
        _console.print(f"  Anxiety   {latest['anxiety']:.1f}/10")
        _console.print(f"  Energy    {latest['energy']:.1f}/10")
        _console.print(f"  Openness  {latest['openness']:.1f}/10")
        _console.print()


def cmd_report(args):
    data = load_session(args.session)

    if data is None:
        _console.print(f'[red]Session not found:[/red]  {args.session}')
        sys.exit(1)

    data = _fix_session_dates(data)

    print_current_state(data['current'], data['daily'], data['risk'])
    print_events(data['daily'])
    print_forecast(data['forecasts'])

    if not args.no_chart:
        plot_terminal(data['daily'])

    if args.export:
        export_png(data['daily'], data['forecasts'], args.export)


def cmd_sessions(args):
    sessions = list_sessions()

    if not sessions:
        _console.print('No saved sessions.')
        return

    _console.print('[bold]Saved sessions:[/bold]\n')

    for s in sessions:
        _console.print(f'  {s}')

    _console.print()


def main():
    parser = argparse.ArgumentParser(
        prog='mindtrace',
        description='MindTrace — mental state analyzer for Instagram chats'
    )

    sub = parser.add_subparsers(dest='command', required=True)

    p_analyze = sub.add_parser('analyze', help='Analyze a chat JSON file')
    p_analyze.add_argument('--file', required=True)
    p_analyze.add_argument('--audio-dir')
    p_analyze.add_argument('--transcribe', action='store_true')
    p_analyze.add_argument('--update')
    p_analyze.add_argument('--session')
    p_analyze.add_argument('--forecast-days', type=int, default=7)
    p_analyze.add_argument('--no-chart', action='store_true')
    p_analyze.add_argument('--export')

    p_update = sub.add_parser('update', help='Add new messages to a session')
    p_update.add_argument('--session', required=True)
    p_update.add_argument('--message')
    p_update.add_argument('--time')
    p_update.add_argument('--sender', default=IKRA)
    p_update.add_argument('--interactive', action='store_true')

    p_report = sub.add_parser('report', help='Show a saved session')
    p_report.add_argument('--session', required=True)
    p_report.add_argument('--no-chart', action='store_true')
    p_report.add_argument('--export')

    sub.add_parser('sessions', help='List saved sessions')

    args = parser.parse_args()

    if args.command == 'analyze':
        cmd_analyze(args)

    elif args.command == 'update':
        cmd_update(args)

    elif args.command == 'report':
        cmd_report(args)

    elif args.command == 'sessions':
        cmd_sessions(args)


if __name__ == '__main__':
    main()
