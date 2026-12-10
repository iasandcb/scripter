"""Korean SRT captions on the tightened timeline, and one YouTube captions.insert.

Cues are built from word times on the clip clock, the same clock as
`.words.json` before cuts. A cue never covers a removed interval. `tighten.remap_time`
then moves each end onto the video the viewer gets.

Uploading is separate from the picture. Slides stay free of burned-in
captions. A failed insert is a warning: the video job still completes.
The sidecar remembers a successful insert so a retry does not add a second track.
"""
import json
import time
from pathlib import Path

import tighten
from net import atomic_write, error_text


MIN_CUE = 1.0
MAX_CUE = 6.0
MAX_LINES = 2
LINE_CHARS = 18
LANGUAGE = 'ko'
TRACK_NAME = '한국어'
CAPTIONS_URL = 'https://www.googleapis.com/upload/youtube/v3/captions'
_SENTENCE = frozenset('.?!…。')
_PHRASE = frozenset(',，、;:')


def env_disabled(value):
    return str(value or '').strip().lower() in {'0', 'false', 'no', 'off'}


def resolve_captions_upload(disabled_flag, env_value):
    """On unless `--no-captions-upload` or SCRIPTER_CAPTIONS_UPLOAD=0. The flag wins."""
    if disabled_flag:
        return False
    return not env_disabled(env_value)


def apply_feature_args(args, environ):
    args.captions_upload = resolve_captions_upload(
        bool(getattr(args, 'no_captions_upload', False)),
        environ.get('SCRIPTER_CAPTIONS_UPLOAD', ''))
    return args


def words_from_tokens(tokens):
    """Stream tokens to `{text, start, end}` on the clip clock. Blanks are dropped."""
    words = []
    for token in tokens or []:
        if not isinstance(token, dict):
            continue
        if 'chars' in token:
            text = str(token.get('key') or '').strip()
        elif token.get('key') == '\0math' or 'source' in token:
            text = ' '.join(str(token.get('source') or '').split())
        else:
            text = ' '.join(str(token.get('text') or token.get('key') or '').split())
        if not text or not text.strip(' \t\n.?!…。,，、;:'):
            continue
        try:
            start = float(token['start'])
            end = float(token.get('end', start))
        except (KeyError, TypeError, ValueError):
            continue
        if end < start:
            end = start
        words.append({'text': text, 'start': start, 'end': end})
    words.sort(key=lambda word: (word['start'], word['end'], word['text']))
    return words


def _spans(cut):
    if isinstance(cut, dict):
        return float(cut['start']), float(cut['end'])
    return float(cut.start), float(cut.end)


def _removed(start, end, cuts):
    """Seconds of `[start, end)` that a cut takes away."""
    if end <= start:
        return 0.0
    removed = 0.0
    for cut in cuts or []:
        cut_start, cut_end = _spans(cut)
        overlap = min(end, cut_end) - max(start, cut_start)
        if overlap > 0:
            removed += overlap
    return removed


def _kept_word(word, cuts):
    span = word['end'] - word['start']
    if span <= 0:
        return True
    return span - _removed(word['start'], word['end'], cuts) >= 0.05


def _crosses_cut(start, end, cuts):
    """A cue from `start` to `end` would cover part of a removed interval."""
    return _removed(start, end, cuts) > 0.02


def _ends(text, marks):
    stripped = str(text or '').rstrip(' "\'”’')
    return bool(stripped) and stripped[-1] in marks


def wrap_lines(text, width=LINE_CHARS):
    """Greedy wrap. Korean characters count as one. Break on a space when one is near."""
    text = ' '.join(str(text or '').split())
    if not text:
        return []
    lines, rest = [], text
    while rest:
        if len(rest) <= width:
            lines.append(rest)
            break
        space = rest.rfind(' ', 0, width + 1)
        if space >= max(1, width // 2):
            take = space
        else:
            take = width
        chunk = rest[:take].strip()
        rest = rest[take:].strip()
        if chunk:
            lines.append(chunk)
    return lines


def _joined(words):
    return ' '.join(word['text'] for word in words)


def _duration(words):
    if not words:
        return 0.0
    return max(0.0, words[-1]['end'] - words[0]['start'])


def _too_big(words):
    if len(words) <= 1:
        return False
    if _duration(words) > MAX_CUE + 1e-6:
        return True
    return len(wrap_lines(_joined(words))) > MAX_LINES


def build_cues(words, cuts=None, duration=None):
    """Group words into cues, then shift them onto the edited timeline.

    A sentence or phrase ends a cue once it has lasted about a second.
    Nothing longer than about six seconds or two lines stays together, and a
    cue stops before a tighten cut instead of covering both sides.
    """
    cuts = list(cuts or [])
    kept = [word for word in words or [] if _kept_word(word, cuts)]
    groups, current = [], []

    def close():
        if current:
            groups.append(list(current))
            current.clear()

    for word in kept:
        if current and (_crosses_cut(current[0]['start'], word['end'], cuts) or _too_big(current + [word])):
            close()
        current.append(word)
        if _duration(current) + 1e-6 < MIN_CUE:
            continue
        if _ends(word['text'], _SENTENCE) or (_duration(current) >= 2.0 and _ends(word['text'], _PHRASE)):
            close()
    close()
    cues = []
    for group in groups:
        start, end = group[0]['start'], group[-1]['end']
        if _crosses_cut(start, end, cuts):
            continue
        edited_start = tighten.remap_time(start, cuts)
        edited_end = tighten.remap_time(end, cuts)
        if edited_end < edited_start:
            edited_end = edited_start
        text = '\n'.join(wrap_lines(_joined(group))[:MAX_LINES] or wrap_lines(_joined(group)))
        if not text:
            continue
        # A single overflowing word still has to be readable. Keep every line.
        if len(wrap_lines(_joined(group))) > MAX_LINES and len(group) == 1:
            text = '\n'.join(wrap_lines(_joined(group)))
        cues.append({'start': edited_start, 'end': edited_end, 'text': text})
    return _place(cues, duration)


def _place(cues, duration):
    """Monotonic cues inside the video. A tiny cue grows only up to the next cue."""
    ordered = sorted(cues, key=lambda cue: (cue['start'], cue['end'], cue['text']))
    if duration is not None:
        try:
            duration = float(duration)
        except (TypeError, ValueError):
            duration = None
        if duration is not None and (duration != duration or duration <= 0):
            duration = None
    placed = []
    for index, cue in enumerate(ordered):
        start = max(0.0, float(cue['start']))
        end = max(start, float(cue['end']))
        following = float(ordered[index + 1]['start']) if index + 1 < len(ordered) else None
        if end - start < 0.3:
            end = start + 0.3
            if following is not None:
                end = min(end, max(start, following))
        if duration is not None:
            if start >= duration:
                continue
            end = min(end, duration)
        if placed and start < placed[-1]['end']:
            start = placed[-1]['end']
        if end - start < 0.05:
            continue
        placed.append({
            'start': round(start, 3),
            'end': round(end, 3),
            'text': cue['text'],
        })
    return placed


def srt_time(seconds):
    total = int(round(max(0.0, float(seconds)) * 1000))
    hours, total = divmod(total, 3_600_000)
    minutes, total = divmod(total, 60_000)
    secs, millis = divmod(total, 1000)
    return f'{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}'


def format_srt(cues):
    blocks = []
    for index, cue in enumerate(cues or [], 1):
        blocks.append(f"{index}\n{srt_time(cue['start'])} --> {srt_time(cue['end'])}\n{cue['text']}\n")
    if not blocks:
        return ''
    return '\n'.join(blocks) + '\n'


def count_cues(text):
    return sum(1 for line in str(text or '').splitlines() if '-->' in line)


def write_srt(path, words, cuts=None, duration=None):
    """Write `<out>.srt`. Returns `(path, cue_count)`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cues = build_cues(words, cuts, duration)
    path.write_text(format_srt(cues), encoding='utf-8')
    return path, len(cues)


def sent_path(video):
    return Path(video).with_suffix('.captions-sent.json')


def load_sent(path):
    try:
        data = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, UnicodeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def already_uploaded(video, video_id):
    data = load_sent(sent_path(video))
    return data.get('youtube_video_id') == video_id and bool(data.get('caption_id'))


def mark_uploaded(video, video_id, caption_id, cues):
    payload = {
        'youtube_video_id': video_id,
        'caption_id': caption_id or 'sent',
        'language': LANGUAGE,
        'name': TRACK_NAME,
        'cues': int(cues),
        'sent_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }
    atomic_write(sent_path(video), json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    return payload


def upload_line(count):
    return f'자막 업로드: {int(count)}개 큐'


def _clip(error, limit=240):
    detail = ' '.join(str(error).split())
    if len(detail) > limit:
        detail = detail[:limit] + '…'
    return detail


def _multipart(video_id, srt):
    boundary = 'scripter-captions'
    meta = json.dumps({
        'snippet': {
            'videoId': video_id,
            'language': LANGUAGE,
            'name': TRACK_NAME,
            'isDraft': False,
        },
    }, ensure_ascii=False).encode('utf-8')
    payload = srt if isinstance(srt, bytes) else str(srt).encode('utf-8')
    body = b''.join([
        f'--{boundary}\r\n'.encode('ascii'),
        b'Content-Type: application/json; charset=UTF-8\r\n\r\n',
        meta, b'\r\n',
        f'--{boundary}\r\n'.encode('ascii'),
        b'Content-Type: application/octet-stream\r\n\r\n',
        payload, b'\r\n',
        f'--{boundary}--\r\n'.encode('ascii'),
    ])
    content_type = f'multipart/related; boundary={boundary}'
    return body, content_type


def _insert(credentials, video_id, srt, transport, sleep, attempts=3):
    body, content_type = _multipart(video_id, srt)
    url = CAPTIONS_URL + '?part=snippet&uploadType=multipart'
    refreshed = False
    last = None
    for attempt in range(attempts):
        headers = {
            'Authorization': credentials.authorization(),
            'Content-Type': content_type,
            'Content-Length': str(len(body)),
            'Accept': 'application/json',
        }
        try:
            try:
                status, _, payload = transport('POST', url, data=body, headers=headers, timeout=60)
            except TypeError:
                status, _, payload = transport('POST', url, body, headers, 60)
        except OSError as error:
            last = error
            if attempt + 1 == attempts:
                raise RuntimeError(f'자막 연결 실패: {error}') from error
            sleep(min(8, 2 ** attempt))
            continue
        if status in (200, 201):
            try:
                data = json.loads(payload.decode('utf-8') or '{}')
            except (UnicodeError, ValueError, AttributeError):
                data = {}
            caption_id = data.get('id') if isinstance(data, dict) else None
            if not caption_id:
                raise RuntimeError('자막 응답에 id가 없습니다.')
            return str(caption_id)
        if status == 401 and not refreshed:
            credentials.force_refresh()
            refreshed = True
            continue
        if status in (408, 429, 500, 502, 503, 504) and attempt + 1 < attempts:
            last = RuntimeError(f'HTTP {status}')
            sleep(min(8, 2 ** attempt))
            continue
        raise RuntimeError(f'자막 업로드 실패 (HTTP {status}): {error_text(payload)}')
    raise RuntimeError(f'자막 업로드 실패: {last}')


def deliver_captions(video, *, youtube_video_id, privacy='private', resend=False,
                     client_secret=None, token_file=None, transport=None, sleep=time.sleep,
                     log=print, attempts=3):
    """Upload `<video>.srt` once. Returns a status dict and does not raise.

    status is `sent`, `skipped`, or `failed`. The detail is safe to log.
    """
    def finish(status, detail):
        log(detail)
        return {'status': status, 'detail': detail, 'cues': 0}

    try:
        video = Path(video)
        if privacy not in (None, '', 'private'):
            return finish('skipped', 'private이 아닌 업로드에는 자막을 올리지 않습니다.')
        if not youtube_video_id:
            return finish('failed', '유튜브 영상 id가 없어 자막을 올리지 않습니다.')
        path = video.with_suffix('.srt')
        if not path.is_file() or path.stat().st_size <= 0:
            return finish('failed', f'자막 파일이 없어 올리지 않습니다: {path.name}')
        srt = path.read_text(encoding='utf-8')
        cues = count_cues(srt)
        if cues <= 0:
            return finish('failed', '자막 큐가 없어 올리지 않습니다.')
        if not resend and already_uploaded(video, youtube_video_id):
            return finish('skipped', f'자막은 이미 올렸습니다: {youtube_video_id}')
        if transport is None:
            from net import request as transport
        from youtube_upload import Credentials, resolve_client_secret, resolve_token_file
        secret = resolve_client_secret(client_secret)
        token = resolve_token_file(token_file)
        credentials = Credentials(secret, token, transport=transport, sleep=sleep)
        if not credentials.ready():
            return finish('failed', '유튜브 갱신 토큰이 없어 자막을 올리지 못했습니다. uv run scripter.py --youtube-auth 를 실행하세요.')
        caption_id = _insert(credentials, youtube_video_id, srt, transport, sleep, attempts=attempts)
        mark_uploaded(video, youtube_video_id, caption_id, cues)
        detail = upload_line(cues)
        log(detail)
        return {'status': 'sent', 'detail': detail, 'cues': cues, 'caption_id': caption_id}
    except Exception as error:
        return finish('failed', f'자막을 올리지 못했습니다. 영상은 유지합니다: {_clip(error)}')
