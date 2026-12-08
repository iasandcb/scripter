"""Plan and apply cuts that tighten a talking-head video.

`plan_cuts` is pure: word timings plus a config become a list of cuts.
Nothing here reads the transcript aloud into a log. The render step keeps
audio and the typing video on the same edited timeline, and `.words.json`
stays on the original timeline so `--resume` can align again.
"""
import json
import math
import re
import subprocess
from pathlib import Path
from typing import NamedTuple


# Pauses longer than this are shortened. A lecture breath under a second stays.
DEFAULT_MIN_PAUSE = 1.5
# Silence left in place of a removed pause, so sentences are not butt-joined.
DEFAULT_KEEP_GAP = 0.4
# Fade in and out at each join. Short enough that it does not shift duration.
DEFAULT_FADE = 0.015
# A 그/뭐/이제/근데 is "detached" when the neighboring content word is at least
# this far away (or the neighbor is itself only a hesitation).
DEFAULT_ISOLATION = 0.45
# Swallow only sub-phoneme silences when two cuts almost meet. Real words are
# longer than this, and cuts are never allowed to cover a kept word.
MIN_BRIDGE = 0.03
MIN_CUT = 0.02

# Whole-token hesitations. 에/아/그 are not here: 에 attaches as a particle,
# 아 starts real sentences, 그/뭐/이제/근데 are usually demonstratives or
# conjunctions. 억 is handled separately so "삼천 억 원" survives.
PURE_FILLER = re.compile(r'(?:어|음|으|흠)+')
AMBIGUOUS = frozenset({'그', '뭐', '이제', '근데'})
LAUGHTER_CORE = re.compile(
    r'(?:[ㅎㅋ]+|(?:하|흐|히|호|헤|크|허|킥|깔|껄|푸하|푸흡){2,}|(?:ha){2,}|(?:he){2,}|lol+)',
    re.IGNORECASE)
LAUGH_TAGS = ('웃음', 'laugh', 'lol', 'haha', 'hehe', '하하', '흐흐', '히히',
              '호호', '헤헤', '크크', 'ㅋㅋ', 'ㅎㅎ', '킥킥', '푸하', '깔깔', '껄껄')
BRACKET = re.compile(r'[\[\(【]([^\]\)】]*)[\]\)】]')
EDGE = ' \t\r\n"\'“”‘’()[]{}「」『』<>.,!?…~·ㆍ、。！？：:；;·'
NUMBER = re.compile(r'(?:[0-9]+|[일이삼사오육칠팔구십백천만조영공]+)')
COUNTERS = frozenset({
    '원', '명', '개', '달러', '불', '퍼센트', '프로', '배', '년', '월', '일',
    '시', '분', '초', '번', '마리', '대', '권', '장', '쪽', '포인트',
})
REASONS = ('filler', 'laughter', 'pause')


class TightenConfig(NamedTuple):
    min_pause: float = DEFAULT_MIN_PAUSE
    keep_gap: float = DEFAULT_KEEP_GAP
    fade: float = DEFAULT_FADE
    ambiguous: bool = False
    extra_fillers: tuple = ()
    isolation: float = DEFAULT_ISOLATION


class Cut(NamedTuple):
    start: float
    end: float
    reason: str
    text: str = ''


def validate_config(config):
    """Reject thresholds that would delete every breath or invert the fade."""
    if not _finite(config.min_pause) or config.min_pause <= 0:
        raise ValueError('쉼 기준(--tighten-min-pause)은 0보다 큰 초여야 합니다.')
    if not _finite(config.keep_gap) or config.keep_gap < 0 or config.keep_gap >= config.min_pause:
        raise ValueError('남길 쉼(--tighten-keep-gap)은 0 이상이고 쉼 기준보다 짧아야 합니다.')
    if not _finite(config.fade) or not 0 <= config.fade <= 0.1:
        raise ValueError('페이드(--tighten-fade)는 0 이상 0.1초 이하여야 합니다.')
    if not _finite(config.isolation) or config.isolation < 0:
        raise ValueError('추임새 간격(--tighten-isolation)은 0 이상의 초여야 합니다.')


def parse_extra(value):
    """Comma-separated standalone tokens. Empty pieces are dropped."""
    if not value:
        return ()
    return tuple(dict.fromkeys(part.strip() for part in str(value).split(',') if part.strip()))


def summary_line(cuts, dry_run=False, report_name=''):
    """One log line: how many cuts and how many seconds, never the words."""
    label = '타이트닝 미리보기' if dry_run else '타이트닝'
    removed = removed_seconds(cuts)
    suffix = f' ({report_name})' if report_name else ''
    return f'{label}: {len(cuts)}곳, {removed:.1f}초 제거{suffix}'


def removed_seconds(cuts):
    return sum(cut.end - cut.start for cut in cuts)


def edited_duration(duration, cuts):
    return max(0.0, duration - removed_seconds(cuts))


def plan_cuts(words, duration, config=None):
    """Cuts on `[0, duration]` from word timings.

    Each word is a mapping with `text`, `start`, and `end` (seconds).
    `protect=True` (a formula span) is never classified as filler or laughter.
    Pauses longer than `min_pause` keep `keep_gap` seconds of silence on the
    side of the next word (or, at the end of the clip, just after the last
    word). Filler and laughter words are removed even inside a short gap.
    Returned cuts do not overlap and do not cover a kept word.
    """
    config = config or TightenConfig()
    duration = float(duration)
    if not _finite(duration) or duration <= 0:
        return []
    # Blank tokens are not speech and not a cut of their own. Leaving them in
    # would split a real pause into pieces the threshold might keep.
    prepared = [word for word in _prepare(words, duration)
                if word['protect'] or _is_laughter(word['text']) or _token_core(word['text'])]
    kinds = [_classify(index, prepared, config) for index in range(len(prepared))]
    kept = merge_intervals([
        (word['start'], word['end'])
        for word, kind in zip(prepared, kinds) if kind is None and word['end'] > word['start']
    ])
    dropped = []
    for word, kind in zip(prepared, kinds):
        if kind is None:
            continue
        reason, label = kind
        for start, end in _subtract([(word['start'], word['end'])], kept):
            if end - start >= MIN_CUT:
                dropped.append(Cut(start, end, reason, label))
    cuts = list(dropped)
    gaps = _gaps(kept, duration)
    for start, end, where in gaps:
        cuts.extend(_pause_cuts(start, end, where, dropped, config))
    return _finalize(cuts, kept)


def remap_time(moment, cuts):
    """Original clip time to the edited timeline. Times inside a cut map to
    the join point at the start of that cut."""
    removed = 0.0
    for cut in cuts:
        if cut.end <= moment:
            removed += cut.end - cut.start
        elif cut.start < moment:
            return cut.start - removed
        else:
            break
    return moment - removed


def remap_stream(stream, cuts):
    """Drop events that fall inside a cut and shift the rest earlier."""
    if not cuts:
        return list(stream)
    remapped = []
    for item in stream:
        moment = item[-1]
        if _inside(moment, cuts):
            continue
        remapped.append((*item[:-1], remap_time(moment, cuts)))
    return remapped


def kept_ranges(duration, cuts):
    """Clip-relative `[start, end)` pieces that remain after `cuts`."""
    ranges = []
    cursor = 0.0
    for cut in cuts:
        if cut.start > cursor:
            ranges.append((cursor, cut.start))
        cursor = max(cursor, cut.end)
    if cursor < duration - 1e-6:
        ranges.append((cursor, duration))
    return [(start, end) for start, end in ranges if end - start >= MIN_CUT]


def format_clock(seconds):
    """`HH:MM:SS.mmm` for a reviewable timestamp."""
    if not _finite(seconds) or seconds < 0:
        seconds = 0.0
    total_ms = int(round(seconds * 1000))
    hours, total_ms = divmod(total_ms, 3_600_000)
    minutes, total_ms = divmod(total_ms, 60_000)
    secs, millis = divmod(total_ms, 1000)
    return f'{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}'


def write_report(path, cuts, duration, config, dry_run, offset=0.0, applied=None):
    """JSON beside the other job outputs. Times are source-audio seconds
    (`offset` is `--start`), so they line up with `.words.json`.

    `dry_run` means the user asked not to cut. `applied` means this run
    actually moved the video or chapter timeline. A `--no-video` run records
    the plan and leaves both the video and `applied` untouched.
    """
    if applied is None:
        applied = not dry_run
    removed = removed_seconds(cuts)
    payload = {
        'version': 1,
        'applied': bool(applied),
        'dry_run': bool(dry_run),
        'time_base': 'source',
        'range_start': round(float(offset), 3),
        'source_duration': round(float(duration), 3),
        'edited_duration': round(edited_duration(duration, cuts), 3),
        'removed_seconds': round(removed, 3),
        'cut_count': len(cuts),
        'min_pause': config.min_pause,
        'keep_gap': config.keep_gap,
        'fade': config.fade,
        'ambiguous': bool(config.ambiguous),
        'isolation': config.isolation,
        'extra_fillers': list(config.extra_fillers),
        'counts': _count_reasons(cuts),
        'cuts': [_cut_record(cut, offset) for cut in cuts],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return path


def audio_filter(ranges, offset, fade):
    """ffmpeg `filter_complex` that concatenates `ranges` with a short fade.

    Fades sit inside each piece, so the sum of the piece lengths is the
    output length. An overlapping crossfade would drift away from the video.
    """
    if not ranges:
        raise ValueError('붙일 구간이 없습니다.')
    parts, labels = [], []
    for index, (start, end) in enumerate(ranges):
        length = end - start
        fade_d = min(fade, length / 3) if fade > 0 and length > 0.03 else 0.0
        chain = (f'atrim=start={offset + start:.3f}:end={offset + end:.3f},'
                 f'asetpts=PTS-STARTPTS')
        if fade_d >= 0.001:
            chain += (f',afade=t=in:st=0:d={fade_d:.3f}:curve=qsin,'
                      f'afade=t=out:st={max(0.0, length - fade_d):.3f}:d={fade_d:.3f}:curve=qsin')
        parts.append(f'[0:a]{chain}[a{index}]')
        labels.append(f'[a{index}]')
    parts.append(''.join(labels) + f'concat=n={len(labels)}:v=0:a=1[outa]')
    return ';'.join(parts)


def assemble_audio(source, destination, ranges, offset, fade):
    """Write `ranges` (clip-relative) from `source`.

    A `.flac` destination keeps the mono channel layout, so the video encode
    does not log a guessed layout. Any other suffix is 16-bit PCM.
    """
    if not ranges:
        raise RuntimeError('타이트닝 후 남는 음성이 없습니다.')
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    codec = 'flac' if destination.suffix.lower() == '.flac' else 'pcm_s16le'
    cmd = [
        'ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
        '-i', str(source), '-filter_complex', audio_filter(ranges, offset, fade),
        '-map', '[outa]', '-ar', '48000', '-ac', '1', '-c:a', codec,
        str(destination),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not destination.is_file() or destination.stat().st_size <= 0:
        detail = (result.stderr or '').strip().splitlines()
        tail = detail[-1] if detail else f'exit {result.returncode}'
        raise RuntimeError(f'잘라 붙인 음성을 만들지 못했습니다: {tail}')
    return destination


def _prepare(words, duration):
    prepared = []
    for word in words:
        try:
            start, end = float(word['start']), float(word['end'])
        except (KeyError, TypeError, ValueError):
            continue
        if not _finite(start) or not _finite(end):
            continue
        start, end = max(0.0, start), min(duration, end)
        if end <= start:
            continue
        prepared.append({
            'text': '' if word.get('text') is None else str(word.get('text')),
            'start': start,
            'end': end,
            'protect': bool(word.get('protect')),
        })
    prepared.sort(key=lambda item: (item['start'], item['end']))
    return prepared


def _classify(index, words, config):
    """`(reason, short label)` or None when the word stays."""
    word = words[index]
    if word['protect']:
        return None
    text = word['text']
    if _is_laughter(text):
        return 'laughter', _laughter_label(text)
    core = _token_core(text)
    if not core:
        return None
    if PURE_FILLER.fullmatch(core):
        return 'filler', core
    if core == '억' or re.fullmatch(r'억{2,4}', core):
        if re.fullmatch(r'억{2,4}', core) or not _number_adjacent(index, words):
            return 'filler', core
        return None
    if core in config.extra_fillers:
        return 'filler', core
    if config.ambiguous and core in AMBIGUOUS and not _attached(index, words, config):
        return 'filler', core
    return None


def _squash(text):
    return re.sub(r'\s+', '', re.sub(r'[ㅡ~—]+', '', text))


def _token_core(text):
    """The token with punctuation and elongation marks removed.

    Internal spaces go too, so a single whisper token like ``ㅎ ㅎ`` or ``어 어``
    is judged as one hesitation instead of being kept as an unknown word.
    """
    raw = str(text).strip()
    if not raw:
        return ''
    inners = BRACKET.findall(raw)
    outside = _squash(BRACKET.sub('', raw).strip(EDGE))
    if outside:
        return outside
    if len(inners) == 1:
        return _squash(inners[0].strip(EDGE))
    return ''


def _is_laughter(text):
    raw = str(text).strip()
    if not raw:
        return False
    inners = BRACKET.findall(raw)
    outside = _token_core(BRACKET.sub('', raw))
    # A bracket cue with real words beside it is speech that mentions a tag,
    # not a laughter-only token. Word-level timings usually split those.
    if inners and not outside and any(_laugh_label(inner) for inner in inners):
        return True
    core = _token_core(raw)
    return bool(core) and bool(LAUGHTER_CORE.fullmatch(core))


def _laugh_label(inner):
    folded = re.sub(r'[^0-9A-Za-z가-힣ㅎㅋ]', '', inner).lower()
    return any(tag in folded for tag in LAUGH_TAGS)


def _laughter_label(text):
    core = _token_core(text)
    if core and LAUGHTER_CORE.fullmatch(core):
        return core[:12]
    for inner in BRACKET.findall(str(text)):
        if _laugh_label(inner):
            folded = re.sub(r'[^0-9A-Za-z가-힣ㅎㅋ]', '', inner).lower()
            return (folded or '웃음')[:12]
    return '웃음'


def _numberish(text):
    core = _token_core(text).replace(',', '')
    return bool(core) and bool(NUMBER.fullmatch(core))


def _counterish(text):
    return _token_core(text) in COUNTERS


def _number_adjacent(index, words):
    if index > 0 and _numberish(words[index - 1]['text']):
        return True
    if index + 1 < len(words) and (_numberish(words[index + 1]['text']) or _counterish(words[index + 1]['text'])):
        return True
    return False


def _soft(index, words, config):
    """A neighbor that is not content: laughter, a pure hesitation, or
    (when enabled) another ambiguous token."""
    text = words[index]['text']
    if _is_laughter(text):
        return True
    core = _token_core(text)
    if not core:
        return False
    if PURE_FILLER.fullmatch(core) or core == '억' or re.fullmatch(r'억{2,4}', core):
        return True
    if core in config.extra_fillers:
        return True
    return bool(config.ambiguous and core in AMBIGUOUS)


def _attached(index, words, config):
    """True when a short gap glues this token to a real word on either side."""
    word = words[index]

    def glued(neighbor, gap):
        if gap >= config.isolation:
            return False
        return not _soft(neighbor, words, config)

    if index > 0 and glued(index - 1, word['start'] - words[index - 1]['end']):
        return True
    if index + 1 < len(words) and glued(index + 1, words[index + 1]['start'] - word['end']):
        return True
    return False


def _gaps(kept, duration):
    if not kept:
        return [(0.0, duration, 'trailing')]
    gaps = [(0.0, kept[0][0], 'leading')]
    for previous, following in zip(kept, kept[1:]):
        gaps.append((previous[1], following[0], 'middle'))
    gaps.append((kept[-1][1], duration, 'trailing'))
    return [(start, end, where) for start, end, where in gaps if end - start > 1e-4]


def _pause_cuts(gap_start, gap_end, where, dropped, config):
    if gap_end - gap_start <= config.min_pause:
        return []
    silence = _subtract(
        [(gap_start, gap_end)],
        [(cut.start, cut.end) for cut in dropped if cut.end > gap_start and cut.start < gap_end])
    extra = sum(end - start for start, end in silence) - config.keep_gap
    if extra <= MIN_CUT:
        return []
    # Keep the breath just before the next word. At the very end of the clip
    # there is no next word, so keep the breath just after the last word.
    spans = list(reversed(silence)) if where == 'trailing' else list(silence)
    cuts, remaining = [], extra
    for start, end in spans:
        if remaining <= 1e-6:
            break
        take = min(end - start, remaining)
        if where == 'trailing':
            cut_start, cut_end = end - take, end
        else:
            cut_start, cut_end = start, start + take
        if cut_end - cut_start >= MIN_CUT:
            cuts.append(Cut(cut_start, cut_end, 'pause', ''))
        remaining -= take
    return cuts


def _finalize(cuts, kept):
    """Merge, then round inward so a cut never grows into a kept word."""
    merged = _excise(_merge(cuts, kept), kept)
    inward = []
    for cut in merged:
        start = math.ceil(cut.start * 1000 - 1e-9) / 1000
        end = math.floor(cut.end * 1000 + 1e-9) / 1000
        if end - start >= MIN_CUT:
            inward.append(Cut(start, end, cut.reason, cut.text))
    return _excise(_merge(inward, kept), kept)


def _excise(cuts, kept):
    kept_spans = [(start, end) for start, end in kept]
    excised = []
    for cut in cuts:
        for start, end in _subtract([(cut.start, cut.end)], kept_spans):
            if end - start >= MIN_CUT:
                excised.append(Cut(start, end, cut.reason, cut.text))
    return excised


def _merge(cuts, kept):
    ordered = sorted(cuts, key=lambda cut: (cut.start, cut.end))
    merged = []
    for cut in ordered:
        if cut.end - cut.start < MIN_CUT:
            continue
        if not merged:
            merged.append(cut)
            continue
        previous = merged[-1]
        gap = cut.start - previous.end
        if gap > MIN_BRIDGE or _overlaps_kept(previous.end, cut.start, kept):
            if gap < -1e-6:
                merged[-1] = _combine(previous, cut)
            else:
                merged.append(cut)
        else:
            merged[-1] = _combine(previous, cut)
    return merged


def _combine(left, right):
    return Cut(left.start, max(left.end, right.end), _join_reasons(left.reason, right.reason),
               _join_text(left.text, right.text))


def _join_reasons(left, right):
    present = set(left.split('+')) | set(right.split('+'))
    return '+'.join(reason for reason in REASONS if reason in present)


def _join_text(left, right):
    parts = []
    for piece in (left, right):
        for token in piece.split():
            if token not in parts:
                parts.append(token)
    return ' '.join(parts)[:80]


def _overlaps_kept(start, end, kept):
    if end <= start:
        return False
    for kept_start, kept_end in kept:
        if kept_end <= start:
            continue
        if kept_start >= end:
            break
        if kept_start < end and kept_end > start:
            return True
    return False


def _subtract(spans, blocks):
    result = []
    for start, end in spans:
        pieces = [(start, end)]
        for block_start, block_end in blocks:
            nxt = []
            for piece_start, piece_end in pieces:
                if block_end <= piece_start or block_start >= piece_end:
                    nxt.append((piece_start, piece_end))
                    continue
                if piece_start < block_start:
                    nxt.append((piece_start, block_start))
                if block_end < piece_end:
                    nxt.append((block_end, piece_end))
            pieces = nxt
        result.extend((piece_start, piece_end) for piece_start, piece_end in pieces
                      if piece_end - piece_start > 1e-4)
    return result


def merge_intervals(spans):
    merged = []
    for start, end in sorted(spans):
        if end <= start:
            continue
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    return merged


def _inside(moment, cuts):
    for cut in cuts:
        if cut.start <= moment < cut.end:
            return True
        if cut.start > moment:
            return False
    return False


def _count_reasons(cuts):
    counts = {reason: 0 for reason in REASONS}
    counts['mixed'] = 0
    for cut in cuts:
        parts = cut.reason.split('+')
        if len(parts) == 1 and parts[0] in counts:
            counts[parts[0]] += 1
        else:
            counts['mixed'] += 1
    return counts


def _cut_record(cut, offset):
    start, end = cut.start + offset, cut.end + offset
    return {
        'start': round(start, 3),
        'end': round(end, 3),
        'start_at': format_clock(start),
        'end_at': format_clock(end),
        'reason': cut.reason,
        'saved': round(cut.end - cut.start, 3),
        'text': cut.text,
    }


def _finite(value):
    return isinstance(value, (int, float)) and value == value and value not in (float('inf'), float('-inf'))
