import base64
import json
import os
import stat
import tempfile
import time
import unittest
from email import message_from_bytes, policy
from pathlib import Path
from unittest.mock import patch

from density import (
    CHUNK_INSTRUCTIONS, DATA_ONLY, FULL_INSTRUCTIONS, GMAIL_SEND_SCOPE, SCOPE_HINT,
    align_report_timeline, already_sent, chunk_cues, deliver_saved_report, env_enabled,
    fallback_suggestions, filler_summary, format_clock, format_cues, format_report,
    generate_report, gmail_raw, local_stats, normalize_recipient, normalize_segments,
    parse_timed_transcript, report_paths, resolve_density, save_report,
)
from scripter import main, timed_transcript_from_output
from worker import process_job, retry_pending


ROOT = Path(__file__).resolve().parent
FIXTURE = ROOT / 'testdata' / 'dedup-captions.txt'


def response(payload):
    return {'status': 'completed', 'output': [{'type': 'message', 'content': [
        {'type': 'output_text', 'text': json.dumps(payload, ensure_ascii=False)}]}]}


def full_payload(**overrides):
    data = {
        'claims': ['시니어 개발자는 보험이다.'],
        'thesis_time': '01:52',
        'thesis_text': '시니어 개발자는 보험이다.',
        'segments': [
            {'start': '00:00', 'end': '01:52', 'label': 'filler', 'kind': 'warm-up', 'reason': '인사와 날씨'},
            {'start': '01:52', 'end': '02:05', 'label': 'core', 'kind': '', 'reason': '주제를 말한다'},
        ],
        'suggestions': [
            {'kind': 'cut', 'start': '00:00', 'end': '01:52', 'text': '날씨 이야기는 빼도 됩니다.'},
            {'kind': 'opening', 'start': '', 'end': '', 'text': '시니어 개발자는 보험이다.'},
        ],
    }
    data.update(overrides)
    return data


class ParseTests(unittest.TestCase):
    def test_captions_continuations_and_clocks(self):
        cues, duration = parse_timed_transcript(
            '00:01 안녕하세요.\n같은 줄\n[01:52] 시니어 개발자는\n01:55 보험이다.\n90 초만 있는 줄\n')
        self.assertEqual([cue['start'] for cue in cues], [1, 112, 115, 90])
        self.assertEqual(cues[0]['text'], '안녕하세요. 같은 줄')
        self.assertEqual(cues[0]['end'], 112)
        self.assertEqual(duration, 115)
        self.assertEqual(format_clock(112), '01:52')
        self.assertEqual(format_cues(cues[:1]), '[00:01] 안녕하세요. 같은 줄')

    def test_bare_korean_is_not_a_timestamp(self):
        cues, duration = parse_timed_transcript('12월이 춥습니다.\n00:04 본론입니다.')
        self.assertEqual(len(cues), 1)
        self.assertEqual(cues[0]['text'], '본론입니다.')
        self.assertEqual(duration, 4)

    def test_fixture_duration_laughter_and_hesitation(self):
        cues, duration = parse_timed_transcript(FIXTURE.read_text(encoding='utf-8'))
        stats = local_stats(cues, duration)
        self.assertEqual(len(cues), 1414)
        self.assertEqual(duration, 3139)
        self.assertEqual(format_clock(duration), '52:19')
        self.assertEqual(cues[0]['text'], '안녕하세요.')
        self.assertEqual(stats['laughter_count'], 29)
        self.assertEqual(stats['hesitation_count'], 190)
        self.assertEqual(stats['token_count'], 5779)
        self.assertAlmostEqual(stats['laughter_per_minute'], 29 / (3139 / 60))
        self.assertAlmostEqual(stats['hesitation_share'], 190 / 5779)
        thesis = [cue for cue in cues if cue['text'] == '보험이다.']
        self.assertEqual(thesis[0]['start'], 115)

    def test_lexicon_counts_only_whole_filler_tokens(self):
        cues, duration = parse_timed_transcript(
            '00:00 어 시니어는 보험이다.\n00:02 [웃음] 음 그러니까 맞죠.\n00:05 하하 가격입니다. 어제\n')
        stats = local_stats(cues, duration)
        self.assertEqual(stats['laughter_count'], 2)
        self.assertEqual(stats['hesitation_count'], 3)
        self.assertEqual(stats['token_count'], 9)
        self.assertAlmostEqual(stats['hesitation_share'], 3 / 9)


class SegmentTests(unittest.TestCase):
    def test_overlap_is_trimmed_and_a_gap_is_not_filler(self):
        segments = normalize_segments([
            {'start': '00:00', 'end': '00:20', 'label': 'filler', 'kind': 'warm-up', 'reason': '도입'},
            {'start': '00:05', 'end': '00:10', 'label': 'core', 'kind': '', 'reason': '주제'},
            {'start': '00:40', 'end': '00:50', 'label': 'filler', 'kind': 'off-topic', 'reason': '옆길'},
            {'start': 'nope', 'end': '00:01', 'label': 'core', 'kind': '', 'reason': '버림'},
        ], 60)
        self.assertEqual([(seg['start'], seg['end'], seg['label']) for seg in segments], [
            (0, 5, 'filler'), (5, 10, 'core'), (10, 20, 'filler'), (40, 50, 'filler'),
        ])
        filler, share, kept = filler_summary(segments, 60)
        self.assertEqual(filler, 25)
        self.assertAlmostEqual(share, 25 / 60)
        self.assertEqual(kept, 35)
        self.assertEqual(segments[2]['kind'], 'warm-up')
        self.assertEqual(segments[1]['kind'], '')

    def test_adjacent_same_reason_merges(self):
        segments = normalize_segments([
            {'start': '00:00', 'end': '00:10', 'label': 'filler', 'kind': 'repetition', 'reason': '같은 질문'},
            {'start': '00:10', 'end': '00:20', 'label': 'filler', 'kind': 'repetition', 'reason': '같은 질문'},
            {'start': '00:22', 'end': '00:30', 'label': 'filler', 'kind': 'repetition', 'reason': '같은 질문'},
        ], 30)
        self.assertEqual([(seg['start'], seg['end']) for seg in segments], [(0, 20), (22, 30)])

    def test_chunks_cover_every_cue_once(self):
        cues, _duration = parse_timed_transcript(
            '\n'.join(f'{index // 60:02d}:{index % 60:02d} 문장 {index}번 입니다.' for index in range(0, 40, 5)))
        chunks = chunk_cues(cues, limit=80)
        self.assertGreater(len(chunks), 1)
        flat = [cue for chunk in chunks for cue in chunk]
        self.assertEqual(flat, cues)
        for chunk in chunks:
            if len(chunk) > 1:
                self.assertLessEqual(len(format_cues(chunk)), 80)

    def test_report_markdown_uses_clocks_that_add_up(self):
        cues, duration = parse_timed_transcript('00:00 어 [웃음]\n01:00 시니어는 보험이다.\n')
        stats = local_stats(cues, duration)
        segments = normalize_segments([
            {'start': '00:00', 'end': '01:00', 'label': 'filler', 'kind': 'warm-up', 'reason': '머뭇거림'},
            {'start': '01:00', 'end': '01:30', 'label': 'core', 'kind': '', 'reason': '주제'},
        ], 90)
        filler, share, kept = filler_summary(segments, 90)
        report = {
            'duration_sec': 90, 'filler_sec': filler, 'filler_share': share, 'kept_sec': kept,
            'segments': segments, 'claims': ['시니어는 보험이다.'],
            'thesis': {'time': '01:00', 'text': '시니어는 보험이다.'},
            'suggestions': fallback_suggestions(segments, '시니어는 보험이다.', 90),
            'partial': False, 'error': '',
        }
        report.update(stats)
        text = format_report(report)
        self.assertIn('# 내용 밀도', text)
        self.assertIn('- 길이: 01:30', text)
        self.assertIn('00:00–01:00 · 군더더기 · 워밍업 — 머뭇거림', text)
        self.assertIn('01:00–01:30 · 핵심 — 주제', text)
        self.assertIn('## 주제가 처음 나오는 때', text)
        self.assertIn('01:00 — 시니어는 보험이다.', text)
        self.assertIn('00:00–01:00 자르기.', text)
        self.assertIn('- 첫 문장: 시니어는 보험이다.', text)
        self.assertIn('웃음·콧방귀: 1회', text)
        self.assertIn('머뭇거림: 1회', text)


class ModelTests(unittest.TestCase):
    def test_retries_a_transport_error_then_formats(self):
        sleeps = []
        calls = {'n': 0}

        def request(payload):
            calls['n'] += 1
            self.assertFalse(payload['store'])
            self.assertIn(DATA_ONLY, payload['instructions'])
            self.assertIn('안녕하세요', payload['input'])
            if calls['n'] == 1:
                raise RuntimeError('OpenAI responses 요청 실패 (HTTP 500).')
            return response(full_payload())

        text = '00:00 안녕하세요.\n01:52 시니어 개발자는 보험이다.\n02:05 맥북 가격 이야기.\n'
        report = generate_report(text, 'gpt-6-luna', request, duration=180, sleep=sleeps.append)
        self.assertEqual(calls['n'], 2)
        self.assertEqual(sleeps, [1])
        self.assertEqual(report['claims'], ['시니어 개발자는 보험이다.'])
        self.assertEqual(report['thesis']['time'], '01:52')
        self.assertEqual(report['segments'][0]['label'], 'filler')
        self.assertEqual(report['suggestions'][0]['kind'], 'cut')
        self.assertFalse(report['error'])
        self.assertIn('자료로만', FULL_INSTRUCTIONS)
        self.assertIn('자료로만', CHUNK_INSTRUCTIONS)

    def test_auth_failure_is_not_retried_and_stats_remain(self):
        calls = {'n': 0}

        def request(payload):
            calls['n'] += 1
            raise RuntimeError('OpenAI responses 요청 실패 (HTTP 401).')

        text = '00:00 어 [웃음] 보험이다.\n'
        report = generate_report(text, 'gpt-6-luna', request, sleep=lambda seconds: None)
        self.assertEqual(calls['n'], 1)
        self.assertEqual(report['laughter_count'], 1)
        self.assertEqual(report['hesitation_count'], 1)
        self.assertIn('401', report['error'])
        self.assertEqual(report['segments'], [])
        markdown = format_report(report)
        self.assertIn('구간 분석은 만들지 못했습니다', markdown)
        self.assertIn('업로드는 이 리포트와 상관없이', markdown)

    def test_chunks_drop_out_of_window_segments_and_survive_a_failed_chunk(self):
        calls = {'n': 0}

        def request(payload):
            calls['n'] += 1
            if '앞부분 맥락' in payload['input'] and calls['n'] == 2:
                raise RuntimeError('OpenAI responses 요청 실패 (HTTP 503).')
            if '구간:' in payload['input']:
                return response({
                    'claims': ['시니어는 보험이다.', '시니어는 보험이다.', '주니어에게 더 필요하다.'],
                    'thesis_time': '00:10',
                    'thesis_text': '시니어는 보험이다.',
                    'suggestions': [
                        {'kind': 'opening', 'start': '', 'end': '', 'text': '시니어는 보험이다.'},
                    ],
                })
            return response({
                'claims': ['시니어는 보험이다.'],
                'thesis_time': '00:10',
                'thesis_text': '시니어는 보험이다.',
                'segments': [
                    {'start': '00:00', 'end': '00:09', 'label': 'filler', 'kind': 'warm-up', 'reason': '도입'},
                    {'start': '00:10', 'end': '00:20', 'label': 'core', 'kind': '', 'reason': '주제'},
                ],
            })

        lines = [f'00:{index:02d} 문장 {index}번입니다. 내용이 조금 길어요.' for index in range(0, 30, 2)]
        report = generate_report('\n'.join(lines), 'gpt-6-luna', request, sleep=lambda seconds: None,
                                 attempts=1, chunk_chars=70, single_chars=0)
        self.assertGreater(calls['n'], 2)
        self.assertTrue(report['partial'])
        self.assertTrue(report['segments'])
        self.assertTrue(all(seg['start'] >= 0 for seg in report['segments']))
        self.assertEqual(report['claims'][0], '시니어는 보험이다.')
        self.assertLessEqual(len(report['claims']), 3)
        self.assertEqual(report['thesis']['text'], '시니어는 보험이다.')
        self.assertEqual(report['suggestions'][-1]['kind'], 'opening')

    def test_synthesis_failure_still_suggests_the_longest_cut(self):
        def request(payload):
            if '구간:' in payload['input']:
                raise RuntimeError('OpenAI responses 요청 실패 (HTTP 500).')
            return response({
                'claims': ['첫 주장'],
                'thesis_time': '00:00',
                'thesis_text': '첫 주장이다.',
                'segments': [
                    {'start': '00:00', 'end': '00:05', 'label': 'core', 'kind': '', 'reason': '주장'},
                    {'start': '00:05', 'end': '00:40', 'label': 'filler', 'kind': 'off-topic', 'reason': '장비 이야기'},
                ],
            })

        lines = [f'00:{index:02d} 말 {index}' for index in range(0, 50, 10)]
        report = generate_report('\n'.join(lines), 'model', request, duration=50, sleep=lambda seconds: None,
                                 attempts=1, chunk_chars=30, single_chars=0)
        cuts = [item for item in report['suggestions'] if item['kind'] == 'cut']
        self.assertTrue(cuts)
        self.assertIn('장비', cuts[0]['text'])
        self.assertGreater(report['filler_sec'], 0)


class TightenTimelineTests(unittest.TestCase):
    def report(self):
        segments = normalize_segments([
            {'start': '00:00', 'end': '00:40', 'label': 'filler', 'kind': 'off-topic', 'reason': '장비'},
            {'start': '00:40', 'end': '01:40', 'label': 'core', 'kind': '', 'reason': '주제'},
        ], 100)
        filler, share, kept = filler_summary(segments, 100)
        return {
            'duration_sec': 100, 'segments': segments,
            'claims': ['시니어는 보험이다.'],
            'thesis': {'time': '00:40', 'text': '시니어는 보험이다.'},
            'suggestions': [
                {'kind': 'cut', 'start': '00:00', 'end': '00:40', 'text': '장비 이야기는 빼도 됩니다.'},
                {'kind': 'cut', 'start': '00:12', 'end': '00:18', 'text': '이미 빠진 웃음.'},
                {'kind': 'opening', 'start': '', 'end': '', 'text': '시니어는 보험이다.'},
            ],
            'filler_sec': filler, 'filler_share': share, 'kept_sec': kept,
            'laughter_count': 4, 'laughter_per_minute': 2.4,
            'hesitation_count': 10, 'hesitation_per_minute': 6,
            'hesitation_share': 0.1, 'partial': False, 'error': '',
        }

    def test_applied_cuts_move_suggestions_onto_the_video(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'video.mp4'
            output.with_suffix('.tighten.json').write_text(json.dumps({
                'applied': True, 'dry_run': False, 'range_start': 0,
                'source_duration': 100, 'edited_duration': 90,
                'cuts': [{'start': 10, 'end': 20, 'reason': 'pause', 'text': ''}],
            }), encoding='utf-8')
            report = align_report_timeline(self.report(), output, transcript_origin=0.0)
        self.assertEqual(report['time_base'], 'edited')
        self.assertEqual(report['duration_sec'], 90)
        self.assertEqual(report['recording_duration_sec'], 100)
        self.assertEqual([(seg['start_clock'], seg['end_clock'], seg['label']) for seg in report['segments']], [
            ('00:00', '00:30', 'filler'), ('00:30', '01:30', 'core'),
        ])
        self.assertEqual(report['thesis']['time'], '00:30')
        cuts = [item for item in report['suggestions'] if item['kind'] == 'cut']
        self.assertEqual(cuts, [{
            'kind': 'cut', 'start': '00:00', 'end': '00:30', 'text': '장비 이야기는 빼도 됩니다.',
        }])
        self.assertTrue(report['tighten_dropped'])
        self.assertEqual(report['laughter_count'], 4)
        text = format_report(report)
        self.assertIn('타이트닝된 영상', text)
        self.assertIn('타이트닝된 최종 영상 기준', text)
        self.assertIn('00:00–00:30 자르기.', text)
        self.assertNotIn('00:12', text)

    def test_source_offset_and_a_dry_run_stay_on_the_recording(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'video.mp4'
            output.with_suffix('.tighten.json').write_text(json.dumps({
                'applied': True, 'dry_run': False, 'range_start': 300,
                'source_duration': 100, 'edited_duration': 90,
                'cuts': [{'start': 310, 'end': 320, 'reason': 'laughter', 'text': ''}],
            }), encoding='utf-8')
            report = self.report()
            for seg in report['segments']:
                seg['start'] += 300
                seg['end'] += 300
                seg['start_clock'] = format_clock(seg['start'])
                seg['end_clock'] = format_clock(seg['end'])
            report['duration_sec'] = 400
            report['thesis']['time'] = '05:40'
            report['suggestions'][0]['start'] = '05:00'
            report['suggestions'][0]['end'] = '05:40'
            report['suggestions'][1]['start'] = '05:12'
            report['suggestions'][1]['end'] = '05:18'
            moved = align_report_timeline(report, output)
            self.assertEqual(moved['thesis']['time'], '00:30')
            self.assertEqual(moved['suggestions'][0]['start'], '00:00')
            output.with_suffix('.tighten.json').write_text(json.dumps({
                'applied': False, 'dry_run': True, 'range_start': 0,
                'source_duration': 100, 'edited_duration': 90, 'cuts': [],
            }), encoding='utf-8')
            preview = align_report_timeline(self.report(), output, transcript_origin=0.0)
        self.assertEqual(preview['time_base'], 'recording')
        self.assertTrue(preview['tighten_dry_run'])
        self.assertEqual(preview['thesis']['time'], '00:40')
        self.assertIn('원본 녹음 기준', format_report(preview))


class SaveTests(unittest.TestCase):
    def test_markdown_and_json_land_beside_the_video(self):
        cues, duration = parse_timed_transcript('00:00 어\n00:10 핵심입니다.\n')
        segments = normalize_segments([
            {'start': '00:00', 'end': '00:10', 'label': 'filler', 'kind': 'warm-up', 'reason': '도입'},
            {'start': '00:10', 'end': '00:20', 'label': 'core', 'kind': '', 'reason': '핵심'},
        ], duration)
        filler, share, kept = filler_summary(segments, duration)
        report = {'version': 1, 'duration_sec': duration, 'segments': segments, 'claims': ['핵심'],
                  'thesis': {'time': '00:10', 'text': '핵심입니다.'}, 'suggestions': [],
                  'filler_sec': filler, 'filler_share': share, 'kept_sec': kept,
                  'partial': False, 'error': ''}
        report.update(local_stats(cues, duration))
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'video.mp4'
            path = save_report(output, report)
            md, js = report_paths(output)
            self.assertEqual(path, md)
            saved = json.loads(js.read_text(encoding='utf-8'))
            self.assertEqual(saved['claims'], ['핵심'])
            self.assertIn('00:00–00:10', md.read_text(encoding='utf-8'))
            self.assertIn('핵심 주장', format_report(saved))


class MailTests(unittest.TestCase):
    def write_token(self, folder, scope, expires=None):
        secret = Path(folder) / 'client_secret.json'
        secret.write_text(json.dumps({'installed': {
            'client_id': 'client', 'client_secret': 'super-secret',
            'auth_uri': 'https://accounts.google.com/o/oauth2/auth',
            'token_uri': 'https://oauth2.googleapis.com/token',
        }}), encoding='utf-8')
        token = Path(folder) / 'token.json'
        token.write_text(json.dumps({
            'refresh_token': 'refresh-token',
            'access_token': 'access-token',
            'expires_at': time.time() + 3600 if expires is None else expires,
            'client_id': 'client',
            'scope': scope,
        }), encoding='utf-8')
        os.chmod(token, 0o600)
        return secret, token

    def report(self, folder):
        video = Path(folder) / 'video.mp4'
        video.write_bytes(b'video')
        video.with_suffix('.density.md').write_text('# 내용 밀도\n\n- 길이: 01:00\n', encoding='utf-8')
        video.with_suffix('.youtube.json').write_text(
            json.dumps({'title': '시니어는 보험'}, ensure_ascii=False), encoding='utf-8')
        return video

    def test_sends_once_and_skips_the_same_video(self):
        sent = []

        def transport(method, url, data=None, headers=None, timeout=60):
            body = json.loads(data.decode('utf-8'))
            raw = base64.urlsafe_b64decode(body['raw'])
            message = message_from_bytes(raw, policy=policy.default)
            self.assertIn(message['To'], ('owner@example.com', 'other@example.com'))
            self.assertIn('시니어는 보험', message['Subject'])
            text = message.get_content()
            self.assertIn('https://www.youtube.com/watch?v=abc', text)
            self.assertIn('내용 밀도', text)
            self.assertNotIn('access-token', raw.decode('utf-8'))
            self.assertNotIn('refresh-token', raw.decode('utf-8'))
            self.assertNotIn('super-secret', raw.decode('utf-8'))
            sent.append(url)
            return 200, {}, json.dumps({'id': 'msg-1'}).encode()

        with tempfile.TemporaryDirectory() as folder:
            secret, token = self.write_token(folder, ' '.join([
                'https://www.googleapis.com/auth/youtube.upload', GMAIL_SEND_SCOPE]))
            video = self.report(folder)
            logs = []
            first = deliver_saved_report(
                video, youtube_video_id='abc', youtube_url='https://www.youtube.com/watch?v=abc',
                recipient='owner@example.com', client_secret=secret, token_file=token,
                transport=transport, log=logs.append)
            self.assertEqual(first['status'], 'sent')
            self.assertTrue(already_sent(video, 'abc', 'owner@example.com'))
            marker = video.with_suffix('.density-sent.json')
            self.assertEqual(stat.S_IMODE(marker.stat().st_mode), 0o600)
            second = deliver_saved_report(
                video, youtube_video_id='abc', youtube_url='https://www.youtube.com/watch?v=abc',
                recipient='owner@example.com', client_secret=secret, token_file=token,
                transport=transport, log=logs.append)
            self.assertEqual(second['status'], 'skipped')
            self.assertEqual(len(sent), 1)
            other = deliver_saved_report(
                video, youtube_video_id='abc', youtube_url='https://www.youtube.com/watch?v=abc',
                recipient='other@example.com', client_secret=secret, token_file=token,
                transport=transport, log=logs.append)
            self.assertEqual(other['status'], 'sent')
            resent = deliver_saved_report(
                video, youtube_video_id='abc', youtube_url='https://www.youtube.com/watch?v=abc',
                recipient='owner@example.com', client_secret=secret, token_file=token,
                transport=transport, log=logs.append, resend=True)
            self.assertEqual(resent['status'], 'sent')
            self.assertEqual(len(sent), 3)

    def test_missing_scope_does_not_call_gmail(self):
        def transport(*args, **kwargs):
            raise AssertionError('network')

        with tempfile.TemporaryDirectory() as folder:
            secret, token = self.write_token(folder, 'https://www.googleapis.com/auth/youtube.upload')
            video = self.report(folder)
            logs = []
            outcome = deliver_saved_report(
                video, youtube_video_id='abc', youtube_url='https://www.youtube.com/watch?v=abc',
                recipient='owner@example.com', client_secret=secret, token_file=token,
                transport=transport, log=logs.append)
            self.assertEqual(outcome['status'], 'failed')
            self.assertIn('youtube-auth', outcome['detail'])
            self.assertIn(SCOPE_HINT, outcome['detail'])
            self.assertFalse(video.with_suffix('.density-sent.json').exists())

    def test_forbidden_and_then_a_retried_server_error(self):
        with tempfile.TemporaryDirectory() as folder:
            secret, token = self.write_token(folder, GMAIL_SEND_SCOPE)
            video = self.report(folder)
            logs = []
            denied = deliver_saved_report(
                video, youtube_video_id='abc', youtube_url='https://www.youtube.com/watch?v=abc',
                recipient='owner@example.com', client_secret=secret, token_file=token,
                transport=lambda *args, **kwargs: (403, {}, b'{"error":{"message":"insufficient"}}'),
                log=logs.append, attempts=3)
            self.assertEqual(denied['status'], 'failed')
            self.assertFalse(video.with_suffix('.density-sent.json').exists())
            calls = {'n': 0}

            def flaky(*args, **kwargs):
                calls['n'] += 1
                if calls['n'] == 1:
                    return 503, {}, b'unavailable'
                return 200, {}, json.dumps({'id': 'msg-2'}).encode()

            sleeps = []
            ok = deliver_saved_report(
                video, youtube_video_id='abc', youtube_url='https://www.youtube.com/watch?v=abc',
                recipient='owner@example.com', client_secret=secret, token_file=token,
                transport=flaky, sleep=sleeps.append, log=logs.append)
            self.assertEqual(ok['status'], 'sent')
            self.assertEqual(calls['n'], 2)
            self.assertEqual(sleeps, [1])

    def test_rejects_a_header_breaking_recipient(self):
        self.assertIsNone(normalize_recipient('owner@example.com\nBcc: leak@example.com'))
        self.assertEqual(normalize_recipient(''), '')
        self.assertIsNone(normalize_recipient('not-an-email'))
        self.assertFalse(env_enabled(''))
        self.assertTrue(env_enabled('yes'))
        self.assertTrue(resolve_density(False, False, '1'))
        self.assertFalse(resolve_density(False, True, '1'))
        self.assertTrue(resolve_density(True, False, ''))
        with self.assertRaises(ValueError):
            resolve_density(True, True, '1')

        def transport(*args, **kwargs):
            raise AssertionError('network')

        with tempfile.TemporaryDirectory() as folder:
            secret, token = self.write_token(folder, GMAIL_SEND_SCOPE)
            video = self.report(folder)
            outcome = deliver_saved_report(
                video, youtube_video_id='abc', youtube_url='https://www.youtube.com/watch?v=abc',
                recipient='owner@example.com\nBcc: leak@example.com', client_secret=secret, token_file=token,
                transport=transport, log=lambda message: None)
            self.assertEqual(outcome['status'], 'failed')

    def test_raw_message_is_utf8(self):
        raw = gmail_raw('owner@example.com', '[비공개] 내용 밀도', '영상: https://www.youtube.com/watch?v=abc\n핵심')
        message = message_from_bytes(base64.urlsafe_b64decode(raw), policy=policy.default)
        self.assertIn('핵심', message.get_content())


class PipelineHookTests(unittest.TestCase):
    def test_words_and_corrected_text_keep_a_timestamp(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'video.mp4'
            output.with_suffix('.words.json').write_text(json.dumps([
                {'text': ' 안녕', 'start': 1, 'end': 1.5},
                {'text': ' 하세요', 'start': 1.5, 'end': 2},
            ]), encoding='utf-8')
            output.with_suffix('.txt').write_text('안녕하세요.\n', encoding='utf-8')
            timed, duration = timed_transcript_from_output(output)
            self.assertIn('안녕하세요', timed)
            self.assertIn('[00:01]', timed)
            self.assertEqual(duration, 2)

    def test_density_failure_does_not_fail_the_job(self):
        words = [{'text': ' 안녕하세요', 'start': 1, 'end': 2}]
        with tempfile.TemporaryDirectory() as folder:
            audio = Path(folder) / 'talk.m4a'
            output = Path(folder) / 'talk.mp4'
            transcript = output.with_suffix('.words.json')
            transcript.write_text(json.dumps(words), encoding='utf-8')
            argv = ['-i', str(audio), '-o', str(output), '--transcript', str(transcript),
                    '--no-video', '--density', '--spoken-math-url', '']

            def boom(*args, **kwargs):
                raise RuntimeError('density down')

            with patch.dict(os.environ, {'OPENAI_API_KEY': 'test'}), \
                 patch('scripter.shutil.which', return_value='tool'), \
                 patch('scripter.fetch_spoken_math', side_effect=AssertionError('production')), \
                 patch('scripter.Path.is_file', lambda path: path.suffix in ('.m4a', '.ttc', '.json') or path.exists()), \
                 patch('scripter.probe', return_value=10), patch('scripter.mlx_available', return_value=False), \
                 patch('scripter.render', side_effect=AssertionError('render')), \
                 patch('scripter.save_aligned_density', side_effect=boom):
                main(argv)

    def test_density_only_does_not_render_or_call_production(self):
        with tempfile.TemporaryDirectory() as folder:
            captions = Path(folder) / 'captions.txt'
            captions.write_text('00:01 안녕하세요.\n01:52 시니어 개발자는 보험이다.\n', encoding='utf-8')
            output = Path(folder) / 'video.mp4'
            with patch.dict(os.environ, {'OPENAI_API_KEY': 'test', 'SCRIPTER_TIGHTEN': '0'}), \
                 patch('scripter.fetch_spoken_math', side_effect=AssertionError('production')), \
                 patch('scripter.render', side_effect=AssertionError('render')), \
                 patch('scripter.save_aligned_density', return_value=output.with_suffix('.density.md')) as generate:
                main(['--density-only', '--density-captions', str(captions), '-o', str(output), '--no-tighten'])
            generate.assert_called_once()
            self.assertIn('안녕하세요', generate.call_args.args[1])

    def test_flags(self):
        with patch('sys.stderr'), self.assertRaises(SystemExit):
            main(['--density-resend'])
        with patch('sys.stderr'), self.assertRaises(SystemExit):
            main(['--density', '--no-density'])
        with patch('sys.stderr'), self.assertRaises(SystemExit):
            main(['--worker', '--density-only'])
        with patch('sys.stderr'), self.assertRaises(SystemExit):
            main(['--worker', '--density-send'])
        with patch('worker.serve') as serve, \
             patch.dict(os.environ, {'WORKER_TOKEN': 'token', 'OPENAI_API_KEY': 'key'}):
            main(['--worker', '--once', '--density'])
        self.assertTrue(serve.call_args.args[0].density)


class WorkerDeliveryTests(unittest.TestCase):
    def test_mail_failure_still_completes_and_restart_is_idempotent(self):
        from test_worker import write_outputs

        uploads = []
        completes = []
        mails = []

        class Client:
            def download_audio(self, job, destination):
                destination.write_bytes(b'audio')

            def progress(self, job, message=None, percent=None):
                return None

            def complete(self, job, video_id, url, transcript):
                completes.append(video_id)

            def fail(self, job, error):
                raise AssertionError(error)

        def pipeline(audio, output, cancel, status, options, log):
            write_outputs(output)
            output.with_suffix('.density.md').write_text('# 내용 밀도\n', encoding='utf-8')

        def upload(output, on_progress=None):
            uploads.append(output)
            return {'youtube_video_id': 'abc', 'youtube_url': 'https://www.youtube.com/watch?v=abc'}

        def exploding(output, result):
            mails.append(result['youtube_video_id'])
            raise RuntimeError('gmail down')

        job = {'id': 'job-1', 'claim_token': 'claim-1', 'title': '강의', 'mime': 'audio/mp4'}
        with tempfile.TemporaryDirectory() as folder:
            process_job(Client(), job, folder, None, pipeline, upload, lambda message: None,
                        lambda seconds: None, 30, 1, deliver=exploding)
            self.assertEqual(mails, ['abc'])
            self.assertEqual(completes, ['abc'])
            self.assertEqual(len(uploads), 1)
            state = json.loads((Path(folder) / 'job-1' / 'state.json').read_text(encoding='utf-8'))
            self.assertEqual(state['phase'], 'completed')

            calls = {'n': 0}

            def transport(method, url, data=None, headers=None, timeout=60):
                calls['n'] += 1
                return 200, {}, json.dumps({'id': 'msg'}).encode()

            secret = Path(folder) / 'client_secret.json'
            secret.write_text(json.dumps({'installed': {
                'client_id': 'client', 'client_secret': 'super-secret',
                'auth_uri': 'https://accounts.google.com/o/oauth2/auth',
                'token_uri': 'https://oauth2.googleapis.com/token',
            }}), encoding='utf-8')
            token = Path(folder) / 'token.json'
            token.write_text(json.dumps({
                'refresh_token': 'refresh-token', 'access_token': 'access-token',
                'expires_at': time.time() + 3600, 'client_id': 'client',
                'scope': GMAIL_SEND_SCOPE,
            }), encoding='utf-8')
            os.chmod(token, 0o600)
            video = Path(state['output'])

            def deliver(output, result):
                return deliver_saved_report(
                    output, youtube_video_id=result['youtube_video_id'], youtube_url=result['youtube_url'],
                    recipient='owner@example.com', client_secret=secret, token_file=token,
                    transport=transport, log=lambda message: None)

            process_job(Client(), dict(job, claim_token='claim-2'), folder, None, pipeline, upload,
                        lambda message: None, lambda seconds: None, 30, 1, deliver=deliver)
            self.assertEqual(calls['n'], 1)
            self.assertEqual(len(uploads), 1)
            retry_pending(Client(), folder, lambda seconds: None, 1, lambda message: None, deliver=deliver)
            self.assertEqual(calls['n'], 1)
            self.assertEqual(completes, ['abc', 'abc'])


if __name__ == '__main__':
    unittest.main()
