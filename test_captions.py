"""SRT cue timing on the tightened clock, and a captions insert that sends once."""
import json
import os
import stat
import tempfile
import time
import unittest
from pathlib import Path

import captions
import tighten
from captions import (
    already_uploaded, build_cues, deliver_captions, format_srt, resolve_captions_upload,
    srt_time, upload_line, words_from_tokens, write_srt,
)
from density import parse_timed_transcript
from tighten import Cut


ROOT = Path(__file__).resolve().parent
CAPTIONS = (ROOT / 'testdata' / 'dedup-captions.txt').read_text(encoding='utf-8')


def word(text, start, end):
    return {'text': text, 'start': start, 'end': end}


class CueTests(unittest.TestCase):
    def test_sentences_stay_apart_and_a_cut_is_not_crossed(self):
        words = [
            word('시니어는', 1.0, 2.0),
            word('보험이다.', 2.0, 3.5),
            word('그다음은', 20.0, 21.2),
            word('다른 이야기입니다.', 21.2, 23.0),
        ]
        cuts = [Cut(4.0, 18.0, 'pause')]
        cues = build_cues(words, cuts, duration=tighten.edited_duration(24, cuts))
        self.assertEqual([cue['text'] for cue in cues], ['시니어는 보험이다.', '그다음은 다른 이야기입니다.'])
        self.assertEqual(cues[0]['start'], tighten.remap_time(1.0, cuts))
        self.assertEqual(cues[0]['end'], tighten.remap_time(3.5, cuts))
        self.assertEqual(cues[1]['start'], tighten.remap_time(20.0, cuts))
        self.assertLess(cues[0]['end'], cues[1]['start'])
        self.assertLessEqual(cues[1]['end'] - cues[1]['start'], 6.0)
        # The removed pause is not inside either cue on the source clock.
        self.assertLess(cues[0]['end'], tighten.remap_time(4.0, cuts) + 0.01)

    def test_a_removed_word_is_dropped_and_the_rest_moves_earlier(self):
        words = [
            word('앞입니다.', 0.0, 1.5),
            word('잘린말.', 5.0, 6.0),
            word('뒤입니다.', 12.0, 14.0),
        ]
        cuts = [Cut(4.5, 11.0, 'filler')]
        cues = build_cues(words, cuts, duration=tighten.edited_duration(14, cuts))
        texts = [cue['text'] for cue in cues]
        self.assertNotIn('잘린말.', texts)
        self.assertIn('뒤입니다.', texts)
        later = next(cue for cue in cues if '뒤입니다.' in cue['text'])
        self.assertEqual(later['start'], tighten.remap_time(12.0, cuts))
        self.assertLess(later['start'], 12.0)

    def test_long_speech_splits_into_two_lines_and_about_six_seconds(self):
        words = [word(f'단어{index}', index * 0.8, index * 0.8 + 0.7) for index in range(12)]
        words[-1] = word('끝입니다.', words[-1]['start'], words[-1]['end'])
        cues = build_cues(words, [], duration=12)
        self.assertGreater(len(cues), 1)
        for cue in cues:
            self.assertLessEqual(cue['end'] - cue['start'], 6.05)
            self.assertLessEqual(cue['text'].count('\n') + 1, 2)
        self.assertTrue(any('끝입니다.' in cue['text'] for cue in cues))

    def test_a_short_sentence_joins_the_next_until_it_lasts_a_second(self):
        words = [
            word('네.', 0.0, 0.4),
            word('이어서', 0.5, 0.9),
            word('말합니다.', 0.9, 1.6),
        ]
        cues = build_cues(words, [], duration=2)
        self.assertEqual(len(cues), 1)
        self.assertIn('네.', cues[0]['text'])
        self.assertGreaterEqual(cues[0]['end'] - cues[0]['start'], 1.0)

    def test_fixture_lines_shift_with_the_same_remap(self):
        parsed, _duration = parse_timed_transcript(CAPTIONS)
        chosen = [cue for cue in parsed if cue['start'] <= 130]
        words = [word(cue['text'], cue['start'], cue['end']) for cue in chosen]
        cuts = [Cut(10.0, 20.0, 'pause')]
        cues = build_cues(words, cuts, duration=tighten.edited_duration(chosen[-1]['end'], cuts))
        self.assertTrue(cues)
        self.assertLess(len(cues), len(words))
        for cue in cues:
            self.assertLessEqual(cue['text'].count('\n') + 1, 2)
            self.assertGreater(cue['end'], cue['start'])
        insurance = next(cue for cue in cues if '보험' in cue['text'])
        self.assertLess(insurance['start'], 112)
        rendered = format_srt(cues[:1])
        self.assertTrue(rendered.startswith('1\n'))
        self.assertIn('-->', rendered)
        self.assertEqual(srt_time(1.25), '00:00:01,250')
        self.assertEqual(srt_time(3661.2), '01:01:01,200')

    def test_words_from_tokens_keep_a_formula(self):
        tokens = [
            {'key': '값은', 'text': '값은', 'chars': [('값', 0.0)], 'start': 0.0, 'end': 0.4},
            {'key': '\0math', 'source': 'x^2', 'start': 0.5, 'end': 1.2},
            {'key': '입니다.', 'text': '입니다.', 'chars': [('입', 1.3)], 'start': 1.3, 'end': 2.0},
        ]
        words = words_from_tokens(tokens)
        self.assertEqual([item['text'] for item in words], ['값은', 'x^2', '입니다.'])


class UploadTests(unittest.TestCase):
    def write_token(self, folder):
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
            'expires_at': time.time() + 3600,
            'client_id': 'client',
            'scope': 'https://www.googleapis.com/auth/youtube.force-ssl',
        }), encoding='utf-8')
        os.chmod(token, 0o600)
        return secret, token

    def video(self, folder):
        path = Path(folder) / 'video.mp4'
        path.write_bytes(b'video')
        cues = build_cues([
            word('시니어는 보험이다.', 0.0, 2.0),
            word('다음 문장입니다.', 2.2, 4.0),
        ], [], duration=4)
        path.with_suffix('.srt').write_text(format_srt(cues), encoding='utf-8')
        return path

    def test_inserts_once_and_a_resend_is_explicit(self):
        calls = []

        def transport(method, url, data=None, headers=None, timeout=60):
            self.assertEqual(method, 'POST')
            self.assertIn('upload/youtube/v3/captions', url)
            self.assertIn('multipart/related', headers['Content-Type'])
            self.assertTrue(headers['Authorization'].startswith('Bearer '))
            raw = data.decode('utf-8')
            self.assertIn('"language": "ko"', raw)
            self.assertIn('"name": "한국어"', raw)
            self.assertIn('"isDraft": false', raw)
            self.assertTrue('"videoId": "abc"' in raw or '"videoId": "def"' in raw)
            self.assertIn('시니어는 보험이다.', raw)
            self.assertNotIn('super-secret', raw)
            self.assertNotIn('refresh-token', raw)
            calls.append(url)
            return 200, {}, json.dumps({'id': 'cap-1'}).encode()

        with tempfile.TemporaryDirectory() as folder:
            secret, token = self.write_token(folder)
            video = self.video(folder)
            logs = []
            first = deliver_captions(
                video, youtube_video_id='abc', client_secret=secret, token_file=token,
                transport=transport, log=logs.append)
            self.assertEqual(first['status'], 'sent')
            self.assertEqual(first['detail'], upload_line(first['cues']))
            self.assertIn('자막 업로드:', logs[-1])
            self.assertNotIn('시니어는 보험이다.', '\n'.join(logs))
            self.assertNotIn('access-token', '\n'.join(logs))
            self.assertTrue(already_uploaded(video, 'abc'))
            marker = video.with_suffix('.captions-sent.json')
            self.assertEqual(stat.S_IMODE(marker.stat().st_mode), 0o600)
            saved = json.loads(marker.read_text(encoding='utf-8'))
            self.assertEqual(saved['caption_id'], 'cap-1')
            self.assertEqual(saved['language'], 'ko')
            second = deliver_captions(
                video, youtube_video_id='abc', client_secret=secret, token_file=token,
                transport=transport, log=logs.append)
            self.assertEqual(second['status'], 'skipped')
            self.assertEqual(len(calls), 1)
            other = deliver_captions(
                video, youtube_video_id='def', client_secret=secret, token_file=token,
                transport=transport, log=logs.append)
            self.assertEqual(other['status'], 'sent')
            resent = deliver_captions(
                video, youtube_video_id='abc', client_secret=secret, token_file=token,
                transport=transport, log=logs.append, resend=True)
            self.assertEqual(resent['status'], 'sent')
            self.assertEqual(len(calls), 3)

    def test_a_rejected_insert_does_not_raise_or_mark_sent(self):
        def transport(method, url, data=None, headers=None, timeout=60):
            return 403, {}, b'{"error":{"message":"forbidden"}}'

        with tempfile.TemporaryDirectory() as folder:
            secret, token = self.write_token(folder)
            video = self.video(folder)
            logs = []
            outcome = deliver_captions(
                video, youtube_video_id='abc', client_secret=secret, token_file=token,
                transport=transport, log=logs.append)
            self.assertEqual(outcome['status'], 'failed')
            self.assertIn('영상은 유지합니다', outcome['detail'])
            self.assertFalse(already_uploaded(video, 'abc'))
            self.assertFalse(video.with_suffix('.captions-sent.json').exists())
            public = deliver_captions(
                video, youtube_video_id='abc', privacy='public', client_secret=secret,
                token_file=token, transport=transport, log=logs.append)
            self.assertEqual(public['status'], 'skipped')

    def test_write_srt_and_the_opt_out(self):
        with tempfile.TemporaryDirectory() as folder:
            path, count = write_srt(Path(folder) / 'talk.srt', [
                word('안녕하세요.', 0, 1.2), word('보험입니다.', 1.4, 3),
            ], [], duration=3)
            text = path.read_text(encoding='utf-8')
            self.assertGreaterEqual(count, 1)
            self.assertIn('안녕하세요.', text)
            self.assertEqual(text.count('-->'), count)
        self.assertTrue(resolve_captions_upload(False, ''))
        self.assertFalse(resolve_captions_upload(True, ''))
        self.assertFalse(resolve_captions_upload(False, '0'))
        self.assertFalse(resolve_captions_upload(False, 'off'))


if __name__ == '__main__':
    unittest.main()
