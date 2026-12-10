import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import highlights
import tighten
from highlights import (
    active_card, assign_windows, build_sidecar, cap_chapters, cards_from_saved,
    clean_text, fold_tangents, highlight_cap, layout_rows, limit_density,
    parse_highlights, place_fixed, place_highlights, prepare_chapters, retry_call,
    snap_items, wrap_lines,
)
from tighten import Cut


ROOT = Path(__file__).resolve().parent
CAPTIONS = (ROOT / 'testdata' / 'dedup-captions.txt').read_text(encoding='utf-8')


def completed(payload):
    return {'status': 'completed', 'output': [{'type': 'message', 'content': [
        {'type': 'output_text', 'text': json.dumps(payload, ensure_ascii=False)}]}]}


class ParseTests(unittest.TestCase):
    def test_rows_keep_a_clock_and_drop_junk(self):
        rows = parse_highlights({'highlights': [
            {'text': '짧음', 'start': '00:01', 'end': '00:02'},
            {'text': '', 'start': '00:01', 'end': '00:02'},
            {'text': '시니어는 보험', 'start': 'nope', 'end': '00:02'},
            {'text': '시니어는 보험', 'start': '01:52', 'end': '01:50'},
            {'text': '채용 1명/월', 'start': 90, 'end': '01:40'},
            {'text': '가' * 61, 'start': '00:10', 'end': '00:12'},
            'nope',
        ]})
        self.assertEqual([row['text'] for row in rows], ['시니어는 보험', '채용 1명/월'])
        self.assertEqual(rows[0]['start'], 112)
        self.assertEqual(rows[0]['end'], 115)
        self.assertEqual(rows[1]['start'], 90)
        self.assertEqual(rows[1]['end'], 100)
        self.assertEqual(parse_highlights({'chapters': []}), [])
        self.assertIsNone(clean_text('   '))

    def test_snap_moves_a_copied_line_onto_the_caption(self):
        snapped = snap_items(
            [{'text': '시니어 개발자는 보험이다', 'start': 10, 'end': 12}], CAPTIONS)
        self.assertEqual(snapped[0]['start'], 112)
        self.assertGreater(snapped[0]['end'], 112)
        kept = snap_items(
            [{'text': '시니어 = 회사의 보험', 'start': 112, 'end': 119}], CAPTIONS)
        self.assertEqual(kept[0]['start'], 112)


class DensityTests(unittest.TestCase):
    def test_cap_and_one_winner_per_slice(self):
        self.assertEqual(highlight_cap(5), 0)
        self.assertEqual(highlight_cap(30), 1)
        self.assertEqual(highlight_cap(52 * 60), 12)
        duration = 800
        items = [
            {'text': '약한 말', 'start': 10, 'end': 14, 'score': 1},
            {'text': '강한 말 = 1', 'start': 30, 'end': 34, 'score': 9},
            {'text': '중간 구간', 'start': 500, 'end': 504, 'score': 1},
        ]
        chosen = limit_density(items, duration)
        self.assertEqual([item['text'] for item in chosen], ['강한 말 = 1', '중간 구간'])

    def test_close_cards_keep_the_stronger_one(self):
        items = [
            {'text': '먼저', 'start': 10, 'end': 14, 'score': 1},
            {'text': '나중 = 2', 'start': 30, 'end': 34, 'score': 5},
        ]
        # One slice of a short video, then the 40s gap drops the weaker neighbor.
        self.assertEqual(highlight_cap(200), 1)
        chosen = limit_density(items, 200)
        self.assertEqual([item['text'] for item in chosen], ['나중 = 2'])

    def test_windows_do_not_overlap_or_run_past_the_video(self):
        cards = place_fixed([
            {'text': '첫째 문장입니다', 'start': 10, 'end': 12},
            {'text': '둘째 문장입니다', 'start': 11, 'end': 13},
            {'text': '끝 문장입니다', 'start': 98, 'end': 99},
        ], 100)
        self.assertGreaterEqual(cards[1]['show_start'], cards[0]['show_end'])
        self.assertLessEqual(cards[-1]['show_end'], 100)
        self.assertEqual(active_card(cards, cards[0]['show_start'])['text'], cards[0]['text'])
        self.assertEqual(active_card(cards, cards[0]['show_end'])['text'], cards[1]['text'])
        self.assertEqual(assign_windows([], 10), [])


class TimelineTests(unittest.TestCase):
    def test_a_cut_drops_what_it_covers_and_shifts_the_rest(self):
        cuts = [Cut(100, 130, 'pause')]
        cards = place_highlights([
            {'text': '잘린 문장입니다', 'start': 110, 'end': 120},
            {'text': '시니어 = 보험', 'start': 200, 'end': 206},
        ], cuts, edited_duration=400)
        self.assertEqual([card['text'] for card in cards], ['시니어 = 보험'])
        self.assertEqual(cards[0]['start'], tighten.remap_time(200, cuts))
        self.assertEqual(cards[0]['show_start'], cards[0]['start'])
        self.assertEqual(cards[0]['source_start'], 200)

    def test_chapters_shift_with_the_same_remap(self):
        cuts = [Cut(10, 40, 'pause')]
        prepared = prepare_chapters([
            {'start': '00:00', 'title': '처음', 'tangent': False},
            {'start': '01:00', 'title': '중간', 'tangent': False},
            {'start': '02:00', 'title': '끝', 'tangent': False},
        ], cuts)
        self.assertEqual(prepared[0]['start'], 0)
        self.assertEqual(prepared[1]['start'], tighten.remap_time(60, cuts))
        self.assertEqual(prepared[2]['start'], tighten.remap_time(120, cuts))

    def test_two_points_inside_one_cut_land_on_the_join(self):
        cuts = [Cut(90, 120, 'pause')]
        prepared = prepare_chapters([
            {'start': '00:00', 'title': '가'},
            {'start': '01:35', 'title': '나'},
            {'start': '01:45', 'title': '다'},
            {'start': '03:00', 'title': '라'},
        ], cuts, fold=False)
        self.assertEqual(prepared[1]['start'], tighten.remap_time(95, cuts))
        self.assertEqual(prepared[1]['start'], prepared[2]['start'])


class ChapterRuleTests(unittest.TestCase):
    def test_a_tangent_is_folded_when_the_claims_remain(self):
        prepared = prepare_chapters([
            {'start': '00:00', 'title': '시니어 개발자는 회사의 보험', 'tangent': False},
            {'start': '04:01', 'title': '에이전트용 컴퓨터와 일반 서버', 'tangent': True},
            {'start': '13:46', 'title': 'AI 없던 시니어가 보험인 이유', 'tangent': False},
            {'start': '20:23', 'title': '초고는 AI, 검토·퇴고는 사람', 'tangent': False},
        ], [])
        self.assertNotIn('에이전트용 컴퓨터와 일반 서버', [row['title'] for row in prepared])
        self.assertEqual(prepared[0]['title'], '시니어 개발자는 회사의 보험')

    def test_too_few_claims_keep_a_neutral_label(self):
        prepared = fold_tangents([
            {'start': 0, 'title': '날씨', 'tangent': True},
            {'start': 60, 'title': '보험', 'tangent': False},
            {'start': 120, 'title': '채용', 'tangent': False},
        ])
        self.assertEqual([row['title'] for row in prepared], ['곁가지', '보험', '채용'])

    def test_youtube_rules_and_a_cap(self):
        from scripter import adopt_chapters
        chapters = adopt_chapters([
            {'start': '00:12', 'title': '처음'},
            {'start': '00:30', 'title': '둘'},
            {'start': '00:35', 'title': '가까움'},
            {'start': '01:00', 'title': '셋'},
            {'start': '01:55', 'title': '끝 직전'},
        ], [], 120, '설명', fold=False, limit=12)
        self.assertEqual(chapters, [
            {'start': '00:00', 'title': '처음'},
            {'start': '00:30', 'title': '둘'},
            {'start': '01:00', 'title': '셋'},
        ])
        many = [{'start': f'{index // 60:02d}:{index % 60:02d}', 'title': f'항목 {index}'}
                for index in range(0, 400, 20)]
        capped = cap_chapters(many, 12)
        self.assertEqual(len(capped), 12)
        self.assertEqual(capped[0]['title'], many[0]['title'])
        self.assertEqual(capped[-1]['title'], many[-1]['title'])
        self.assertEqual(adopt_chapters([{'start': '00:00', 'title': '하나'}], [], 60, '설명', False, 12), [])


class FixtureTests(unittest.TestCase):
    def test_caption_fixture_keeps_claims_and_folds_the_hardware_chapter(self):
        from density import parse_timed_transcript
        _cues, duration = parse_timed_transcript(CAPTIONS)
        raw = [
            {'text': '코드 문해력은 주니어에게 필수', 'start': '01:36', 'end': '01:42'},
            {'text': '시니어 = 회사의 보험', 'start': '01:52', 'end': '01:59'},
            {'text': '가' * 70, 'start': '02:00', 'end': '02:05'},
            {'text': 'AI 없이 일한 시니어가 보험', 'start': '13:46', 'end': '13:55'},
            {'text': '초고는 AI, 검토·퇴고는 사람', 'start': '20:33', 'end': '20:46'},
            {'text': '배포 전에 사람이 검토한다', 'start': '25:53', 'end': '25:58'},
            {'text': 'AI 없이 10년 이상이 시니어', 'start': '31:53', 'end': '32:00'},
            {'text': '채용 1명/월 → 0.5명/월', 'start': '37:20', 'end': '37:59'},
            {'text': '개발자 영명은 없다', 'start': '38:14', 'end': '38:21'},
            {'text': '기능은 말로 서술한다', 'start': '41:02', 'end': '41:08'},
            {'text': '일 주세요로는 끝이 보인다', 'start': '44:36', 'end': '44:41'},
            {'text': '마음 먹었으면 하십시오', 'start': '49:03', 'end': '49:08'},
        ]
        saved = build_sidecar(raw, CAPTIONS, [], duration, 'fixture')
        texts = [item['text'] for item in saved['items']]
        self.assertEqual(texts, [
            '시니어 = 회사의 보험',
            'AI 없이 일한 시니어가 보험',
            '초고는 AI, 검토·퇴고는 사람',
            '배포 전에 사람이 검토한다',
            'AI 없이 10년 이상이 시니어',
            '채용 1명/월 → 0.5명/월',
            '기능은 말로 서술한다',
            '일 주세요로는 끝이 보인다',
            '마음 먹었으면 하십시오',
        ])
        self.assertNotIn('코드 문해력은 주니어에게 필수', texts)
        self.assertNotIn('개발자 영명은 없다', texts)
        self.assertEqual(saved['items'][0]['start'], 112)
        self.assertLessEqual(saved['items'][-1]['show_end'], duration)
        again = cards_from_saved(saved, [], duration)
        self.assertEqual(again, saved['items'])

        from scripter import adopt_chapters
        chapters = adopt_chapters([
            {'start': '00:00', 'title': '시니어 개발자는 회사의 보험', 'tangent': False},
            {'start': '04:01', 'title': '에이전트용 컴퓨터와 일반 서버', 'tangent': True},
            {'start': '13:46', 'title': 'AI 없던 시니어가 보험인 이유', 'tangent': False},
            {'start': '20:23', 'title': '초고는 AI, 검토·퇴고는 사람', 'tangent': False},
            {'start': '37:17', 'title': '채용 1명/월에서 0.5명/월', 'tangent': False},
            {'start': '44:26', 'title': '일 주세요로는 끝이 보인다', 'tangent': False},
            {'start': '48:38', 'title': '마음 먹었으면 하십시오', 'tangent': False},
            {'start': '52:15', 'title': '끝인사', 'tangent': False},
        ], [], duration, '설명', fold=True, limit=12)
        self.assertEqual([chapter['title'] for chapter in chapters], [
            '시니어 개발자는 회사의 보험',
            'AI 없던 시니어가 보험인 이유',
            '초고는 AI, 검토·퇴고는 사람',
            '채용 1명/월에서 0.5명/월',
            '일 주세요로는 끝이 보인다',
            '마음 먹었으면 하십시오',
        ])
        self.assertEqual(chapters[0]['start'], '00:00')
        self.assertNotIn('에이전트용 컴퓨터와 일반 서버', [chapter['title'] for chapter in chapters])


class RetryTests(unittest.TestCase):
    def test_transient_errors_retry_and_auth_does_not(self):
        calls = {'n': 0}

        def flaky():
            calls['n'] += 1
            if calls['n'] < 3:
                raise RuntimeError('OpenAI responses 요청 실패 (HTTP 503).')
            return {'ok': True}

        self.assertEqual(retry_call(flaky, sleep=lambda _seconds: None), {'ok': True})
        self.assertEqual(calls['n'], 3)

        calls['n'] = 0

        def denied():
            calls['n'] += 1
            raise RuntimeError('OpenAI responses 요청 실패 (HTTP 401).')

        with self.assertRaises(RuntimeError):
            retry_call(denied, sleep=lambda _seconds: None)
        self.assertEqual(calls['n'], 1)


class LayoutTests(unittest.TestCase):
    def test_the_band_stays_under_the_transcript(self):
        rows, band, line = layout_rows(1080, 120, 80, 7, True)
        self.assertLess(rows, 7)
        self.assertGreater(band, 0)
        self.assertLessEqual(120 + rows * line, 1080 - band)
        full, none, _line = layout_rows(1080, 120, 80, 7, False)
        self.assertEqual((full, none), (7, 0))
        _rows, skipped, _line = layout_rows(200, 20, 40, 7, True)
        self.assertEqual(skipped, 0)

    def test_wrap_stops_at_two_lines(self):
        measure = lambda text: len(text) * 10
        self.assertEqual(wrap_lines('가나다라', measure, 50), ['가나다라'])
        wrapped = wrap_lines('가나다라마바사아자차카타', measure, 50)
        self.assertEqual(len(wrapped), 2)
        self.assertTrue(wrapped[-1].endswith('…'))

    def test_lower_third_pixels_stay_at_the_bottom(self):
        from PIL import Image, ImageFont
        from scripter import paint_highlight
        image = Image.new('RGB', (640, 360), '#111827')
        font = ImageFont.load_default(size=18)
        paint_highlight(image, 'senior = insurance', font, 80)
        self.assertEqual(image.getpixel((30, 8)), (0x11, 0x18, 0x27))
        self.assertNotEqual(image.getpixel((30, 350)), (0x11, 0x18, 0x27))
        self.assertEqual(image.getpixel((2, 320)), (0xf5, 0x9e, 0x0b))


class CliTests(unittest.TestCase):
    def test_sidecar_is_reused_and_opt_outs_skip_the_model(self):
        from scripter import main
        words = [{'text': ' 시니어는', 'start': 1, 'end': 2}, {'text': ' 보험이다.', 'start': 2, 'end': 4}]
        reply = {'highlights': [{'text': '시니어 = 보험', 'start': '00:01', 'end': '00:04'}]}
        calls = {'n': 0}

        def api(endpoint, payload):
            calls['n'] += 1
            if calls['n'] > 1:
                raise AssertionError('second model call')
            return completed(reply)

        with tempfile.TemporaryDirectory() as folder:
            audio, output = Path(folder) / 'talk.m4a', Path(folder) / 'talk.mp4'
            transcript = output.with_suffix('.words.json')
            transcript.write_text(json.dumps(words), encoding='utf-8')
            argv = ['-i', str(audio), '-o', str(output), '--transcript', str(transcript),
                    '--no-tighten', '--no-slides', '--spoken-math-url', '']

            def run(extra=(), env=None):
                with patch('sys.argv', ['scripter.py', *argv, *extra]), \
                     patch.dict('os.environ', {'OPENAI_API_KEY': 'test', **(env or {})}), \
                     patch('scripter.shutil.which', return_value='tool'), \
                     patch('scripter.fetch_spoken_math', return_value=None), \
                     patch('scripter.Path.is_file', lambda path: path.suffix in ('.m4a', '.ttc', '.json') or path.exists()), \
                     patch('scripter.probe', return_value=30), \
                     patch('scripter.mlx_available', return_value=False), \
                     patch('scripter.openai_request', side_effect=api) as asked, \
                     patch('scripter.render') as render, \
                     patch('sys.stdout', new_callable=io.StringIO) as printed:
                    main()
                return asked, render, printed.getvalue()

            _asked, render, printed = run()
            self.assertEqual(calls['n'], 1)
            cards = render.call_args.kwargs['key_cards']
            self.assertEqual(cards[0]['text'], '시니어 = 보험')
            self.assertNotIn('시니어 = 보험', printed)
            self.assertIn('핵심 문장: 1개', printed)
            sidecar = json.loads(output.with_suffix('.highlights.json').read_text(encoding='utf-8'))
            self.assertFalse(sidecar['override'])
            self.assertEqual(sidecar['time_base'], 'edited')
            _asked, render, _printed = run()
            self.assertEqual(calls['n'], 1)
            self.assertEqual(render.call_args.kwargs['key_cards'][0]['text'], '시니어 = 보험')
            sidecar['override'] = True
            sidecar['items'] = [{'text': '직접 고친 문장', 'start': 5, 'end': 9}]
            output.with_suffix('.highlights.json').write_text(
                json.dumps(sidecar, ensure_ascii=False), encoding='utf-8')
            _asked, render, _printed = run()
            self.assertEqual(calls['n'], 1)
            self.assertEqual(render.call_args.kwargs['key_cards'][0]['text'], '직접 고친 문장')
            self.assertEqual(render.call_args.kwargs['key_cards'][0]['show_start'], 5)

            calls['n'] = 0
            _asked, render, _printed = run(('--no-highlights',))
            self.assertEqual(calls['n'], 0)
            self.assertEqual(render.call_args.kwargs['key_cards'], [])
            _asked, render, _printed = run(env={'SCRIPTER_HIGHLIGHTS': '0'})
            self.assertEqual(calls['n'], 0)
            self.assertEqual(render.call_args.kwargs['key_cards'], [])

    def test_a_failed_model_still_renders(self):
        from scripter import main
        words = [{'text': '안녕하세요', 'start': 1, 'end': 2}]
        with tempfile.TemporaryDirectory() as folder:
            audio, output = Path(folder) / 'talk.m4a', Path(folder) / 'talk.mp4'
            output.with_suffix('.words.json').write_text(json.dumps(words), encoding='utf-8')
            with patch('sys.argv', ['scripter.py', '-i', str(audio), '-o', str(output),
                                     '--transcript', str(output.with_suffix('.words.json')),
                                     '--no-tighten', '--no-slides', '--spoken-math-url', '']), \
                 patch.dict('os.environ', {'OPENAI_API_KEY': 'test'}), \
                 patch('scripter.shutil.which', return_value='tool'), \
                 patch('scripter.fetch_spoken_math', return_value=None), \
                 patch('scripter.Path.is_file', lambda path: path.suffix in ('.m4a', '.ttc', '.json') or path.exists()), \
                 patch('scripter.probe', return_value=20), \
                 patch('scripter.mlx_available', return_value=False), \
                 patch('scripter.openai_request', side_effect=RuntimeError('OpenAI responses 연결 실패. 네트워크를 확인하세요.')), \
                 patch('scripter.render') as render, \
                 patch('sys.stdout'):
                main()
            self.assertEqual(render.call_args.kwargs['key_cards'], [])
            render.reset_mock()
            with patch('sys.argv', ['scripter.py', '-i', str(audio), '-o', str(output),
                                     '--transcript', str(output.with_suffix('.words.json')),
                                     '--no-tighten', '--no-slides', '--spoken-math-url', '']), \
                 patch.dict('os.environ', {'OPENAI_API_KEY': ''}), \
                 patch('scripter.shutil.which', return_value='tool'), \
                 patch('scripter.fetch_spoken_math', return_value=None), \
                 patch('scripter.Path.is_file', lambda path: path.suffix in ('.m4a', '.ttc', '.json') or path.exists()), \
                 patch('scripter.probe', return_value=20), \
                 patch('scripter.mlx_available', return_value=False), \
                 patch('scripter.openai_request', side_effect=AssertionError('network')), \
                 patch('scripter.render') as render, \
                 patch('sys.stdout'):
                main()
            self.assertEqual(render.call_args.kwargs['key_cards'], [])


class YoutubeFallbackTests(unittest.TestCase):
    def test_content_chapters_fall_back_without_failing_the_materials(self):
        from PIL import Image
        import base64
        from scripter import generate_youtube
        buffer = io.BytesIO()
        Image.new('RGB', (1536, 1024), 'blue').save(buffer, format='PNG')
        image = {'data': [{'b64_json': base64.b64encode(buffer.getvalue()).decode()}]}
        thin = {'title': '제목', 'description': '설명', 'thumbnail_prompt': '그림',
                'chapters': [{'start': '00:01', 'title': '하나만', 'tangent': False}]}
        classic = {'chapters': [
            {'start': '00:00', 'title': '시작'},
            {'start': '01:00', 'title': '본론'},
            {'start': '02:00', 'title': '결론'},
        ]}
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'video.mp4'
            with patch('scripter.openai_request', side_effect=[completed(thin), completed(classic), image]) as api:
                generate_youtube('본문', output, 'text-model', 'image-model',
                                 timed='[00:00] 본문', duration=180)
            text = output.with_suffix('.youtube.txt').read_text(encoding='utf-8')
            self.assertIn('00:00 시작', text)
            self.assertIn('01:00 본론', text)
            self.assertNotIn('하나만', text)
            first = api.call_args_list[0].args[1]['instructions']
            second = api.call_args_list[1].args[1]['instructions']
            self.assertIn('본론에서 벗어난', first)
            self.assertIn('주제가 바뀌는 지점', second)
            self.assertEqual(api.call_count, 3)

    def test_classic_flag_skips_the_content_prompt(self):
        from scripter import generate_chapters
        reply = {'chapters': [
            {'start': '00:00', 'title': '시작'},
            {'start': '00:20', 'title': '중간'},
            {'start': '00:40', 'title': '끝'},
        ]}
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'video.mp4'
            output.with_suffix('.youtube.json').write_text(json.dumps(
                {'title': '제목', 'description': '설명', 'thumbnail_prompt': '그림', 'chapters': []}),
                encoding='utf-8')
            with patch('scripter.openai_request', return_value=completed(reply)) as api:
                generate_chapters('[00:00] 본문', 60, output, 'text-model', content=False)
            self.assertIn('주제가 바뀌는 지점', api.call_args.args[1]['instructions'])
            self.assertNotIn('tangent', api.call_args.args[1]['instructions'])
            self.assertEqual(api.call_count, 1)


if __name__ == '__main__':
    unittest.main()
