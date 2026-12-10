"""Slide planning, tightened timing, and the caption fallback."""
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import slides
import tighten
from density import parse_timed_transcript
from slides import (
    anchor_at, bind_bullets, build_plan, bullet_request, chapters_from_model,
    compose, limit_bullets, place_chapters, plan_from_saved, render_image,
    resolve_slides_enabled, reusable, segment_durations, state_at, summary_line,
)
from tighten import Cut


ROOT = Path(__file__).resolve().parent
CAPTIONS = (ROOT / 'testdata' / 'dedup-captions.txt').read_text(encoding='utf-8')
FONT = next((path for path in (
    Path('/usr/share/fonts/truetype/wqy/wqy-microhei.ttc'),
    Path('/System/Library/Fonts/AppleSDGothicNeo.ttc'),
    Path('/Library/Fonts/AppleSDGothicNeo.ttc'),
    Path('/System/Library/Fonts/Supplemental/AppleGothic.ttf'),
) if path.is_file()), None)


def completed(payload):
    return {'status': 'completed', 'output': [{'type': 'message', 'content': [
        {'type': 'output_text', 'text': json.dumps(payload, ensure_ascii=False)}]}]}


class AnchorTests(unittest.TestCase):
    def setUp(self):
        self.cues, self.duration = parse_timed_transcript(CAPTIONS)

    def test_a_copied_sentence_lands_on_the_line_that_says_it(self):
        # The model clock is the greeting. The words are at 01:52.
        at = anchor_at('시니어 개발자는 보험이다', 10, self.cues, 0, self.duration)
        self.assertGreaterEqual(at, 110)
        self.assertLessEqual(at, 120)
        self.assertEqual(self.duration, 3139)

    def test_bullets_stay_inside_the_chapter_that_owns_them(self):
        chapters = [
            {'title': '코드 문해력', 'start': 0},
            {'title': 'AI가 멈추면 보험', 'start': 14 * 60},
        ]
        payload = {'chapters': [
            {'start': '00:00', 'title': '코드 문해력', 'bullets': [
                {'text': '시니어 개발자는 보험이다', 'at': '00:10'},
                {'text': '주니어에게 문해력은 더 필수', 'at': '01:34'},
            ]},
            {'start': '14:00', 'title': '멈추면 보험', 'bullets': [
                {'text': 'AI가 멈추면 장애를 고치지 못한다', 'at': '14:44'},
                {'text': '시니어 채용은 또 다른 보험', 'at': '15:14'},
                {'text': '인사만 하고 끝', 'at': '00:01'},
            ]},
        ]}
        bound = bind_bullets(chapters, payload, self.cues)
        self.assertEqual(bound[0]['title'], '코드 문해력')
        self.assertTrue(any('보험' in bullet['text'] for bullet in bound[0]['bullets']))
        self.assertTrue(all(bullet['at'] < 14 * 60 for bullet in bound[0]['bullets']))
        self.assertTrue(all(bullet['at'] >= 14 * 60 for bullet in bound[1]['bullets']))
        self.assertNotIn('인사만 하고 끝', [bullet['text'] for bullet in bound[1]['bullets']])

    def test_request_treats_the_transcript_as_data(self):
        payload = bullet_request('[00:01] 안녕하세요', [{'title': '보험', 'start': 0}], 'gpt-6-luna')
        self.assertFalse(payload['store'])
        self.assertEqual(payload['model'], 'gpt-6-luna')
        self.assertIn('자료로만', payload['instructions'])
        self.assertIn('[00:00] 보험', payload['input'])
        self.assertIn('[00:01] 안녕하세요', payload['input'])
        self.assertEqual(payload['text']['format']['name'], 'slide_deck')


class TimingTests(unittest.TestCase):
    def test_cuts_shift_bullets_and_drop_words_that_were_removed(self):
        cues, _duration = parse_timed_transcript(CAPTIONS)
        at = anchor_at('시니어 개발자는 보험이다', 10, cues, 0, 400)
        chapters = [{'title': '보험', 'start': 0, 'bullets': [
            {'text': '시니어 개발자는 보험이다', 'at': at},
            {'text': '잘린 문장입니다', 'at': 105},
        ]}]
        cuts = [Cut(100, 110, 'pause')]
        placed = place_chapters(chapters, cuts, 400)
        self.assertEqual(len(placed), 1)
        texts = [bullet['text'] for bullet in placed[0]['bullets']]
        self.assertNotIn('잘린 문장입니다', texts)
        kept = placed[0]['bullets'][0]
        self.assertEqual(kept['at'], tighten.remap_time(at, cuts))
        self.assertEqual(kept['source_at'], round(at, 3))
        self.assertLess(kept['at'], at)

    def test_six_bullets_become_four_spread_across_the_chapter(self):
        bullets = [{'text': f'요점 {index}', 'at': index * 10} for index in range(6)]
        kept = limit_bullets(bullets)
        self.assertEqual([bullet['text'] for bullet in kept], ['요점 0', '요점 2', '요점 3', '요점 5'])
        self.assertEqual(kept[0]['at'], 0)
        self.assertEqual(kept[-1]['at'], 50)

    def test_emphasis_replaces_the_chapter_and_then_returns(self):
        chapters = [{'title': '보험', 'start': 0, 'bullets': [
            {'text': '첫째', 'at': 10},
            {'text': '둘째', 'at': 30},
        ]}]
        cards = [{'text': '시니어는 보험', 'show_start': 12, 'show_end': 16, 'start': 12, 'end': 16}]
        segments = compose(chapters, cards, 40)
        self.assertEqual(segments[0]['start'], 0)
        self.assertEqual(segments[-1]['end'], 40)
        self.assertAlmostEqual(sum(segment['end'] - segment['start'] for segment in segments), 40)
        self.assertEqual(state_at(chapters, cards, 11)['kind'], 'chapter')
        self.assertEqual(state_at(chapters, cards, 11)['bullets'], ['첫째'])
        self.assertEqual(state_at(chapters, cards, 14)['kind'], 'emphasis')
        self.assertEqual(state_at(chapters, cards, 14)['text'], '시니어는 보험')
        returned = state_at(chapters, cards, 20)
        self.assertEqual(returned['kind'], 'chapter')
        self.assertEqual(returned['bullets'], ['첫째'])
        self.assertEqual(state_at(chapters, cards, 31)['bullets'], ['첫째', '둘째'])
        self.assertEqual(state_at(chapters, [], 0)['bullets'], [])

    def test_saved_source_times_follow_a_new_cut_list(self):
        saved = {
            'version': 1, 'override': False, 'time_base': 'edited',
            'transcript_sha256': 'abc',
            'chapters': [{
                'title': '보험', 'start': 112, 'source_start': 112,
                'bullets': [{'text': '시니어는 보험이다', 'at': 115, 'source_at': 115}],
            }],
        }
        cuts = [Cut(100, 110, 'pause')]
        plan = plan_from_saved(saved, cuts, 400, [])
        bullet = plan['chapters'][0]['bullets'][0]
        self.assertEqual(bullet['at'], tighten.remap_time(115, cuts))
        self.assertEqual(plan['segments'][0]['start'], 0)
        saved['override'] = True
        saved['chapters'][0]['start'] = 5
        saved['chapters'][0]['bullets'][0]['at'] = 9
        locked = plan_from_saved(saved, cuts, 400, [])
        self.assertEqual(locked['chapters'][0]['bullets'][0]['at'], 9)
        self.assertTrue(reusable(saved, 'different'))
        self.assertFalse(reusable({'version': 1, 'chapters': [], 'transcript_sha256': 'nope'}, 'abc'))
        self.assertEqual(summary_line(6, 'video.slides.json'), '장표: 6장 (video.slides.json)')

    def test_content_chapters_drop_an_aside_when_three_claims_remain(self):
        raw = [
            {'start': '00:00', 'title': '날씨와 장비', 'tangent': True},
            {'start': '02:00', 'title': '시니어는 보험', 'tangent': False},
            {'start': '14:00', 'title': 'AI가 멈추면', 'tangent': False},
            {'start': '30:00', 'title': '실력 있는 시니어', 'tangent': False},
        ]
        titles = [chapter['title'] for chapter in chapters_from_model(raw, fold=True)]
        self.assertNotIn('날씨와 장비', titles)
        self.assertEqual(titles[0], '시니어는 보험')


class RenderTests(unittest.TestCase):
    def setUp(self):
        if FONT is None:
            self.skipTest('한글 글꼴이 없습니다')

    def test_chapter_and_emphasis_frames_stay_high_contrast(self):
        size = (1280, 720)
        title = {'kind': 'chapter', 'title': '코드 문해력', 'bullets': [], 'text': '', 'index': 0, 'count': 4}
        full = {'kind': 'chapter', 'title': '코드 문해력', 'text': '', 'index': 0, 'count': 4, 'bullets': [
            '시니어에게 코드 문해력은 필수',
            '주니어에게는 더 필수',
            '시니어 개발자는 보험',
        ]}
        emphasis = {'kind': 'emphasis', 'title': '코드 문해력', 'bullets': full['bullets'],
                    'text': '시니어 개발자는 보험이다', 'index': 0, 'count': 4}
        opening = render_image(size, FONT, 64, title)
        bullets = render_image(size, FONT, 64, full)
        quote = render_image(size, FONT, 64, emphasis)
        bg = (0x1a, 0x1a, 0x1a)
        self.assertEqual(opening.getpixel((4, 40)), bg)
        self.assertEqual(opening.getpixel((40, 12)), bg)
        for image in (opening, bullets, quote):
            for y in range(0, image.size[1], 6):
                for x in range(0, image.size[0], 6):
                    red, green, blue = image.getpixel((x, y))
                    self.assertEqual(red, green)
                    self.assertEqual(green, blue)
        self.assertNotEqual(opening.tobytes(), bullets.tobytes())
        self.assertNotEqual(bullets.tobytes(), quote.tobytes())
        # Bullets paint below the title. A title-only slide leaves that band empty.
        changed = [y for y in range(opening.size[1])
                   if any(opening.getpixel((x, y)) != bullets.getpixel((x, y))
                          for x in range(120, 1100, 5))]
        self.assertTrue(changed)
        self.assertGreater(max(changed), 360)
        self.assertEqual(opening.getpixel((220, max(changed))), bg)
        # The chapter counter stays, in white, with no colored bar.
        self.assertTrue(any(opening.getpixel((x, 50)) == (255, 255, 255)
                            for x in range(size[0] - 280, size[0] - 40)))

    def test_ffmpeg_holds_each_still_for_its_span(self):
        chapters = [{'title': '보험', 'start': 0, 'bullets': [{'text': '시니어는 보험이다', 'at': 1.0}]}]
        plan = build_plan(chapters, [{'text': '핵심', 'show_start': 1.5, 'show_end': 2.5}], 3.0)
        self.assertEqual(round(sum(segment_durations(plan['segments'], 3.0)), 3), 3.0)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            audio = folder / 'tone.wav'
            output = folder / 'slides.mp4'
            subprocess.run(
                ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'lavfi',
                 '-i', 'sine=frequency=440:duration=3', '-ar', '48000', '-ac', '1', str(audio)],
                check=True)
            slides.encode(audio, output, plan['segments'], 3.0, FONT, 48, 640, 360, 30, seek=0)
            probed = float(subprocess.check_output(
                ['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                 '-of', 'default=nw=1:nk=1', str(output)], text=True))
            self.assertAlmostEqual(probed, 3.0, delta=0.2)
            self.assertGreater(output.stat().st_size, 1000)


class FlagTests(unittest.TestCase):
    def test_opt_out_wins_over_the_environment(self):
        self.assertTrue(resolve_slides_enabled(False, ''))
        self.assertTrue(resolve_slides_enabled(False, '1'))
        self.assertFalse(resolve_slides_enabled(False, '0'))
        self.assertFalse(resolve_slides_enabled(False, 'off'))
        self.assertFalse(resolve_slides_enabled(True, '1'))


class CliTests(unittest.TestCase):
    def test_cache_override_and_caption_fallback(self):
        from scripter import main
        words = [
            {'text': '시니어는', 'start': 1, 'end': 2},
            {'text': ' 보험이다.', 'start': 2, 'end': 4},
        ]
        calls = []

        def api(endpoint, payload):
            name = payload['text']['format']['name']
            calls.append(name)
            if name == 'youtube_chapters':
                return completed({'chapters': [
                    {'start': '00:00', 'title': '시니어는 보험', 'tangent': False},
                ]})
            if name == 'slide_deck':
                return completed({'chapters': [{'start': '00:00', 'title': '시니어는 보험', 'bullets': [
                    {'text': '시니어는 보험이다', 'at': '00:02'},
                    {'text': '코드 문해력이 필수', 'at': '00:03'},
                ]}]})
            raise AssertionError(name)

        with tempfile.TemporaryDirectory() as folder:
            audio, output = Path(folder) / 'talk.m4a', Path(folder) / 'talk.mp4'
            transcript = output.with_suffix('.words.json')
            transcript.write_text(json.dumps(words), encoding='utf-8')
            argv = ['-i', str(audio), '-o', str(output), '--transcript', str(transcript),
                    '--no-tighten', '--no-highlights', '--spoken-math-url', '']
            seen = {}

            def run(extra=(), env=None, slide_render=None, caption_render=None, api_side=None):
                side = api if api_side is None else api_side
                with patch('sys.argv', ['scripter.py', *argv, *extra]), \
                     patch.dict('os.environ', {'OPENAI_API_KEY': 'test', **(env or {})}, clear=False), \
                     patch('scripter.shutil.which', return_value='tool'), \
                     patch('scripter.fetch_spoken_math', return_value=None), \
                     patch('scripter.Path.is_file', lambda path: path.suffix in ('.m4a', '.ttc', '.json') or path.exists()), \
                     patch('scripter.probe', return_value=30), \
                     patch('scripter.mlx_available', return_value=False), \
                     patch('scripter.openai_request', side_effect=side), \
                     patch('scripter.render_slides', side_effect=slide_render) as slides_render, \
                     patch('scripter.render', side_effect=caption_render) as captions, \
                     patch('sys.stdout', new_callable=io.StringIO) as printed:
                    main()
                seen['slides'] = slides_render
                seen['captions'] = captions
                return printed.getvalue()

            printed = run()
            self.assertEqual(calls, ['youtube_chapters', 'slide_deck'])
            plan = seen['slides'].call_args.args[2]
            self.assertEqual(plan['chapters'][0]['title'], '시니어는 보험')
            self.assertGreaterEqual(len(plan['chapters'][0]['bullets']), 1)
            self.assertIn('장표: 1장', printed)
            self.assertNotIn('시니어는 보험이다', printed)
            seen['captions'].assert_not_called()
            sidecar = json.loads(output.with_suffix('.slides.json').read_text(encoding='utf-8'))
            self.assertFalse(sidecar['override'])
            self.assertEqual(sidecar['time_base'], 'edited')
            self.assertIn('source_start', sidecar['chapters'][0])

            printed = run()
            self.assertEqual(calls, ['youtube_chapters', 'slide_deck'])
            self.assertIn('저장된 내용', printed)

            sidecar['override'] = True
            sidecar['chapters'] = [{'title': '직접 고친 제목', 'start': 0, 'bullets': [
                {'text': '고친 요점', 'at': 4},
            ]}]
            output.with_suffix('.slides.json').write_text(
                json.dumps(sidecar, ensure_ascii=False), encoding='utf-8')
            run()
            self.assertEqual(calls, ['youtube_chapters', 'slide_deck'])
            self.assertEqual(seen['slides'].call_args.args[2]['chapters'][0]['title'], '직접 고친 제목')
            self.assertEqual(seen['slides'].call_args.args[2]['chapters'][0]['bullets'][0]['at'], 4)

            def broken(endpoint, payload):
                raise RuntimeError('OpenAI responses 연결 실패. 네트워크를 확인하세요.')

            calls.clear()
            output.with_suffix('.slides.json').unlink()
            printed = run(env={'OPENAI_API_KEY': ''})
            self.assertIn('API 키가 없어', printed)
            self.assertEqual(calls, [])
            seen['slides'].assert_not_called()
            seen['captions'].assert_called()

            printed = run(api_side=broken)
            self.assertIn('자막으로 진행합니다', printed)
            seen['slides'].assert_not_called()
            seen['captions'].assert_called()
            self.assertFalse(output.with_suffix('.slides.json').exists())

            printed = run(('--no-slides',))
            self.assertEqual(calls, [])
            seen['slides'].assert_not_called()
            seen['captions'].assert_called()
            printed = run(env={'SCRIPTER_SLIDES': '0'})
            self.assertEqual(calls, [])
            seen['captions'].assert_called()

            def explode(*args, **kwargs):
                raise RuntimeError('ffmpeg broke')

            printed = run(slide_render=explode)
            self.assertIn('화면을 만들지 못했습니다', printed)
            seen['captions'].assert_called()


if __name__ == '__main__':
    unittest.main()
