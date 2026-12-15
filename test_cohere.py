import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from captions import build_cues
from compare_engines import compare_transcripts
from scripter import (
    COHERE_REPO, COHERE_SAMPLE_RATE, cohere_chunk_bounds, cohere_repo, document_text,
    engine_default, quiet_cut, transcribe_cohere, typing_stream, words_from_cohere,
)


class FormatTests(unittest.TestCase):
    def test_words_keep_spaces_and_a_continuous_clock(self):
        first = {'segments': [{'text': '안녕하세요.', 'words': [
            {'text': '안녕하세요.', 'start': 0.10, 'end': 0.80},
        ]}]}
        second = {'segments': [{'text': '다음은 적분입니다.', 'words': [
            {'text': '다음은', 'start': 0.20, 'end': 0.50},
            {'text': '적분입니다.', 'start': 0.50, 'end': 1.20},
            {'text': ',', 'start': 1.20, 'end': 1.20},
        ]}]}
        words = words_from_cohere(first, 0.0)
        words += words_from_cohere(second, 35.0, words[-1]['text'])
        self.assertEqual([word['text'] for word in words],
                         ['안녕하세요.', ' 다음은', ' 적분입니다.', ','])
        self.assertEqual([word['start'] for word in words], [0.10, 35.20, 35.50, 36.20])
        self.assertEqual(words[-1]['end'], 36.21)
        self.assertLess(words[0]['end'], words[1]['start'])
        text = document_text(typing_stream(words))
        self.assertIn('안녕하세요.', text)
        self.assertIn('다음은', text)
        self.assertIn('적분입니다.', text)
        self.assertNotIn('다음은적분', text)
        cues = build_cues(words, duration=40)
        self.assertTrue(cues)
        self.assertIn('안녕', cues[0]['text'])

    def test_segment_text_fills_in_when_alignment_is_missing(self):
        words = words_from_cohere(
            {'segments': [{'text': '적분', 'start': 1.0, 'end': 2.0, 'words': []}]},
            offset=30.0, previous='앞')
        self.assertEqual(words, [{'text': ' 적분', 'start': 31.0, 'end': 32.0}])

    def test_drops_non_finite_times_and_keeps_a_leading_space(self):
        words = words_from_cohere({'segments': [{'words': [
            {'text': ' 이미', 'start': 1, 'end': 0.5},
            {'text': '버림', 'start': float('nan'), 'end': 1},
        ]}]})
        self.assertEqual(words, [{'text': ' 이미', 'start': 0.5, 'end': 1.0}])

    def test_hour_of_windows_is_contiguous(self):
        hour = 3600 * COHERE_SAMPLE_RATE
        bounds = cohere_chunk_bounds(hour)
        self.assertEqual(bounds[0], (0, 35 * COHERE_SAMPLE_RATE))
        self.assertEqual(bounds[-1][1], hour)
        self.assertGreater(len(bounds), 100)
        for previous, current in zip(bounds, bounds[1:]):
            self.assertEqual(previous[1], current[0])
            self.assertLess(current[1] - current[0], 35 * COHERE_SAMPLE_RATE + 1)
            self.assertGreater(current[1], current[0])

    def test_quiet_cut_prefers_silence_over_a_spike(self):
        rate = 160
        end = 35 * rate
        samples = [0.0] * end
        # Loud only in the first 0.1s of the 5s search, silence after that.
        for index in range(30 * rate, 30 * rate + int(0.1 * rate)):
            samples[index] = 1.0
        cut = quiet_cut(samples, end, rate)
        self.assertGreater(cut, 30 * rate)
        self.assertLess(cut, end)


class TranscribeTests(unittest.TestCase):
    def test_long_audio_progress_and_offsets(self):
        rate = COHERE_SAMPLE_RATE
        waveform = [0.0] * (rate * 40)
        calls = []

        def generate(model, chunk, language):
            calls.append((len(chunk), language))
            missed = [{'text': '흠'}] if len(calls) == 2 else []
            return {
                'segments': [{'text': '가', 'words': [{'text': '가', 'start': 0.2, 'end': 0.2}]}],
                'unaligned_words': missed,
            }

        with patch('scripter._load_cohere', return_value=object()), \
             patch('scripter._load_waveform', return_value=waveform), \
             patch('scripter._generate_cohere', side_effect=generate), \
             patch('sys.stdout', new_callable=io.StringIO) as printed:
            words = transcribe_cohere('talk.wav', None, 'ko', Path('.models'), 40.0, prompt='마크벡터')
        self.assertEqual(calls, [(30 * rate, 'ko'), (10 * rate, 'ko')])
        self.assertEqual(words[0]['text'], '가')
        self.assertEqual(words[0]['start'], 0.2)
        self.assertEqual(words[0]['end'], 0.21)
        self.assertEqual(words[1]['text'], ' 가')
        self.assertAlmostEqual(words[1]['start'], 30.2)
        log = printed.getvalue()
        self.assertIn('인식: 0.0 / 40.0초 (0.0%)', log)
        self.assertIn('인식: 30.0 / 40.0초 (75.0%) / 가', log)
        self.assertIn('인식: 40.0 / 40.0초 (100.0%) / 가', log)
        self.assertIn('인식 완료: 40.0 / 40.0초 (100.0%)', log)
        self.assertIn('시각을 맞추지 못한 단어 1개', log)

    def test_language_and_model_names(self):
        with self.assertRaises(RuntimeError):
            transcribe_cohere('talk.wav', None, 'english', Path('.models'), 1.0)
        self.assertEqual(cohere_repo(None), COHERE_REPO)
        self.assertEqual(cohere_repo('mlx-community/other'), 'mlx-community/other')
        with self.assertRaises(RuntimeError):
            cohere_repo('large-v3')
        self.assertEqual(engine_default({}), 'auto')
        self.assertEqual(engine_default({'SCRIPTER_ENGINE': 'cohere'}), 'cohere')
        self.assertEqual(engine_default({'SCRIPTER_ENGINE': '  '}), 'auto')


class CliTests(unittest.TestCase):
    def test_glossary_is_not_a_recognition_hint(self):
        from scripter import main
        words = [{'text': '안녕하세요', 'start': 1, 'end': 2}]
        with tempfile.TemporaryDirectory() as folder:
            audio = Path(folder) / 'audio.m4a'
            glossary = Path(folder) / 'terms.txt'
            glossary.write_text('마크벡터\n', encoding='utf-8')
            output = Path(folder) / 'video.mp4'
            argv = ['scripter.py', '--no-tighten', '--no-slides', '-i', str(audio), '-o', str(output),
                    '--no-video', '--engine', 'cohere', '--glossary', str(glossary)]
            with patch('sys.argv', argv), \
                 patch.dict('os.environ', {'OPENAI_API_KEY': 'test'}), \
                 patch('scripter.shutil.which', return_value='tool'), \
                 patch('scripter.fetch_spoken_math', return_value=None), \
                 patch('scripter.Path.is_file', lambda path: path.suffix in ('.m4a', '.ttc', '.txt') or path.exists()), \
                 patch('scripter.probe', return_value=10), \
                 patch('scripter.cohere_available', return_value=True), \
                 patch('scripter.transcribe_cohere', return_value=words) as recognize, \
                 patch('sys.stdout', new_callable=io.StringIO) as printed:
                main()
            self.assertIsNone(recognize.call_args.kwargs['prompt'])
            self.assertEqual(recognize.call_args.args[1], COHERE_REPO)
            log = printed.getvalue()
            self.assertIn('용어집을 음성 인식에 넣지 않습니다', log)
            self.assertNotIn('음성 인식 힌트에는 앞부분만', log)

    def test_missing_extra_and_whisper_model_name(self):
        from scripter import main
        with tempfile.TemporaryDirectory() as folder:
            audio = str(Path(folder) / 'audio.m4a')
            output = str(Path(folder) / 'video.mp4')
            base = ['scripter.py', '--no-tighten', '--no-slides', '-i', audio, '-o', output, '--no-video']
            patches = (
                patch('scripter.shutil.which', return_value='tool'),
                patch('scripter.fetch_spoken_math', return_value=None),
                patch('scripter.Path.is_file', lambda path: True),
                patch('scripter.probe', return_value=10),
                patch('scripter.cohere_available', return_value=False),
                patch('sys.stderr'),
            )
            for item in patches:
                item.start()
            try:
                with patch('sys.argv', [*base, '--engine', 'cohere']), self.assertRaises(SystemExit):
                    main()
                with patch('scripter.cohere_available', return_value=True), \
                     patch('sys.argv', [*base, '--engine', 'cohere', '--model', 'large-v3']), \
                     self.assertRaises(SystemExit):
                    main()
                with patch.dict('os.environ', {'SCRIPTER_ENGINE': 'nope'}), \
                     patch('sys.argv', base), self.assertRaises(SystemExit):
                    main()
            finally:
                for item in reversed(patches):
                    item.stop()


class CompareTests(unittest.TestCase):
    def test_side_by_side_raw_transcripts(self):
        calls = []

        def mlx_run(*args, **kwargs):
            calls.append(('mlx', kwargs.get('prompt')))
            return [{'text': '안녕하세요', 'start': 0.1, 'end': 0.5},
                    {'text': ' 적분', 'start': 0.5, 'end': 1.0}]

        def cohere_run(*args, **kwargs):
            calls.append(('cohere', kwargs.get('prompt')))
            return [{'text': '안녕하세요', 'start': 0.2, 'end': 0.6}]

        with tempfile.TemporaryDirectory() as folder:
            audio = Path(folder) / 'talk.m4a'
            audio.write_bytes(b'not-audio')
            glossary = Path(folder) / 'terms.txt'
            glossary.write_text('마크벡터\n', encoding='utf-8')
            output = Path(folder) / 'ab'
            with patch('scripter.probe', return_value=12.0), \
                 patch('scripter.mlx_available', return_value=True), \
                 patch('scripter.cohere_available', return_value=True):
                rows = compare_transcripts(
                    audio, output, glossary=glossary,
                    runners=(
                        ('mlx', 'large-v3', mlx_run),
                        ('cohere', COHERE_REPO, cohere_run),
                    ))
            self.assertEqual(calls, [('mlx', '마크벡터'), ('cohere', None)])
            self.assertEqual([row['engine'] for row in rows], ['mlx', 'cohere'])
            mlx_words = json.loads((output / 'mlx.words.json').read_text(encoding='utf-8'))
            self.assertEqual(mlx_words[1]['text'], ' 적분')
            self.assertIn('적분', (output / 'mlx.txt').read_text(encoding='utf-8'))
            self.assertIn('안녕하세요', (output / 'cohere.txt').read_text(encoding='utf-8'))
            timing = json.loads((output / 'timing.json').read_text(encoding='utf-8'))
            self.assertEqual(timing['duration_sec'], 12.0)
            self.assertEqual(timing['language'], 'ko')
            self.assertEqual(timing['engines'][1]['model'], COHERE_REPO)
            self.assertGreaterEqual(timing['engines'][0]['seconds'], 0)


if __name__ == '__main__':
    unittest.main()
