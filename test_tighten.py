import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripter import display_spans, edit_stream, typing_stream, main
from tighten import (
    Cut, TightenConfig, assemble_audio, audio_filter, edited_duration, kept_ranges,
    plan_cuts, remap_stream, removed_seconds, summary_line, write_report,
)


def words(*rows):
    return [{'text': text, 'start': start, 'end': end} for text, start, end in rows]


class PlanTests(unittest.TestCase):
    def cuts(self, rows, duration, **config):
        return plan_cuts(words(*rows), duration, TightenConfig(**config))

    def test_long_pause_keeps_a_gap_before_the_next_word(self):
        cuts = self.cuts([('안녕', 0.0, 0.5), ('다음', 4.0, 4.5)], 4.5)
        self.assertEqual(cuts, [Cut(0.5, 3.6, 'pause', '')])
        self.assertAlmostEqual(removed_seconds(cuts), 3.1, places=3)
        self.assertLess(cuts[0].end, 4.0)
        self.assertAlmostEqual(4.0 - cuts[0].end, 0.4, places=3)

    def test_pause_at_the_threshold_stays(self):
        self.assertEqual(self.cuts([('가', 0.0, 0.5), ('나', 2.0, 2.4)], 2.4), [])

    def test_blank_tokens_do_not_anchor_a_pause(self):
        cuts = self.cuts([('앞', 0.0, 0.4), ('', 2.0, 2.2), ('   ', 5.0, 5.2), ('뒤', 8.0, 8.4)], 8.4)
        self.assertEqual(len(cuts), 1)
        self.assertLess(cuts[0].start, 2.0)
        self.assertGreater(cuts[0].end, 5.2)
        self.assertAlmostEqual(8.0 - cuts[0].end, 0.4, places=3)

    def test_spaced_hesitation_is_one_token(self):
        cuts = self.cuts([('말', 0.0, 0.4), ('ㅎ ㅎ', 0.5, 1.1), ('어 어', 1.2, 1.6), ('끝', 1.7, 2.1)], 2.4)
        self.assertEqual([(cut.reason, cut.text) for cut in cuts],
                         [('laughter', 'ㅎㅎ'), ('filler', '어어')])

    def test_leading_and_trailing_silence(self):
        leading = self.cuts([('가', 5.0, 5.5)], 5.5)
        self.assertEqual(leading, [Cut(0.0, 4.6, 'pause', '')])
        trailing = self.cuts([('가', 0.0, 0.5)], 5.0)
        self.assertEqual(trailing, [Cut(0.9, 5.0, 'pause', '')])
        self.assertAlmostEqual(0.9 - 0.5, 0.4, places=3)

    def test_pure_fillers_go_and_real_words_stay(self):
        # The fillers sit inside a short gap so this checks tokens, not pauses.
        rows = [
            ('어떻게', 0.0, 0.3), ('음악', 0.4, 0.7), ('억울', 0.8, 1.1),
            ('그래서', 1.2, 1.5), ('어', 1.6, 1.8), ('음,', 1.85, 2.0),
            ('으', 2.05, 2.2), ('어어', 2.25, 2.5), ('흠', 2.55, 2.75),
            ('끝', 2.8, 3.1),
        ]
        cuts = self.cuts(rows, 3.4)
        self.assertEqual([cut.text for cut in cuts], ['어', '음', '으', '어어', '흠'])
        self.assertTrue(all(cut.reason == 'filler' for cut in cuts))

    def test_eok_beside_a_number_stays(self):
        self.assertEqual(self.cuts([('삼천', 0.0, 0.4), ('억', 0.4, 0.7), ('원', 0.7, 1.1)], 1.5), [])
        self.assertEqual(self.cuts([('3억', 0.0, 0.5), ('입니다', 0.6, 1.0)], 1.2), [])
        alone = self.cuts([('정말', 0.0, 0.4), ('억', 1.0, 1.3), ('그렇죠', 2.0, 2.5)], 3.0)
        self.assertEqual([cut.text for cut in alone], ['억'])

    def test_ambiguous_words_need_the_opt_in_and_a_real_gap(self):
        detached = [
            ('주제', 0.0, 0.5), ('이제', 1.2, 1.5), ('입니다', 2.2, 2.8),
            ('끝', 3.0, 3.3), ('그', 4.2, 4.4), ('뭐', 4.5, 4.7), ('시작', 5.6, 6.0),
        ]
        self.assertEqual(self.cuts(detached, 6.0), [])
        opted = self.cuts(detached, 6.0, ambiguous=True)
        texts = [cut.text for cut in opted]
        self.assertIn('이제', texts)
        self.assertTrue(any('그' in text and '뭐' in text for text in texts))
        attached = self.cuts([('이제', 0.0, 0.3), ('시작합니다', 0.4, 1.2)], 1.5, ambiguous=True)
        self.assertEqual(attached, [])
        self.assertEqual(self.cuts([('그거', 0.0, 0.4), ('뭐가', 1.0, 1.4)], 2.0, ambiguous=True), [])

    def test_extra_list_cuts_the_whole_token_only(self):
        cuts = self.cuts([('아직', 0.0, 0.4), ('아', 0.5, 0.8), ('자', 0.9, 1.1)], 1.5,
                         extra_fillers=('아', '자'))
        self.assertEqual([cut.text for cut in cuts], ['아', '자'])

    def test_laughter_cues_and_not_other_stage_directions(self):
        rows = [
            ('설명', 0.0, 0.4), ('[😀웃음]', 0.5, 1.2), ('계속', 1.3, 1.7),
            ('ㅎㅎㅎ', 1.8, 2.4), ('하하하', 2.5, 3.0), ('[목을 가다듬음]', 3.1, 3.6),
            ('[한숨]', 3.7, 4.0), ('웃음이', 4.1, 4.6), ('나요', 4.7, 5.0),
        ]
        cuts = self.cuts(rows, 5.2)
        self.assertEqual([cut.reason for cut in cuts], ['laughter', 'laughter', 'laughter'])
        self.assertTrue(all('가다듬' not in cut.text and '한숨' not in cut.text for cut in cuts))
        self.assertNotIn('웃음이', [cut.text for cut in cuts])

    def test_pause_absorbs_a_filler_without_double_counting(self):
        cuts = self.cuts([
            ('앞', 0.0, 0.5), ('어', 3.0, 3.2), ('뒤', 6.0, 6.4),
        ], 6.4)
        self.assertEqual(len(cuts), 1)
        self.assertEqual(cuts[0].reason, 'filler+pause')
        self.assertEqual(cuts[0].text, '어')
        self.assertAlmostEqual(cuts[0].start, 0.5, places=3)
        self.assertAlmostEqual(6.0 - cuts[0].end, 0.4, places=3)
        self.assertAlmostEqual(removed_seconds(cuts), cuts[0].end - cuts[0].start, places=3)
        self.assertAlmostEqual(
            sum(end - start for start, end in kept_ranges(6.4, cuts)) + removed_seconds(cuts), 6.4, places=3)
        again = self.cuts([
            ('앞', 0.0, 0.5), ('어', 3.0, 3.2), ('뒤', 6.0, 6.4),
        ], 6.4)
        self.assertEqual(again, cuts)

    def test_cuts_stay_inside_the_clip_and_do_not_cover_kept_words(self):
        rows = [('가', 0.2, 0.6), ('어', 1.0, 1.2), ('나', 3.5, 4.0)]
        cuts = self.cuts(rows, 4.0)
        cursor = 0.0
        for cut in cuts:
            self.assertGreaterEqual(cut.start, cursor)
            self.assertLessEqual(cut.end, 4.0)
            for text, start, end in rows:
                if text == '어':
                    continue
                self.assertFalse(cut.start < end and cut.end > start)
            cursor = cut.end

    def test_remap_drops_the_filler_and_shifts_the_rest(self):
        cuts = [Cut(1.0, 1.4, 'filler', '어')]
        stream = [('text', '안', 0.2), ('text', '어', 1.0), ('text', '녕', 2.5)]
        self.assertEqual(remap_stream(stream, cuts), [('text', '안', 0.2), ('text', '녕', 2.1)])
        self.assertAlmostEqual(edited_duration(10, cuts), 9.6, places=3)
        ranges = kept_ranges(10, cuts)
        self.assertAlmostEqual(sum(end - start for start, end in ranges), 9.6, places=3)

    def test_summary_line_has_counts_only(self):
        cuts = [Cut(1.0, 1.4, 'filler', '어'), Cut(3.0, 8.5, 'pause', '')]
        self.assertEqual(summary_line(cuts, report_name='video.tighten.json'),
                         '타이트닝: 2곳, 5.9초 제거 (video.tighten.json)')
        self.assertEqual(summary_line(cuts, dry_run=True), '타이트닝 미리보기: 2곳, 5.9초 제거')
        self.assertNotIn('어', summary_line(cuts))

    def test_report_lists_every_cut_on_the_source_clock(self):
        config = TightenConfig()
        cuts = [Cut(1.25, 3.5, 'pause', '')]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'video.tighten.json'
            write_report(path, cuts, 10, config, dry_run=True, offset=60)
            report = json.loads(path.read_text(encoding='utf-8'))
        self.assertFalse(report['applied'])
        self.assertTrue(report['dry_run'])
        self.assertEqual(report['removed_seconds'], 2.25)
        self.assertEqual(report['edited_duration'], 7.75)
        self.assertEqual(report['cuts'][0]['start_at'], '00:01:01.250')
        self.assertEqual(report['cuts'][0]['reason'], 'pause')
        self.assertEqual(report['cuts'][0]['saved'], 2.25)
        self.assertNotIn('transcript', report)

    def test_aligned_edit_keeps_a_corrected_word_and_its_spoken_end(self):
        source = [{'text': ' 어어', 'start': 1.0, 'end': 1.5}, {'text': ' 다음', 'start': 2.0, 'end': 2.5}]
        original = display_spans(source, typing_stream(source))
        self.assertAlmostEqual(original[0]['end'], 1.5, places=3)
        edited = edit_stream(typing_stream(source), '중요 다음')
        spans = display_spans(source, edited)
        self.assertIn('중요', spans[0]['text'])
        self.assertEqual(plan_cuts(spans, 3.0, TightenConfig()), [])
        kept = plan_cuts(original, 3.0, TightenConfig())
        self.assertEqual([cut.text for cut in kept], ['어어'])


class AudioFilterTests(unittest.TestCase):
    def test_fades_sit_inside_pieces_so_duration_does_not_shrink(self):
        ranges = [(0.0, 1.0), (2.0, 4.0)]
        graph = audio_filter(ranges, offset=5, fade=0.015)
        self.assertIn('atrim=start=5.000:end=6.000', graph)
        self.assertIn('atrim=start=7.000:end=9.000', graph)
        self.assertIn('afade=t=in', graph)
        self.assertIn('curve=qsin', graph)
        self.assertIn('concat=n=2', graph)
        self.assertNotIn('acrossfade', graph)

    def test_assembled_wav_matches_the_kept_length(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'tone.wav'
            dest = Path(folder) / 'out.wav'
            subprocess.run(
                ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'lavfi',
                 '-i', 'sine=frequency=440:duration=4', '-ar', '48000', '-ac', '1', str(source)],
                check=True)
            assemble_audio(source, dest, [(0.0, 1.0), (2.0, 4.0)], offset=0, fade=0.015)
            probed = float(subprocess.check_output(
                ['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                 '-of', 'default=nw=1:nk=1', str(dest)], text=True))
            self.assertAlmostEqual(probed, 3.0, delta=0.05)


class CliTests(unittest.TestCase):
    def run_main(self, argv, total=10):
        with patch('sys.argv', ['scripter.py', '--no-slides', *argv]), \
             patch.dict('os.environ', {'OPENAI_API_KEY': 'test'}, clear=False), \
             patch('scripter.shutil.which', return_value='tool'), \
             patch('scripter.fetch_spoken_math', return_value=None), \
             patch('scripter.Path.is_file', lambda path: path.suffix in ('.m4a', '.ttc') or path.exists()), \
             patch('scripter.probe', return_value=total), \
             patch('scripter.mlx_available', return_value=False), \
             patch('scripter.transcribe', return_value=[
                 {'text': ' 안녕하세요', 'start': 1.0, 'end': 2.0},
                 {'text': ' 어', 'start': 2.2, 'end': 2.5},
                 {'text': ' 다음', 'start': 8.0, 'end': 8.5}]) as transcribe, \
             patch('scripter.render') as render, \
             patch('scripter.resolve_highlights', return_value=[]), \
             patch('scripter.tighten.assemble_audio') as assemble, \
             patch('sys.stdout'):
            main()
        return transcribe, render, assemble

    def test_dry_run_writes_the_report_and_leaves_the_timeline(self):
        with tempfile.TemporaryDirectory() as folder:
            audio, output = Path(folder) / 'talk.m4a', Path(folder) / 'talk.mp4'
            _, render, assemble = self.run_main(
                ['-i', str(audio), '-o', str(output), '--tighten-dry-run'])
            assemble.assert_not_called()
            self.assertEqual(render.call_args.args[3], 10)
            self.assertNotIn('seek', render.call_args.kwargs)
            shown = ''.join(item[1] for item in render.call_args.args[2] if item[0] == 'text')
            self.assertIn('어', shown)
            report = json.loads(output.with_suffix('.tighten.json').read_text(encoding='utf-8'))
            self.assertTrue(report['dry_run'])
            self.assertFalse(report['applied'])
            self.assertGreater(report['removed_seconds'], 0)
            self.assertTrue(all('start_at' in cut and 'reason' in cut and 'saved' in cut
                                for cut in report['cuts']))
            saved = json.loads(output.with_suffix('.words.json').read_text(encoding='utf-8'))
            self.assertEqual(saved[1]['text'], ' 어')
            self.assertEqual(saved[1]['start'], 2.2)
            self.assertIn('어', output.with_suffix('.txt').read_text(encoding='utf-8'))

    def test_apply_remaps_subtitles_and_keeps_words_json(self):
        with tempfile.TemporaryDirectory() as folder:
            audio, output = Path(folder) / 'talk.m4a', Path(folder) / 'talk.mp4'
            with patch('sys.stdout', new_callable=__import__('io').StringIO) as printed:
                with patch('sys.argv', ['scripter.py', '-i', str(audio), '-o', str(output),
                                         '--tighten', '--no-slides']), \
                     patch.dict('os.environ', {'OPENAI_API_KEY': 'test'}, clear=False), \
                     patch('scripter.shutil.which', return_value='tool'), \
                     patch('scripter.fetch_spoken_math', return_value=None), \
                     patch('scripter.Path.is_file', lambda path: path.suffix in ('.m4a', '.ttc') or path.exists()), \
                     patch('scripter.probe', return_value=10), \
                     patch('scripter.mlx_available', return_value=False), \
                     patch('scripter.transcribe', return_value=[
                         {'text': ' 안녕하세요', 'start': 1.0, 'end': 2.0},
                         {'text': ' 어', 'start': 2.2, 'end': 2.5},
                         {'text': ' 다음', 'start': 8.0, 'end': 8.5}]), \
                     patch('scripter.render') as render, \
                     patch('scripter.resolve_highlights', return_value=[]), \
                     patch('scripter.tighten.assemble_audio') as assemble:
                    main()
            assemble.assert_called_once()
            ranges = assemble.call_args.args[2]
            self.assertAlmostEqual(sum(end - start for start, end in ranges), 4.4, places=2)
            self.assertAlmostEqual(render.call_args.args[3], 4.4, places=2)
            self.assertEqual(render.call_args.kwargs.get('seek', render.call_args.args[5] if len(render.call_args.args) > 5 else None), 0)
            shown = ''.join(item[1] for item in render.call_args.args[2] if item[0] == 'text')
            self.assertNotIn('어', shown)
            self.assertIn('다음', shown)
            later = [item[-1] for item in render.call_args.args[2] if item[0] == 'text' and item[1] == '다']
            self.assertTrue(later)
            self.assertLess(later[0], 8.0)
            words_path = output.with_suffix('.words.json')
            saved = json.loads(words_path.read_text(encoding='utf-8'))
            self.assertEqual([word['start'] for word in saved], [1.0, 2.2, 8.0])
            self.assertIn('어', output.with_suffix('.txt').read_text(encoding='utf-8'))
            line = next(line for line in printed.getvalue().splitlines() if line.startswith('타이트닝:'))
            self.assertNotIn('안녕', line)
            self.assertIn('초 제거', line)
            report = json.loads(output.with_suffix('.tighten.json').read_text(encoding='utf-8'))
            self.assertTrue(report['applied'])
            self.assertFalse(report['dry_run'])

    def test_resume_replans_without_rewriting_word_times(self):
        with tempfile.TemporaryDirectory() as folder:
            audio, output = Path(folder) / 'talk.m4a', Path(folder) / 'talk.mp4'
            self.run_main(['-i', str(audio), '-o', str(output), '--no-video'])
            original = output.with_suffix('.words.json').read_text(encoding='utf-8')
            transcribe, _, _ = self.run_main(
                ['-i', str(audio), '-o', str(output), '--resume', '--tighten-dry-run'])
            transcribe.assert_not_called()
            self.assertEqual(output.with_suffix('.words.json').read_text(encoding='utf-8'), original)
            report = json.loads(output.with_suffix('.tighten.json').read_text(encoding='utf-8'))
            self.assertTrue(report['dry_run'])
            self.assertGreater(report['cut_count'], 0)

    def test_bad_gap_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            audio = Path(folder) / 'talk.m4a'
            with patch('sys.stderr'), self.assertRaises(SystemExit):
                self.run_main(['-i', str(audio), '--tighten', '--tighten-min-pause', '0.3',
                               '--tighten-keep-gap', '0.4'])

    def test_default_applies_without_the_flag(self):
        with tempfile.TemporaryDirectory() as folder:
            audio, output = Path(folder) / 'talk.m4a', Path(folder) / 'talk.mp4'
            _, render, assemble = self.run_main(['-i', str(audio), '-o', str(output)])
            assemble.assert_called_once()
            self.assertAlmostEqual(render.call_args.args[3], 4.4, places=2)
            report = json.loads(output.with_suffix('.tighten.json').read_text(encoding='utf-8'))
            self.assertTrue(report['applied'])
            self.assertFalse(report['ambiguous'])

    def test_no_tighten_keeps_the_full_timeline(self):
        with tempfile.TemporaryDirectory() as folder:
            audio, output = Path(folder) / 'talk.m4a', Path(folder) / 'talk.mp4'
            _, render, assemble = self.run_main(
                ['-i', str(audio), '-o', str(output), '--no-tighten'])
            assemble.assert_not_called()
            self.assertEqual(render.call_args.args[3], 10)
            shown = ''.join(item[1] for item in render.call_args.args[2] if item[0] == 'text')
            self.assertIn('어', shown)
            self.assertFalse(output.with_suffix('.tighten.json').exists())

    def test_env_zero_and_flags_override_each_other(self):
        with tempfile.TemporaryDirectory() as folder:
            audio, output = Path(folder) / 'talk.m4a', Path(folder) / 'talk.mp4'
            with patch.dict('os.environ', {'SCRIPTER_TIGHTEN': '0'}, clear=False):
                _, render, assemble = self.run_main(['-i', str(audio), '-o', str(output)])
            assemble.assert_not_called()
            self.assertEqual(render.call_args.args[3], 10)
            with patch.dict('os.environ', {'SCRIPTER_TIGHTEN': '0'}, clear=False):
                _, _, assemble = self.run_main(['-i', str(audio), '-o', str(output), '--tighten'])
            assemble.assert_called_once()
            with patch.dict('os.environ', {'SCRIPTER_TIGHTEN': '1'}, clear=False):
                _, render, assemble = self.run_main(
                    ['-i', str(audio), '-o', str(output), '--no-tighten'])
            assemble.assert_not_called()
            self.assertEqual(render.call_args.args[3], 10)

    def test_both_flags_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            audio = Path(folder) / 'talk.m4a'
            with patch('sys.stderr'), self.assertRaises(SystemExit):
                self.run_main(['-i', str(audio), '--tighten', '--no-tighten'])

    def test_env_turns_the_worker_flag_on_for_a_preview(self):
        with tempfile.TemporaryDirectory() as folder:
            audio, output = Path(folder) / 'talk.m4a', Path(folder) / 'talk.mp4'
            with patch.dict('os.environ', {'SCRIPTER_TIGHTEN_DRY_RUN': '1'}, clear=False):
                _, render, assemble = self.run_main(['-i', str(audio), '-o', str(output), '--no-video'])
            assemble.assert_not_called()
            render.assert_not_called()
            report = json.loads(output.with_suffix('.tighten.json').read_text(encoding='utf-8'))
            self.assertTrue(report['dry_run'])
            self.assertFalse(report['applied'])


if __name__ == '__main__':
    unittest.main()
