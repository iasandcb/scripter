"""Save raw (pre-correct) transcripts from two engines on the same audio.

Apple Silicon, with mlx-whisper and the cohere extra installed:

    uv run python compare_engines.py -i files/recording.m4a -o files/ab

Writes files/ab/mlx.txt, files/ab/cohere.txt, matching .words.json files, and
timing.json. mlx receives the glossary hint; Cohere Transcribe 2 does not.
--correct is not run.
"""
import argparse
import json
import time
from pathlib import Path

import scripter


def compare_transcripts(audio, output, language='ko', glossary=None, runners=None):
    """Run each engine, write its words and text, and return the timing rows."""
    audio, output = Path(audio), Path(output)
    if not audio.is_file():
        raise RuntimeError(f'음성 파일이 없습니다: {audio}')
    runners = list(runners or (
        ('mlx', 'large-v3', scripter.transcribe_mlx),
        ('cohere', scripter.COHERE_REPO, scripter.transcribe_cohere),
    ))
    names = {name for name, _, _ in runners}
    if 'mlx' in names and not scripter.mlx_available():
        raise RuntimeError('mlx 비교는 Apple Silicon의 mlx-whisper가 있어야 합니다.')
    if 'cohere' in names and not scripter.cohere_available():
        raise RuntimeError('cohere 비교는 Apple Silicon에서 `uv sync --locked --extra cohere`가 있어야 합니다.')
    output.mkdir(parents=True, exist_ok=True)
    duration = scripter.probe(audio)
    terms = scripter.load_glossary(glossary) if glossary else []
    prompt, _ = scripter.glossary_prompt(terms)
    rows = []
    for name, model, recognize in runners:
        print(f'음성 인식: {name} {model}', flush=True)
        started = time.perf_counter()
        words = recognize(audio, model, language, Path('.models'), duration,
                          prompt=None if name == 'cohere' else prompt)
        elapsed = time.perf_counter() - started
        if not words:
            raise RuntimeError(f'{name}: 인식된 음성이 없습니다.')
        words_path = output / f'{name}.words.json'
        text_path = output / f'{name}.txt'
        words_path.write_text(json.dumps(words, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        text_path.write_text(scripter.document_text(scripter.typing_stream(words)), encoding='utf-8')
        row = {
            'engine': name,
            'model': model,
            'seconds': round(elapsed, 3),
            'words': len(words),
            'words_json': words_path.name,
            'text': text_path.name,
        }
        rows.append(row)
        print(f'비교: {name} {model} → {text_path} ({row["seconds"]:.1f}초, 단어 {row["words"]})', flush=True)
    summary = {
        'audio': str(audio),
        'language': language,
        'duration_sec': duration,
        'glossary': str(glossary) if glossary else None,
        'engines': rows,
    }
    (output / 'timing.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description='mlx와 Cohere Transcribe 2의 교정 전 전사를 나란히 저장합니다.')
    parser.add_argument('-i', '--input', type=Path, required=True, help='같은 엔진 비교에 쓸 음성 파일')
    parser.add_argument('-o', '--output', type=Path, required=True, help='mlx.txt, cohere.txt, timing.json을 쓸 폴더')
    parser.add_argument('--language', default='ko')
    parser.add_argument('--glossary', default=None,
                        help=f'용어집. 생략하면 {scripter.GLOSSARY_PATH}가 있을 때만 mlx에 힌트로 넘김. '
                             'cohere에는 넘기지 않음. 빈 문자열이면 둘 다 안 넘김')
    parser.add_argument('--mlx-model', default='large-v3')
    parser.add_argument('--cohere-model', default=scripter.COHERE_REPO)
    args = parser.parse_args(argv)
    try:
        glossary = scripter.resolve_glossary(args.glossary)
        compare_transcripts(
            args.input, args.output, language=args.language, glossary=glossary,
            runners=(
                ('mlx', args.mlx_model, scripter.transcribe_mlx),
                ('cohere', args.cohere_model, scripter.transcribe_cohere),
            ))
    except (RuntimeError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
