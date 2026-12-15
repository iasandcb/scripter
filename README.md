# 음성 타이핑 영상 생성기

`files/audio.m4a` (또는 `files` 안의 유일한 음성 파일)를 로컬 Whisper로 인식하고, 말한 내용을 장표로 보여주는 MP4를 만듭니다. 장표는 CLI와 워커 모두 기본으로 켜져 있습니다. 내용 챕터마다 제목과 짧은 글머리가 있고, 글머리는 그 말이 나오는 시각에 하나씩 나타납니다. 핵심 문장은 그 시각에 전체 화면으로 띄웠다가 다시 그 챕터 장표로 돌아옵니다. 전사 자막(한 글자씩 등장, 기본 7줄이 차면 다음 글자에서 화면을 지움)은 `--no-slides` 또는 `SCRIPTER_SLIDES=0`입니다.

## 설치 및 실행 (macOS)

uv와 FFmpeg가 필요합니다 (`brew install uv ffmpeg`). Python 버전은 `.python-version`, 의존성은 `pyproject.toml`과 `uv.lock`으로 관리합니다. `uv sync --locked`가 가상환경을 생성하고 잠긴 버전을 설치합니다.

```sh
uv sync --locked
# 짧은 구간으로 품질 확인
uv run scripter.py --duration 20 -o files/preview.mp4
# 전체 음성
uv run scripter.py
```

첫 실행 시 Hugging Face에서 모델을 `.models/`에 다운로드합니다. 기본 실행의 음성 인식은 로컬에서 처리합니다. `--youtube`는 전사문과 썸네일 생성 지시를 OpenAI API로 전송합니다.

### 음성 인식 엔진

- Apple Silicon Mac에서는 [mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper)로 GPU에서 `large-v3` 모델을 씁니다(약 3GB, 처음 한 번 다운로드). 약 44분 음성이 5분 안팎에 인식됩니다.
- 그 밖의 컴퓨터에서는 [faster-whisper](https://github.com/SYSTRAN/faster-whisper)로 CPU에서 `small` 모델을 씁니다.
- `--engine mlx`, `--engine faster-whisper`, `--engine cohere`로 엔진을, `--model`로 모델을 고를 수 있습니다. Whisper 모델은 `tiny`, `small`, `medium`, `large-v3`, `large-v3-turbo` 등입니다. 실행 시 `음성 인식: mlx large-v3`처럼 쓰는 엔진과 모델을 출력합니다. 플래그를 생략하면 환경 변수 `SCRIPTER_ENGINE`을 보고, 그것도 없으면 `auto`입니다. `auto`는 가능하면 mlx, 아니면 faster-whisper입니다. 플래그가 환경 변수보다 우선합니다.
- `--engine modal`은 [Modal](https://modal.com)의 L4 GPU에서 faster-whisper `large-v3`(VAD, `beam_size=5`)를 돌립니다. 처음 한 번 `uv run modal setup`으로 로그인하세요. 첫 실행에는 이미지 빌드와 모델 다운로드로 몇 분 더 걸리고, 모델은 Modal 볼륨 `scripter-whisper-models`에 저장됩니다. 음성이 16kHz 모노 FLAC으로 Modal 서버에 전송되며, 사용한 만큼 Modal 요금이 부과됩니다. 55분 녹음 기준으로 약 7분이 걸려 mlx와 속도가 비슷했고, 정확도는 mlx와 비슷하거나 낮을 수 있습니다(웃음 구간에서 `ㅎ`이 반복되거나 글자가 깨지는 경우가 있었습니다). Apple Silicon이 없는 환경에서 쓰는 선택지로 보세요.
- 같은 large-v3라도 faster-whisper(CPU)가 조금 더 정확하지만 녹음 길이의 1.5배 이상 걸립니다(`--engine faster-whisper --model large-v3`). `large-v3-turbo`는 빠르지만 문장부호가 없어 문장마다 줄넘김이 되지 않고, 끝에 없는 말을 지어내는 경우가 있어 권하지 않습니다.
- mlx 엔진은 VAD(무음 걸러내기)가 없어서, 쉬는 구간에서 없는 말을 지어내지 않도록 이전 문장에 기대지 않고(`condition_on_previous_text=False`) 긴 무음 속 단어를 건너뛰게(`hallucination_silence_threshold`) 설정했습니다.
- `--engine cohere`는 Apple Silicon에서 [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)(2026-12-07, Apache 2.0)를 [mlx-audio](https://github.com/Blaizzy/mlx-audio)로 돌립니다. 체크포인트는 [mlx-community/cohere-transcribe-2.0-bf16](https://huggingface.co/mlx-community/cohere-transcribe-2.0-bf16)이고 약 4.34GB(bfloat16)이며 처음 한 번 `.models/`에 받습니다. 모델 카드의 M4 Pro 측정은 단어 시각을 켰을 때 약 46배속, 메모리 약 4.5GB입니다. 35초보다 긴 음성은 조용한 지점에서 나누고, 단어 시각은 녹음 처음을 0으로 이어 붙입니다. 1시간 파일도 같은 시계입니다. 언어는 기본 `ko`입니다. 이 모델은 프롬프트·용어집 편향이 없어서 용어집을 인식에 넘기지 않습니다. `--correct`는 용어집을 그대로 씁니다. 전사는 말한 그대로(verbatim)라서 추임새와 반복이 남고, 쉼·웃음 자르기가 그 말을 볼 수 있습니다. 같은 Mac에서 이미 mlx-whisper를 쓰고, bf16 체크포인트가 단어 시각을 양자화 없이 내므로 [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp)의 GGUF 대신 mlx-audio를 씁니다. mlx-audio의 이 모델은 아직 PyPI에 없어서 GitHub 커밋에서 설치합니다. `uv sync --locked`만으로는 깔리지 않고, Apple Silicon에서 `uv sync --locked --extra cohere`로 설치합니다. 그 밖의 컴퓨터에서는 이 추가 묶음이 설치되지 않아 기존 `uv sync --locked`가 그대로입니다. 워커의 기본 엔진은 바꾸지 않았습니다. 워커가 쓰게 하려면 `.env`에 `SCRIPTER_ENGINE=cohere`를 넣습니다.

```sh
uv sync --locked --extra cohere
uv run scripter.py -i files/recording.m4a --no-video --engine cohere
# 또는 .env / 셸의 SCRIPTER_ENGINE=cohere. --engine을 주면 그 값이 우선합니다.
```

같은 녹음의 교정 전 전사를 mlx와 나란히 보려면 다음입니다. `--correct`는 하지 않습니다. mlx만 용어집 힌트를 받고 cohere는 받지 않습니다. 걸린 시간은 `timing.json`에 남습니다. Apple Silicon에서 mlx-whisper와 `--extra cohere`가 있을 때 동작합니다.

```sh
uv run python compare_engines.py -i files/recording.m4a -o files/ab
# files/ab/mlx.txt  files/ab/mlx.words.json
# files/ab/cohere.txt  files/ab/cohere.words.json
# files/ab/timing.json
```

음성 인식과 렌더링 단계마다 `렌더링: 30.0 / 120.0초 (25.0%)`처럼 처리한 음성/영상 길이와 진행률을 출력합니다. 구간 지정 시 선택한 구간 길이를 기준으로 계산합니다. faster-whisper와 cohere의 인식은 인식된 구간마다(mlx는 진행 막대로), 렌더링은 영상 10초마다 출력하며 각 단계가 끝나면 100%를 표시합니다. 이 진행률은 처리 분량 기준이며, 실제 소요 시간의 비율은 아닙니다.

### 용어집

자주 나오는 이름과 용어는 `files/glossary.txt`에 한 줄에 하나씩 적습니다. `#`으로 시작하는 줄은 주석입니다. 파일이 있으면 음성 인식 힌트로 쓰고, `--correct`를 쓸 때는 교정 요청의 맥락으로도 넘깁니다. 다른 파일은 `--glossary 경로`, 용어집을 끄려면 `--glossary ''`.

```
# files/glossary.txt
마크벡터
수식시작
수식끝
AsciiMath
```

- mlx는 이 목록을 `initial_prompt`로 넘깁니다. `condition_on_previous_text=False`와 `hallucination_silence_threshold`는 그대로입니다. 그 설정에서 힌트는 첫 약 30초 창에만 들어가고, 다음 창에는 앞의 인식 결과도 힌트도 넘어가지 않습니다. 그래서 힌트가 쉬는 구간마다 반복되는 고리는 생기지 않습니다. 힌트를 뒤 창까지 옮기려면 이전 문장에 기대야 하고, 그 설정이 무음 구간 환각이 이어지는 원인입니다.
- faster-whisper와 `--engine modal`은 같은 목록을 `hotwords`로 넘깁니다. 매 인식 창 앞에 붙으며, VAD와 `beam_size=5`는 그대로입니다. `initial_prompt`는 첫 창 이후로 밀려나므로 쓰지 않습니다.
- `--engine cohere`에는 이 목록을 넘기지 않습니다. Cohere Transcribe 2는 자유 프롬프트와 용어집을 받지 않습니다. `--correct`에는 약 4000자까지 그대로 넘깁니다.
- 음성 인식 힌트는 약 200자에서 용어 단위로 자르고, 넘치면 앞부분만 넣습니다. `--correct`에는 약 4000자까지 넘깁니다.
- 용어집은 짧게, 녹음에 실제로 나오는 말만 적으세요. 길거나 말과 무관하면 그 단어를 들은 것처럼 받아쓰는 경우가 있습니다.

## 결과와 조정

### 입력 파일 지정

`-i` 또는 `--input`으로 음성 파일 경로를 지정합니다. 생략하면 `files/audio.m4a` (또는 `files` 안의 유일한 음성 파일)를 사용합니다.

```sh
uv run scripter.py -i /path/to/recording.m4a -o files/video.mp4
uv run scripter.py --input "./녹음 파일.m4a" --duration 02:00 -o files/preview.mp4
# 기존 위치 인자 방식도 지원
uv run scripter.py recording.m4a -o files/video.mp4
```

위치 인자와 `--input`은 함께 지정할 수 없습니다.

### 전사문만 먼저 만들고 영상은 나중에

`--no-video`는 음성 인식과 전사문(`.words.json`, `.txt`)까지만 만들고 영상은 만들지 않습니다. `.txt`를 확인하고 고친 뒤 같은 입력·출력과 구간으로 `--resume`을 실행하면, 음성 인식 없이 고친 `.txt`의 내용으로 영상을 만듭니다. 유튜브 자료도 필요하면 `--resume`에 `--youtube`를 함께 지정하세요. 고친 `.txt`가 그대로 제목·설명 생성에 쓰입니다. `--no-video`는 `--youtube`와 함께 쓸 수 없습니다.

```sh
uv run scripter.py -i files/20261007.m4a --no-video
# files/20261007.txt 확인 후 수정 (잘못 인식된 말, 수식 등)
uv run scripter.py -i files/20261007.m4a --resume --youtube
# 고치기 전에 오인식·띄어쓰기·수식 마커를 먼저 교정하려면 --correct (아래 참고)
uv run scripter.py -i files/20261007.m4a --no-video --correct
```

`.txt`에는 시각이 없으므로, 언제 나타날지는 `.words.json`의 시각을 씁니다. `.txt`와 원래 인식 결과를 단어 단위로 맞춰 보고, 바뀌지 않은 단어는 원래 시각에, 고친 단어는 그 자리에 있던(바꾼) 단어들이 발화된 구간에 나눠 표시하고, 새로 추가한 단어는 바로 뒤 단어와 함께 나타납니다. 그래서 고친 단어도 대략 말한 때에 나타납니다.

- **수식 고치기**: `$$` 와 `$$` 사이의 AsciiMath를 바로 고치면 됩니다(예: `F(x) = int_0^t f(x) dx`). 고친 수식은 원래 수식 구간 동안 공백 단위로 조금씩 나타납니다. 고치지 않은 수식은 원래대로 나타납니다.
- **수식으로 바꾸기**: "수식시작"이 인식되지 않아 글자로 나온 부분은 그 말을 지우고 그 자리에 `$$ … $$` 문단을 넣으면, 지운 말의 발화 구간에 수식이 나타납니다.
- 편집하기 쉽도록 `.txt`는 문장(`.`, `?`, `!` 뒤)마다 줄을 바꿉니다. 이 줄바꿈은 편집용이라 영상에서는 공백으로 이어지며, 직접 줄을 바꾸거나 합쳐도 영상은 같습니다. `$$` 앞뒤의 빈 줄도 무시합니다.
- `--resume`만 쓰면 `.txt`를 덮어쓰지 않습니다. `.txt`가 없으면 `.words.json`만으로 만듭니다. `--resume --correct`는 교정 결과로 `.txt`를 바꿉니다.

`--resume`은 출력 경로(`-o`, 기본 `files/<입력 이름>.mp4`) 옆의 `.words.json`과 `.txt`를 읽으므로 `--transcript`와 함께 쓸 수 없습니다. `.txt`가 내용을 정하므로 `--resume` 전에는 `.words.json`의 글자를 고쳐도 반영되지 않습니다(시각 수정은 반영됩니다).

### 전사문 자동 교정

`--correct`는 전사문에서 잘못 들린 단어, 띄어쓰기, 놓친 "수식시작"/"수식끝"만 고칩니다. OpenAI API를 쓰며 API 요금이 발생합니다. 모델은 `--correct-model`(기본 `gpt-6-luna`, `--youtube-model`과 같은 기본값)입니다. 용어집이 있으면 그 표기를 맥락으로 함께 보냅니다.

교정은 말한 순서와 말한 내용을 유지합니다. 다시 쓰거나, 요약하거나, 문장 순서를 바꾸지 않고, 잘못 들린 단어만 바꿉니다. 이미 있는 `$$ … $$` 수식 블록은 그대로 둡니다. 놓친 수식 마커는 "수식시작"/"수식끝"으로 고친 뒤, 수식 말 규칙으로 `$$ … $$` 문단을 만듭니다. 규칙을 받지 못하면(오프라인 등) 마커는 그 말로 남습니다.

교정 직전 전사문은 `.raw.txt`에 저장하고, 교정 결과는 `.txt`에 씁니다. 바뀐 줄만 출력합니다. `.raw.txt`는 그 실행의 교정 전 내용이라, `--correct`를 다시 실행하면 그때의 `.txt`로 덮어씁니다.

바뀐 단어 비율이 `--correct-threshold`(기본 `0.1`, 10%)를 넘으면 경고하고 `.txt`는 원본을 유지합니다. 차이를 보고 그래도 적용하려면 `--correct-force`. 비율은 단어가 바뀌거나 늘거나 줄면 더 긴 쪽을 셉니다. 띄어쓰기로 한 단어가 둘로 나뉘어도 비율에 들어갑니다. 짧은 전사문이거나 고칠 곳이 많으면 기준을 넘기 쉬우니, 그때는 기준을 올리거나 `--correct-force`를 쓰세요.

긴 전사문은 줄 경계에서 약 2500자씩 나누어 교정합니다. `$$` 블록 중간은 자르지 않습니다. 한 구간이 비거나, 단어의 절반을 넘게 바꾸거나, `$$` 블록 개수가 달라지면 그 구간만 원문을 유지하고 나머지 구간은 이어서 교정합니다. 연결이 한 번 실패하면 그 구간만 한 번 더 시도하고, 인증 오류(HTTP 401·403)면 거기서 멈춥니다.

```sh
# 인식하고 교정만. 출력된 차이를 본 뒤, 필요하면 .txt를 더 고치고 --resume
uv run scripter.py -i files/20261007.m4a --no-video --correct

# 인식, 교정, 영상. 유튜브 자료는 교정된 .txt로 만듭니다
uv run scripter.py -i files/20261007.m4a --correct --youtube

# 이미 만든 .txt를 교정하고 이어서 영상
uv run scripter.py -i files/20261007.m4a --resume --correct

# 이미 만든 전사문만 교정 (다시 인식하지 않음, 영상 없음)
uv run scripter.py -i files/20261007.m4a --transcript files/20261007.words.json --no-video --correct

# 기준을 넘겨도 적용
uv run scripter.py -i files/20261007.m4a --no-video --correct --correct-force
uv run scripter.py -i files/20261007.m4a --no-video --correct --correct-threshold 0.25 --correct-model gpt-6-luna
```

`--resume`, `--transcript`, `--chapters`처럼 다시 인식하지 않는 실행에서 `.txt`가 있으면 `--correct`는 그 파일을 고칩니다. 방금 인식한 실행은 새 인식 결과를 고치고, 예전에 고쳐 둔 `.txt`는 쓰지 않습니다. `--correct`는 `--thumbnail`과 함께 쓸 수 없습니다. `--chapters --correct`는 교정된 `.txt`로 챕터를 다시 만듭니다.

### 생성 구간 지정

```sh
# 초반 2분 (120 또는 02:00)
uv run scripter.py --duration 02:00 -o files/first-2min.mp4
# 원본 음성의 5분부터 7분 30초까지
uv run scripter.py --start 05:00 --end 07:30 -o files/section.mp4
# 5분부터 2분 동안
uv run scripter.py --start 05:00 --duration 02:00 -o files/section-2min.mp4
```

시각은 초, `MM:SS`, `HH:MM:SS` 형식을 지원합니다. `--end`와 `--duration`은 함께 사용할 수 없습니다. 종료 시각이 원본 길이를 넘으면 음성 끝까지만 생성하며, 시작만 지정하면 그 시각부터 끝까지 생성합니다. 지정한 구간만 음성 인식하므로 전체 음성을 먼저 인식할 필요가 없습니다.

JSON의 시각은 **원본 음성 기준**입니다. 구간 영상의 JSON을 다시 사용할 때도 동일한 `--start`와 `--end`(또는 `--duration`)를 지정하세요. 전체 음성의 JSON에서 원하는 구간만 재렌더링할 수도 있습니다. 구간 경계에 걸친 단어는 포함하며, 발화 중간에서 자르면 해당 단어가 일부만 들릴 수 있습니다.

```sh
uv run scripter.py --transcript files/section.words.json --start 05:00 --end 07:30 -o files/section-revised.mp4
```

- `files/video.mp4`: 1920×1080, 30fps, H.264 + AAC, 16:9.
- `files/video.txt`: 추출 텍스트. `--correct`를 쓰면 교정본입니다.
- `files/video.raw.txt`: `--correct`를 썼을 때, 교정 직전의 전사문.
- `files/video.words.json`: 단어별 시작/종료 시각. 텍스트나 시각을 수정한 뒤 재렌더링할 수 있습니다.
- `--font-size 80`: 글꼴 크기(px), 기본값 80. 더 크게 표시하려면 96 또는 112를 지정하세요.
- `--lines 5`: 화면에 쌓이는 최대 줄 수. 글꼴이 커지면 화면 높이에 맞춰 실제 줄 수를 줄입니다. 줄바꿈도 글꼴의 실제 폭에 맞춰 자동 조정됩니다.
- `--fps 60`: 더 촘촘한 시간 표현. 일반 타이핑 영상은 30fps 권장.
- `--font /path/to/font.ttf`: 다른 운영체제에서는 한글 폰트를 지정하세요.

```sh
uv run scripter.py --transcript files/video.words.json -o files/revised.mp4
```

글꼴을 크게 하여 초반 2분을 생성하려면:

```sh
uv run scripter.py --duration 02:00 --font-size 96 -o files/first-2min-large.mp4
```

이미 추출한 JSON을 재사용하면 음성 인식을 생략하고 글꼴 크기만 바꿀 수 있습니다:

```sh
uv run scripter.py --duration 02:00 --transcript files/first-2min.words.json --font-size 96 -o files/first-2min-large.mp4
```

단어 내부의 글자 시각은 단어 발화 구간을 균등 분할한 추정값입니다. Whisper의 오인식 또는 타이밍 오류는 JSON을 수정하거나 더 큰 모델로 재인식하세요. 화면 폭은 폰트의 실제 글자 폭으로 계산하며, 한글은 완성형 글자 단위로 나타납니다 (자모 입력 애니메이션은 아님).

해상도와 프레임레이트는 `--width`, `--height`, `--fps`로 변경할 수 있습니다. 출력 경로에 파일이 있으면 덮어씁니다.

## 쉼·추임새·웃음 자르기

영상에서 긴 쉼, 단독 추임새, 웃음 구간을 빼서 업로드본을 더 짧게 만듭니다. CLI와 워커 모두 **기본으로 켜져 있습니다.** 원본 길이 그대로 만들려면 `--no-tighten` 또는 `.env`의 `SCRIPTER_TIGHTEN=0`입니다. `--tighten`을 적어도 동작은 같습니다. 워커 설정을 바꾼 뒤에는 프로세스를 다시 띄우세요.

자르는 것은 세 가지입니다.

- **쉼**: 말과 말 사이가 `--tighten-min-pause`(기본 1.5초)보다 길 때만 줄입니다. 그 자리에는 `--tighten-keep-gap`(기본 0.4초)의 무음을 남겨, 문장이 딱 붙지 않게 합니다. 영상 끝의 긴 무음은 마지막 말 직후의 0.4초만 남깁니다.
- **추임새**: 토큰 전체가 `어`, `음`, `으`, `흠`이거나 그 음절을 반복한 말(`어어`, `음음`, `어음`)일 때 자릅니다. `어떻게`, `음악`처럼 그 음절로 시작하는 본말은 그대로 둡니다. `억`도 추임새로 보되, `삼천 억 원`처럼 숫자 옆이면 남깁니다.
- **웃음**: 단어 시각에 `[웃음]`, `[😀웃음]`, `laugh` 같은 표지가 있거나, `ㅎㅎㅎ`, `하하`, `흐흐`, `크크`처럼 웃음 소리만으로 된 토큰을 자릅니다. `[목을 가다듬음]`, `[한숨]`은 웃음이 아니라서 그대로 둡니다. 받아쓰기에 단어가 없는 긴 웃음은 위의 쉼 기준으로 빠집니다.

`그`, `뭐`, `이제`, `근데`는 본말인 경우가 많아 기본으로는 자르지 않습니다. `--tighten-ambiguous`(환경 변수 `SCRIPTER_TIGHTEN_AMBIGUOUS=1`)를 켜면, 앞뒤 본말과 `--tighten-isolation`(기본 0.45초) 안으로 붙어 있지 않을 때만 자릅니다. `이제 시작합니다`의 `이제`는 남고, 쉼 양쪽에 혼자 있는 `이제`는 빠집니다. 붙어 있어도 무조건 빼고 싶은 말은 `--tighten-extra 아,자`처럼 쉼표로 적습니다. 이 목록은 토큰 전체가 그 말일 때만 적용됩니다.

자른 경계는 `--tighten-fade`(기본 0.015초)만큼 페이드해서 클릭을 줄입니다. 페이드는 각 조각 안에서만 하므로 영상과 음성이 어긋나지 않습니다. 글자가 나타나는 시각과 챕터 시각은 짧아진 영상 기준입니다.

`.words.json`과 `.txt`는 원본 시각·원문 그대로입니다. `--resume`은 그 둘을 다시 맞춘 뒤, 같은 옵션으로 다시 자릅니다. 두 번 실행해도 같은 구간을 한 번만 뺍니다. `.txt`에서 `어`를 다른 말로 고치면 그 자리는 추임새로 자르지 않습니다. 고친 원고에서 빠진 말이 1.5초보다 긴 공백이 되면, 그 공백은 쉼으로 줄어듭니다.

미리 보려면 `--tighten-dry-run`(환경 변수 `SCRIPTER_TIGHTEN_DRY_RUN=1`)입니다. 영상은 그대로 두고, 제안만 `출력이름.tighten.json`에 씁니다. `--tighten`으로 실제로 자를 때도 같은 파일을 덮어씁니다. 각 항목에는 원본 음성 기준 시각(`start_at`, `.words.json`과 같은 시간축), 이유(`filler`, `laughter`, `pause`, 또는 `filler+pause`처럼 겹친 이유), 줄어드는 초가 있습니다. `--no-video --tighten-dry-run`이면 전사문과 이 목록만 만듭니다.

로그에는 `타이트닝: 12곳, 40.5초 제거 (video.tighten.json)`처럼 개수와 초만 남깁니다. 미리보기는 `타이트닝 미리보기:`로 시작합니다. 전사문 본문은 로그에 찍지 않습니다.

```sh
# 기본: 잘라서 영상까지
uv run scripter.py -i files/20261007.m4a --youtube
# 자르지 않음
uv run scripter.py -i files/20261007.m4a --no-tighten --youtube
# 목록만 확인
uv run scripter.py -i files/20261007.m4a --no-video --tighten-dry-run
# 고친 .txt로 이어서 (기본으로 같은 기준)
uv run scripter.py -i files/20261007.m4a --resume --youtube
# 그/뭐/이제/근데도, 떨어져 있을 때만
uv run scripter.py -i files/20261007.m4a --tighten-ambiguous
# 쉼 기준만 더 타이트하게 (1초보다 긴 쉼을 0.25초로)
uv run scripter.py -i files/20261007.m4a --tighten-min-pause 1 --tighten-keep-gap 0.25
```

## 장표

말한 내용을 발표 장표로 보여 줍니다. CLI와 워커 모두 **기본으로 켜져 있습니다.** 전사 자막으로 되돌리려면 `--no-slides` 또는 `.env`의 `SCRIPTER_SLIDES=0`. 워커 설정을 바꾼 뒤에는 프로세스를 다시 띄우세요.

장표가 켜지면 화면에 구워 넣은 전사 자막은 없습니다. 한국어 SRT는 영상 옆 `.srt`로 남고, 비공개 업로드 뒤에 따로 올라갑니다. 내용은 유튜브 설명과 같은 **본론 챕터**에서 옵니다. 챕터마다 장표 한 장이고, 제목과 그 구간에서 실제로 말한 요점 2~4줄입니다. 글머리는 그 말이 단어 시각에 닿을 때 하나씩 나타납니다. 첫 장표는 영상 시작부터 켜져 있습니다. 핵심 문장은 그 구간에 전체 화면으로 띄웠다가, 끝나면 그때까지 나온 글머리가 있는 챕터 장표로 돌아옵니다. 글꼴은 `--font`, 크기는 화면 높이에 맞추되 `--font-size`보다 작아지지 않습니다. 해상도는 `--width`와 `--height`(기본 1920×1080, 16:9)입니다. 장표는 무채색입니다. 배경은 자막의 푸른 회색이 아닌 `#1a1a1a`이고, 글자는 흰색입니다. 챕터 위치는 오른쪽 위의 `1 / 4` 같은 숫자로 보입니다.

시각은 자르기 전 클립 시각으로 고른 뒤, 타이트닝이 적용된 실행이면 `tighten.remap_time`으로 **최종 영상** 시각에 맞춥니다. 모델이 실패하거나 API 키가 없으면 자막으로 만들고, 작업은 실패하지 않습니다.

고른 제목과 글머리는 `출력이름.slides.json`에 남습니다. 같은 교정 전사로 다시 실행하면 모델을 다시 부르지 않습니다. `start`와 글머리 `at`는 **최종 영상** 시각이고, `source_start`와 `source_at`는 자르기 전 클립 시각입니다. 문장을 고치고 그 시각을 고정하려면 `"override": true`로 두세요. 그때의 `start`와 `at`는 영상 시각 그대로이고 모델을 부르지 않습니다. 파일을 지우면 다시 만듭니다.

로그에는 `장표: 6장 (video.slides.json)`처럼 장 수만 남깁니다. 전사 본문은 찍지 않습니다. 워커 진행 문구도 이 줄을 사용합니다.

```sh
uv run scripter.py -i files/20261007.m4a --youtube
uv run scripter.py -i files/20261007.m4a --no-slides
```

## 핵심 문장

그 말이 나오는 몇 초 동안 짧은 핵심 문장을 띄웁니다. 주장, 정의, 숫자, 공식처럼 시청자가 기억할 줄입니다. 인사·날씨·장비 이야기·추임새는 고르지 않습니다. CLI와 워커 모두 **기본으로 켜져 있습니다.** 끄려면 `--no-highlights` 또는 `.env`의 `SCRIPTER_HIGHLIGHTS=0`. 모델 호출이 실패하거나 API 키가 없으면 카드 없이 영상을 만듭니다. 작업은 실패하지 않습니다.

장표가 켜져 있으면 문장은 화면 전체를 차지했다가 챕터 장표로 돌아옵니다. `--no-slides`이면 예전처럼 전사 글자 아래 띠에 그립니다.

한 번에 최대 12개, 대략 4분에 하나, 카드 사이는 40초 이상입니다. 카드는 3.5~6.5초 보입니다. 글꼴은 `--font`와 같습니다.

고른 문장은 `출력이름.highlights.json`에 남습니다. 같은 교정 전사로 다시 실행하면 모델을 다시 부르지 않습니다. `start`/`end`는 **최종 영상** 시각이고, `source_start`/`source_end`는 자르기 전 클립 시각입니다. `--tighten`이 빼는 구간이 바뀌면 저장된 원본 시각을 `tighten.remap_time`으로 다시 옮겨 영상 시각만 갱신합니다. 문장을 고치고 그 시각을 고정하려면 `"override": true`로 두세요. 그때의 `start`/`end`는 영상 시각 그대로이고 모델을 부르지 않습니다. 파일을 지우면 다시 고릅니다.

```sh
uv run scripter.py -i files/20261007.m4a --youtube
uv run scripter.py -i files/20261007.m4a --no-highlights
```

유튜브 공식 권장 형식: https://support.google.com/youtube/answer/1722171

## 수식 받아쓰기

말로 읽은 수식을 영상에서 조판된 수식으로 보여 줍니다. [mark-vector](https://github.com/iasandcb/mark-vector)의 수식 받아쓰기와 같은 규칙입니다.

- "수식시작"이라고 말하면 수식 구간이 시작되고 "수식끝"에서 끝납니다. 그 사이의 말은 단어가 끝날 때마다 AsciiMath로 바뀌고, 지금까지의 수식이 조판되어 화면에 나타납니다. 수식은 가운데 정렬하며, 화면 폭이나 한 페이지보다 크면 줄여서 그립니다.
- 규칙은 mark-vector의 **공용 수식 말**입니다. 실행할 때마다 mark-vector(`https://markvector.fly.dev/api/public/spoken-math`, 로그인 불필요)에서 최신 규칙을 받아 `files/spoken-math.csv`에 저장하고 그것을 씁니다. 그래서 mark-vector에서 규칙을 고친 뒤 scripter를 다시 실행하기만 하면 됩니다. 받지 못하면(오프라인 등) 마지막으로 저장된 파일을 쓰고, 그것도 없으면 이전처럼 글자만 그립니다.
- 다른 규칙 파일을 쓰려면 `--spoken-math 경로`(서버에서 받지 않음), 받을 주소를 바꾸려면 `--spoken-math-url 주소`, 받지 않고 저장된 파일만 쓰려면 `--spoken-math-url ''`.
- 예: "넓이는 수식 시작 인테그랄 영에서 일 까지 엑스 승 이 디엑스 는 삼 분의 일 수식끝 입니다" → ∫₀¹ x² dx = 1/3
- `files/<이름>.txt`에는 수식 구간이 `$$ … $$` 문단으로 들어갑니다. `.words.json`은 인식 결과 그대로라서, 규칙을 고친 뒤 `--transcript`로 다시 렌더링할 수 있습니다.

수식 기능에는 Node.js가 필요합니다(`math.mjs`). 말 → AsciiMath 변환은 mark-vector와 같은 [asciimath-markdown](https://github.com/iasandcb/asciimath-markdown)의 `spoken-math`를 그대로 쓰므로, 변환 규칙의 처리 방식이 바뀌면 그 패키지 버전만 올리면 됩니다(`npm update asciimath-markdown`). 그림도 mark-vector와 같은 LaTeX(asciimath-markdown의 `asciiMathBlockToTex`) → MathJax(SVG) → resvg(PNG)로 만들어, 정적분 대괄호 높이 같은 조판 규칙이 두 앱에서 같습니다.

```sh
brew install node
npm install   # scripter 폴더에서 한 번
uv run scripter.py   # 규칙은 mark-vector에서 받아 옴
```

규칙에 없는 한글은 수식 글꼴에 한글이 없어 수식 안에서 보이지 않습니다. 자주 쓰는 말은 규칙에 추가하세요. 분수("삼 분의 일")처럼 한국어와 AsciiMath의 순서가 다른 말은 규칙의 `{1}`·`{2}`로 처리합니다(asciimath-markdown README 참고).

## 유튜브 업로드 자료 생성

입력 음성을 `files`에 넣고 실행하세요. OpenAI API 키는 프로젝트 루트(`scripter.py` 옆)의 `.env` 또는 환경 변수에 설정하며 API 사용 요금이 발생합니다. 실행 시 `.env`를 자동으로 읽습니다. 기존 환경 변수는 `.env`보다 우선합니다.

`.env.example`을 `.env`로 복사하고 키를 입력하세요. `.env`는 Git에서 제외됩니다.

```dotenv
OPENAI_API_KEY=your-api-key
```

```sh
uv run scripter.py --youtube
# 입력, 출력, 전사 구간 지정도 함께 사용 가능
uv run scripter.py -i files/20261007.m4a --duration 02:00 --youtube
```

기본적으로 제목·설명은 `gpt-6-luna`, 썸네일은 `gpt-image-2.6-flare`로 생성합니다. `--youtube-model`, `--youtube-image-model`로 각각 변경할 수 있습니다. 이미지 모델은 GPT Image API의 `1536x1024` PNG 생성을 지원해야 합니다.

썸네일에 사람이 들어가면 그 사람은 기본적으로 **단정한 진행자 스타일의 20대 중반 한국 여성**입니다. 영상마다 같은 설명(어깨까지 오는 검은 생머리, 밝은 단색 블라우스, 자연스러운 표정, 단정한 상반신)을 붙여 같은 사람처럼 보이게 합니다. 선정적 표현, 실존 인물, 유명인 닮은꼴은 넣지 않습니다. 장면과 짧고 큰 제목 문구는 지금까지처럼 전사 주제에 맞습니다. 사람이 필요 없는 구도면 인물을 추가하지 않습니다. 바꾸려면 `--thumbnail-person '설명'` 또는 환경 변수 `SCRIPTER_THUMBNAIL_PERSON`입니다. 빈 문자열이면 인물 제약을 끕니다. 워커는 정한 값을 `--thumbnail-person`으로 넘깁니다.

예를 들어 입력이 `files/20261007.m4a`이면 다음 결과가 저장됩니다.

- `files/20261007.mp4`, `.txt`, `.words.json`: 영상과 전사문.
- `files/20261007.youtube.txt`: 복사해서 업로드할 제목과 설명.
- `files/20261007.youtube.json`: 제목, 설명, 썸네일 생성 지시.
- `files/20261007.thumbnail-prompt.txt`: 썸네일 생성 지시.
- `files/20261007.thumbnail.png`: 1280×720 썸네일. 생성 이미지를 중앙 기준 16:9로 잘라 저장합니다.

설명 끝에는 유튜브 **챕터**(주요 지점으로 바로 가는 시각 목록)가 붙습니다. 전사문을 문장마다 실제 시각을 붙여 보내고(`[02:15] …`), 모델이 고른 **본론의 주장·정의·숫자**를 코드에서 유튜브 규칙(첫 시각 `00:00`, 오름차순, 구간 10초 이상, 3개 이상, 최대 12개)대로 검사해 통과한 것만 넣습니다. 날씨, 장비, 녹음 파이프라인처럼 본론에서 벗어난 구간은 앞뒤 챕터에 넣습니다. 본론만으로 3개가 안 되면 그 구간은 `곁가지`라는 중립 제목만 남깁니다. 이 선택이 비거나 요청이 실패하면 이전처럼 주제 전환 지점으로 한 번 더 고르고, 그것도 안 되면 챕터 없이 저장합니다. 영상 작업은 챕터 때문에 실패하지 않습니다. 이전 방식만 쓰려면 `--classic-chapters` 또는 `SCRIPTER_CONTENT_CHAPTERS=0`.

시각은 자르기 전 클립 시각으로 고른 뒤, 타이트닝이 적용된 실행이면 `tighten.remap_time`으로 **최종 영상** 시각에 맞춥니다. `--start`로 구간을 지정해도 0초부터이고, `--resume --youtube`에서는 고친 `.txt` 기준입니다. 챕터는 `.youtube.json`의 `chapters`에도 저장됩니다. 3개가 안 되면 챕터 없이 저장합니다.

챕터만 다시 만들려면 `--chapters`를 쓰세요. 출력 경로의 `.words.json`(시각)과 `.txt`(내용, 고쳐도 됨)로 챕터만 새로 받아 `.youtube.txt` 설명 끝과 `.youtube.json`의 `chapters`를 바꿉니다. 제목·설명 본문·썸네일·영상은 그대로이고 텍스트 API 요금만 발생합니다. `--youtube`로 만든 `.youtube.json`이 있어야 하며, 내용 기준과 이전 방식 모두 유효한 챕터를 만들지 못하면 기존 파일을 바꾸지 않습니다.

```sh
uv run scripter.py --chapters
```

썸네일이 마음에 들지 않으면 `.thumbnail-prompt.txt`를 고친 뒤 `--thumbnail`로 썸네일만 다시 만드세요. 그 파일이 없으면 `.youtube.json`의 `thumbnail_prompt`를 씁니다. 음성 인식, 영상, 제목·설명은 다시 만들지 않습니다. 장면과 제목 문구는 그대로 두고, `등장 인물:` 줄만 현재 `--thumbnail-person`으로 바꿉니다. 고친 지시는 `.youtube.json`의 `thumbnail_prompt`와 `.thumbnail-prompt.txt`에 반영됩니다. 이미지 API 요금만 발생하고 `.thumbnail.png`는 덮어씁니다. `.mp4`가 없어도 `-o`가 가리키는 줄기 이름만 있으면 됩니다.

```sh
uv run scripter.py --thumbnail
uv run scripter.py -i files/20261007.m4a --thumbnail --youtube-image-model gpt-image-2.6-flare
```

이미 올라간 영상의 썸네일만 다시 만들어 바꾸려면 `--set-uploaded-thumbnail`을 붙입니다. 영상을 다시 렌더하지 않고, `videos.insert`로 다시 올리지도 않습니다. 유튜브에는 `thumbnails.set`만 호출합니다. 영상 id는 같은 줄기의 `.youtube-upload.json`에 있는 `youtube_video_id`입니다. 워커가 남긴 폴더(`video.txt`, `video.words.json`, `video.youtube.json`, `video.youtube-upload.json`)에서는 다음 명령입니다. `<작업 id>`는 `files/worker/` 아래 폴더 이름입니다. `.mp4`가 없어도 됩니다.

```sh
uv run scripter.py -o files/worker/<작업 id>/video.mp4 --thumbnail --set-uploaded-thumbnail
```

장면 문장에 다른 사람이 적혀 있으면 그 문장을 지운 뒤 같은 명령을 다시 실행하세요. `등장 인물:` 줄이 그 묘사보다 우선하라고 적지만, 문장에 남은 다른 인물은 이미지 모델이 헷갈릴 수 있습니다. 채널 인증이 없어 `thumbnails.set`이 거절되면 이전 썸네일과 영상은 그대로 두고 명령은 실패합니다. 토큰은 미리 `uv run scripter.py --youtube-auth`로 받아 둡니다.

선택한 구간의 전사문 전체에서 자료를 생성합니다. 썸네일 요청에 실패해도 영상·전사문·제목·설명은 보존합니다. 생성된 내용은 확인 후 사용하세요. 만든 영상을 올리는 방법은 아래 "유튜브에 올리기"를 보세요. `--allow-missing-thumbnail`을 붙이면 썸네일 생성만 실패해도 그대로 끝납니다(워커가 이 옵션을 켭니다).

API 구현 참고: [Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs), [Image generation API](https://developers.openai.com/api/reference/resources/images/methods/generate).

## 유튜브에 올리기

YouTube Data API v3로 영상을 올립니다. `videos.insert` 재개 업로드(resumable)와 `thumbnails.set`을 쓰고, 제목·설명·챕터는 `.youtube.json`에서 읽습니다. 언어는 한국어(`defaultLanguage`, `defaultAudioLanguage`)입니다. 아동용 아님(`selfDeclaredMadeForKids: false`)으로 선언합니다. 아동용 영상이면 이 업로드를 쓰지 마세요.

올릴 때 제목, 설명, 교정된 전사문(`.txt`)으로 카테고리 하나와 태그 몇 개를 고릅니다. 네트워크나 API 키는 쓰지 않습니다. 미적분처럼 과학·기술 내용이면 Science & Technology(`28`), 한국사 수업이면 Education(`27`), 일상 브이로그면 People & Blogs(`22`)입니다. 맞는 주제가 없으면 Education(`27`)입니다. 태그는 내용에 나온 한국어와 영어를 섞고, 하나당 30자 이하입니다. 유튜브가 세는 길이(태그 사이 쉼표, 공백이 있는 태그의 따옴표 포함)는 500자 미만입니다.

직접 적은 값이 자동 분류보다 우선합니다. 우선순위는 `--category`/`--tags`, `.youtube.json`의 `categoryId`/`tags`, 환경 변수 `YOUTUBE_CATEGORY_ID`/`YOUTUBE_TAGS`입니다. 카테고리와 태그는 따로 덮어쓸 수 있습니다. 이미 올라간 영상(`*.youtube-upload.json`에 영상 id가 있는 경우)은 다시 올리지 않고, 카테고리와 태그도 바꾸지 않습니다.

렌더할 때 교정된 단어 시각으로 한국어 `.srt`를 영상 옆에 씁니다. 한 큐는 두 줄 안쪽이고 대략 1~6초입니다. 문장이나 쉼표에서 나누고, 타이트닝으로 뺀 구간은 한 큐가 가로지르지 않습니다. 시각은 `tighten.remap_time`으로 최종 영상 기준입니다. 장표가 켜져 있어도 이 자막은 화면에 그리지 않습니다.

비공개 업로드가 성공하면 그 `.srt`를 유튜브 자막으로 올립니다. 언어는 한국어(`ko`), 트랙 이름은 `한국어`이고, 초안이 아닙니다. 로그는 `자막 업로드: N개 큐`입니다. 권한은 이미 동의에 들어 있는 `youtube.force-ssl`입니다. 새 권한을 더하지 않습니다. 같은 영상은 `.captions-sent.json`이 있으면 다시 올리지 않습니다. 실패하면 경고만 남기고 영상 업로드는 성공으로 둡니다. 끄려면 `--no-captions-upload` 또는 `SCRIPTER_CAPTIONS_UPLOAD=0`. 이미 올린 영상에 자막만 올리려면 `--captions-send`이고, 한 번 더 올리려면 `--captions-resend`를 함께 씁니다.

```sh
uv run scripter.py --upload -o files/20261007.mp4
uv run scripter.py -o files/20261007.mp4 --captions-send
uv run scripter.py -o files/20261007.mp4 --captions-send --captions-resend
uv run scripter.py --upload -o files/20261007.mp4 --no-captions-upload
```

공개 범위 기본값은 **`private`**입니다. 검증되지 않은 API 프로젝트는 비공개만 올릴 수 있습니다. 스튜디오에서 확인한 뒤 직접 공개하세요. `--upload`만 `--privacy unlisted` 또는 `public`을 받을 수 있고, 워커는 `private`만 허용합니다.

이미 렌더한 영상을 올리려면 `.mp4`, `.youtube.json`이 있어야 합니다. `.thumbnail.png`가 있으면 함께 올립니다. 채널이 인증되지 않아 썸네일이 거절되어도 영상 업로드는 성공으로 둡니다.

```sh
uv run scripter.py --upload -o files/20261007.mp4
uv run scripter.py --upload -o files/20261007.mp4 --privacy private
uv run scripter.py --upload -o files/20261007.mp4 --category 28 --tags "수학,적분,calculus"
```

### 한 번만 하는 설정

1. [Google Cloud 콘솔](https://console.cloud.google.com/)에서 프로젝트를 만듭니다.
2. API 및 서비스 → 라이브러리에서 **YouTube Data API v3**를 사용으로 바꿉니다.
3. OAuth 동의 화면을 외부(External)로 만듭니다. 앱 이름, 사용자 지원 이메일, 개발자 연락처를 채웁니다. 범위에 `https://www.googleapis.com/auth/youtube.upload`, `https://www.googleapis.com/auth/youtube.force-ssl`, 그리고 내용 밀도 리포트를 메일로 보낼 때 쓰는 `https://www.googleapis.com/auth/gmail.send`를 넣습니다. API 라이브러리에서 **Gmail API**도 사용으로 바꿉니다. 게시 전 테스트 모드에서는 **테스트 사용자**에 채널의 Google 계정을 추가해야 그 계정으로 동의할 수 있습니다.
4. 사용자 인증 정보 → OAuth 클라이언트 ID → 애플리케이션 유형 **데스크톱 앱**. JSON을 받아 저장소 루트의 `client_secret.json`으로 둡니다(이름은 `client_secret`으로 시작하고 `.json`으로 끝나면 됩니다). 이 파일은 Git에 올라가지 않습니다.
5. `.env.example`을 `.env`로 복사하고 `OPENAI_API_KEY`를 넣습니다. 워커를 쓸 때는 mark-vector README의 "YouTube 영상 작업 큐"에서 발급한 토큰을 `WORKER_TOKEN`에 넣습니다. 요청 헤더는 `Authorization: Bearer <토큰>`입니다.
6. 터미널에서 한 번 동의합니다. 브라우저가 열리고, 갱신 토큰은 `.youtube-token.json`에 저장됩니다(권한 `600`, Git 제외).

```sh
cp .env.example .env
uv run scripter.py --youtube-auth
```

동의 화면이 안 열리면 터미널에 출력된 주소를 브라우저에 붙여 넣으세요. 토큰을 버리거나 범위를 바꾸면 `.youtube-token.json`을 지우고 `--youtube-auth`를 다시 실행합니다. `gmail.send`를 나중에 넣은 경우에도 같습니다. 예전에 받아 둔 갱신 토큰에는 그 범위가 없고, 갱신만으로는 범위가 늘지 않습니다. 동의 화면에 Gmail 보내기가 보인 뒤 한 번 더 `--youtube-auth`를 실행하면 토큰 파일이 새 범위로 덮어써집니다. LaunchAgent는 브라우저를 띄우지 않으므로, 워커를 등록하기 **전에** 이 단계를 끝내야 합니다.

기본 할당량은 하루 10,000 유닛이고 `videos.insert`는 1,600 유닛입니다. 기본 할당량으로는 하루에 영상을 여섯 개 남짓 올릴 수 있습니다.

## 내용 밀도 리포트

공개 전에, 교정된 전사가 주장으로 차 있는지 짧게 봅니다. 영상 길이가 한 시간 안팎이어도 2분 안에 읽을 수 있게, 한국어로 다음을 적습니다.

- 핵심 주장 1~3개
- 그 주장이 처음 나오는 시각
- 구간 타임라인. 시각은 `mm:ss`이고, 각 구간은 핵심 / 뒷받침 / 군더더기입니다. 군더더기는 빗나감, 반복, 워밍업, 늘어지는 마무리 중 하나로 이유와 함께 적습니다.
- 군더더기 비율과, 그 구간을 뺐을 때의 길이
- 웃음·콧방귀 횟수와 머뭇거림(어, 음, 아, 그러니까, 아무튼처럼 내용이 없는 말) 비율
- 잘라낼 시각과, 주제를 바로 말하는 첫 문장 후보

주장과 구간은 OpenAI로 고릅니다. 모델은 `--density-model`(기본 `gpt-6-luna`, `--youtube-model`과 같은 기본값)입니다. 전사가 길면 약 9,000자씩 나눠 요청하고, 마지막에 구간 요약만 한 번 더 보내 주장과 제안을 모읍니다. 짧은 전사는 한 번만 부릅니다. 연결이 실패하면 그 요청만 몇 번 다시 하고, 인증 오류(HTTP 401·403)면 다시 하지 않습니다. 그래도 실패하면 웃음·머뭇거림만 적고, 영상 업로드는 그대로 진행합니다. 리포트가 실패해도 작업은 실패하지 않습니다.

결과 파일은 영상 옆에 붙습니다.

- `files/<이름>.density.md`: 읽을 리포트
- `files/<이름>.density.json`: 같은 내용의 구조

```sh
# 인식·교정·영상과 함께
uv run scripter.py -i files/talk.m4a --correct --youtube --density

# 이미 만든 .words.json 과 .txt 로 리포트만 다시
uv run scripter.py -o files/talk.mp4 --density-only

# 시각이 적힌 자막 텍스트로
uv run scripter.py -o files/talk.mp4 --density-only --density-captions path/to/captions.txt
```

분석은 교정된 전사 전체입니다. 타이트닝이 실제로 적용된 영상(`.tighten.json`의 `applied`)이면 구간과 자를 시각은 그 최종 영상 시간으로 옮깁니다. 웃음·머뭇거림 횟수는 원본 전사 기준이라, 이미 빠진 추임새도 횟수에 남습니다. 타이트닝을 끄거나 미리보기만 한 경우에는 시각이 원본 녹음 기준이라고 적습니다.

`--density-only`는 영상을 다시 만들지 않고 mark-vector에도 접속하지 않습니다. `.words.json`은 원본 녹음 시각이고, 같은 출력의 `.tighten.json`이 적용된 기록이면 리포트 시각만 최종 영상으로 옮깁니다.

### 비공개 업로드 뒤에 메일로 보내기

워커가 영상을 비공개로 올린 뒤, 리포트와 영상 주소를 메일로 보냅니다. 공개·일부 공개 업로드에는 보내지 않습니다. 받는 주소는 `--density-to` 또는 환경 변수 `DENSITY_REPORT_TO`입니다. 주소는 코드에 적지 않습니다.

```dotenv
DENSITY_REPORT=1
DENSITY_REPORT_TO=you@example.com
```

워커는 `DENSITY_REPORT`가 `1`, `true`, `yes`, `on`일 때 리포트를 만들고 메일을 보냅니다. `--density`로 켜고 `--no-density`로 끕니다. `--no-density`가 환경 변수보다 우선합니다. CLI로 직접 만들 때는 `--density`를 붙입니다. 환경 변수만으로는 CLI 한 번 실행이 켜지지 않습니다.

```sh
uv run scripter.py --worker
# 또는 한 번만
uv run scripter.py --worker --once --density
```

메일은 영상 id와 받는 주소의 쌍으로 한 번만 보냅니다. 기록은 영상 옆 `.density-sent.json`입니다. 워커가 업로드 뒤에 재시작해도 같은 메일을 다시 보내지 않습니다. 토큰에 `gmail.send`가 없거나 전송이 실패하면 그 사실을 로그에 남기고, 업로드와 완료 보고는 계속합니다.

이미 만든 리포트를 다시 보내거나, 리포트를 다시 쓴 뒤 보내려면:

```sh
uv run scripter.py -o files/talk.mp4 --density-send
uv run scripter.py -o files/talk.mp4 --density-only --density-send
uv run scripter.py -o files/talk.mp4 --density-send --density-resend
uv run scripter.py --upload -o files/talk.mp4 --density-send
```

`--density-send`만 쓰면 저장된 리포트를 보냅니다. 이미 보낸 영상이면 건너뜁니다. `--density-resend`는 그 기록을 무시하고 한 번 더 보냅니다. `--upload --density`는 리포트 파일이 없을 때만 새로 만들고, 비공개 업로드가 성공한 뒤에 보냅니다. `--density-only`는 항상 다시 만듭니다.

Gmail로 보내려면 위에서 적은 대로 Gmail API와 `gmail.send` 범위가 필요합니다. 유튜브만 동의했던 토큰이면 `uv run scripter.py --youtube-auth`를 한 번 더 실행하세요.

## 유튜브 오디오를 마크벡터에 넣기

`youtube_ingest.py`는 유튜브 주소의 음성만 받아 mark-vector에 넣습니다. 영상을 만들거나 요약하지 않습니다. yt-dlp로 m4a 원본 스트림만 받습니다. `-x`로 뽑거나 다시 인코딩하지 않습니다.

토큰은 `~/.config/markvector/ingest_token`에 한 줄로 둡니다. 스크립트는 실행할 때 그 파일을 읽고, 토큰을 출력하거나 로그에 남기거나 저장소에 넣지 않습니다.

```sh
mkdir -p ~/.config/markvector
touch ~/.config/markvector/ingest_token
chmod 600 ~/.config/markvector/ingest_token
# 파일에는 토큰 한 줄만 적습니다. 저장소나 셸 기록에 넣지 마세요.
uv run youtube_ingest.py 'https://www.youtube.com/watch?v=...'
```

받은 m4a는 `files/`에 영상 제목으로 남습니다. 다른 폴더는 `--output-dir`. 제목에 쉼표나 따옴표가 있어도 그 이름 그대로 올립니다. 끝나면 응답의 project id와 conversation id를 출력합니다.

업로드는 `POST https://markvector.fly.dev/api/ingest/audio` 입니다. multipart 필드 이름은 `file`이고, 폼 필드 `enqueue=false`를 함께 보냅니다. 헤더는 `Authorization: Bearer <토큰>`입니다. `enqueue=false`라서 워커 큐에는 들어가지 않습니다. 주소를 바꾸려면 `--base-url`, 토큰 파일을 바꾸려면 `--token-file`.

이 컴퓨터가 YouTube 봇 확인에 막히면, yt-dlp가 설치된 다른 맥에서 받을 수 있습니다. 그 맥에는 ffmpeg가 없어도 됩니다(Homebrew의 yt-dlp만 있으면 됩니다). 파일을 가져온 뒤 ffmpeg가 있는 이쪽에서 `ffmpeg -c copy`로 리먹스합니다.

```sh
uv run youtube_ingest.py 'https://www.youtube.com/watch?v=...' --via-ssh user@macbook
```

`user@macbook`은 `~/.ssh/config`의 호스트여도 됩니다. 원격 명령의 PATH에는 `/opt/homebrew/bin`과 `/usr/local/bin`을 붙입니다. 포트가 필요하면 그 설정에 적으세요.

yt-dlp가 없으면 `brew install yt-dlp`. `--via-ssh`를 쓸 때만 이쪽에 ffmpeg가 필요합니다(`brew install ffmpeg`). m4a 스트림이 없는 영상은 받지 않습니다.

## 마크벡터 작업 큐

mark-vector는 맥을 호출하지 않습니다. 이 맥이 `https://markvector.fly.dev`의 큐를 가져갑니다(다른 주소는 `WORKER_BASE_URL`). 인증은 `WORKER_TOKEN`입니다.

워커는 작업을 하나 빌려(`lease`, 기본 1시간) 음성을 받고, 용어집과 `--correct`, 영상, `--youtube` 자료(제목·설명·챕터·썸네일)를 만든 뒤 비공개로 올립니다. 썸네일 인물은 `--thumbnail-person`으로 넘깁니다. 기본은 단정한 젊은 한국 여성 진행자이고, `.env`의 `SCRIPTER_THUMBNAIL_PERSON`으로 바꿉니다. 장표, 핵심 문장, 본론 기준 챕터는 기본으로 만듭니다. 장표를 끄고 화면에 자막을 구우려면 `--no-slides` 또는 `SCRIPTER_SLIDES=0`. 한국어 SRT를 유튜브에 올리지 않으려면 `--no-captions-upload` 또는 `SCRIPTER_CAPTIONS_UPLOAD=0`. 워커 로그에는 `자막 업로드: N개 큐`가 남습니다. 핵심 문장만 끄려면 `--no-highlights`, `SCRIPTER_HIGHLIGHTS=0`. 챕터만 이전 방식으로 하려면 `--classic-chapters` 또는 `SCRIPTER_CONTENT_CHAPTERS=0`. 어느 쪽이 실패해도 영상은 계속 만듭니다. 장표가 실패하면 자막으로 만듭니다. 워커 로그에는 `장표: N장`이 남습니다. 긴 쉼·추임새·웃음은 기본으로 뺍니다. 빼지 않으려면 `.env`에 `SCRIPTER_TIGHTEN=0`을 넣거나 `--no-tighten`을 붙입니다. 기준은 위 "쉼·추임새·웃음 자르기"와 같고, 워커 로그에는 `타이트닝: N곳, T초 제거` 한 줄만 남습니다. `DENSITY_REPORT=1`(또는 `--density`)이면 교정된 전사로 내용 밀도 리포트를 만들고, 비공개 업로드가 끝난 뒤 `DENSITY_REPORT_TO`로 그 리포트와 영상 주소를 메일로 보냅니다. 리포트의 자를 시각은 타이트닝이 적용된 최종 영상 기준입니다. 리포트나 메일이 실패해도 업로드와 완료 보고는 계속됩니다. 카테고리와 태그는 그때의 제목·설명·교정된 전사문으로 채웁니다. 끝난 뒤 영상 id, 주소, 교정된 전사문(`.txt`)을 큐에 보고합니다. 오래 걸리는 렌더 중에는 약 2분마다 진행을 보내 임대를 갱신합니다. Apple Silicon에서는 평소와 같이 mlx `large-v3`를 씁니다. `.env`의 `SCRIPTER_ENGINE=cohere`를 넣기 전에는 워커 기본 엔진이 바뀌지 않습니다.

대기 중에는 잠자기 방지(caffeinate)를 켜지 않습니다. 작업을 처리하는 동안에만 `caffeinate -i`로 유휴 잠자기를 막습니다. 뚜껑을 닫으면 맥은 그래도 잠듭니다. 잠든 동안에는 큐를 보지 않고, 작업 중이었다면 임대가 끝나 작업이 큐로 돌아갑니다. 깨어난 뒤 같은 작업을 다시 받으면, 이미 올린 영상은 다시 올리지 않고 완료 보고만 재시도합니다. 이 기록은 이 맥의 `files/worker/<작업 id>/state.json`과 `video.youtube-upload.json`에 있습니다. 완료되기 전에 지우면 같은 영상이 한 번 더 올라갈 수 있습니다.

```sh
# 큐가 비어 있으면 바로 종료, 있으면 하나만 처리
uv run scripter.py --worker --once
# 로그인 세션에서 계속 폴링 (기본 60초)
uv run scripter.py --worker
```

### 로그인할 때 시작 (launchd)

Docker는 쓰지 않습니다. `macos/com.scripter.worker.plist`가 틀이고, 설치 스크립트가 `uv`와 저장소 절대 경로를 넣어 `~/Library/LaunchAgents/com.scripter.worker.plist`에 복사한 뒤 `launchctl bootstrap` 합니다. 로그인하면 워커가 뜨고, 프로세스가 죽으면 30초 뒤 다시 뜹니다. 표준 출력과 오류는 `~/Library/Logs/scripter-worker.log`에 붙습니다. 토큰은 plist에 넣지 않고, 워커가 저장소의 `.env`를 읽습니다.

```sh
chmod +x macos/install-worker.sh
./macos/install-worker.sh
tail -f ~/Library/Logs/scripter-worker.log
# 설정을 고친 뒤 다시 띄우기
launchctl kickstart -k "gui/$(id -u)/com.scripter.worker"
./macos/install-worker.sh --uninstall
```

로그아웃하면 LaunchAgent도 멈춥니다. 긴 작업을 넘기려면 로그인된 채로 두세요. `ffmpeg`, `ffprobe`, (수식을 조판하려면) `node`와 `npm install`이 설치 스크립트가 넣는 `PATH`에서 보여야 합니다. Homebrew 경로(`/opt/homebrew/bin`)는 plist에 포함됩니다.

### 문제 해결

- **401 Not authenticated**: `.env`의 `WORKER_TOKEN`이 비었거나 거절되었습니다. 고친 뒤에는 `launchctl kickstart -k`로 프로세스를 다시 띄우세요. 환경 변수로 둔 값이 `.env`보다 우선합니다.
- **작업을 받지 않고 인증 로그만 나옴**: `--youtube-auth`를 하지 않았거나 `client_secret.json`이 없습니다.
- **`invalid_grant`**: 갱신 토큰이 취소되었습니다. `.youtube-token.json`을 지우고 `--youtube-auth`를 다시 실행하세요.
- **밀도 리포트 메일이 안 감**: `DENSITY_REPORT`와 `DENSITY_REPORT_TO`를 확인하세요. 로그에 Gmail 권한이 없다고 하면 Gmail API를 켜고 `--youtube-auth`를 다시 실행합니다. 리포트 파일은 작업 폴더의 `video.density.md`에 남아 있습니다. 권한을 고친 뒤 `uv run scripter.py -o files/worker/<작업 id>/video.mp4 --density-send`로 보낼 수 있습니다.
- **업로드 HTTP 403, `accessNotConfigured`**: YouTube Data API v3가 그 프로젝트에서 꺼져 있습니다.
- **업로드 HTTP 403, 할당량 또는 공개 영상**: 비공개가 아니거나 하루 할당량을 넘겼습니다. 워커는 비공개만 올립니다.
- **썸네일 HTTP 403**: 채널 전화 인증이 없을 때 흔합니다. 영상은 비공개로 올라가 있고 작업은 완료로 보고됩니다. 스튜디오에서 썸네일을 나중에 넣을 수 있습니다. 인증 뒤에는 `uv run scripter.py -o files/worker/<작업 id>/video.mp4 --thumbnail --set-uploaded-thumbnail`로 그 영상의 썸네일만 다시 올릴 수 있습니다. 영상 파일은 다시 만들지 않습니다.
- **임대가 끝났습니다**: 잠자기, 뚜껑을 닫음, 또는 진행 보고가 한 시간 넘게 실패한 경우입니다. 작업은 다시 큐에 들어갑니다. 같은 작업 id로 다시 오면 받아 둔 음성과, 끝나 있던 영상 생성, 이미 올린 영상 id를 재사용합니다.
- **완료 보고만 실패**: 영상 id는 `state.json`에 있습니다. 워커는 업로드를 반복하지 않고 완료 보고만 다시 합니다. 같은 오류가 여덟 번 쌓이면 `complete_blocked`로 멈추고 로그에 영상 주소를 남깁니다.
- **수식이 글자로 남음**: `brew install node` 후 저장소에서 `npm install`.
- **워커가 조용함**: `launchctl print "gui/$(id -u)/com.scripter.worker"`와 로그 파일을 확인하세요. 맥이 잠들어 있으면 큐를 보지 않습니다.

## 개발 및 검증

```sh
uv run python -m unittest
```
