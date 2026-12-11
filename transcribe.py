"""音声を文字起こしして [{start, end, text}] のJSONにする(conda環境 asr で実行).

本文は標準出力に出さない.
"""

import json
import sys
from pathlib import Path

import mlx_whisper

MODEL = "mlx-community/whisper-large-v3-turbo"


def main() -> None:
    audio, output = sys.argv[1], Path(sys.argv[2])
    result = mlx_whisper.transcribe(
        audio,
        path_or_hf_repo=MODEL,
        language="ja",
        condition_on_previous_text=False,  # 同じ文が繰り返される誤認識を抑える
        verbose=False,                     # 進捗バーだけ出す
    )
    segments = []
    for s in result["segments"]:
        text = s["text"].strip()
        silent = s["no_speech_prob"] > 0.6 and s["avg_logprob"] < -1.0
        if not text or silent or (segments and segments[-1]["text"] == text):
            continue
        segments.append({"start": s["start"], "end": s["end"], "text": text})
    output.write_text(json.dumps(segments, ensure_ascii=False, indent=1))
    print(f"  文字起こし: {len(segments)}区間")


if __name__ == "__main__":
    main()
