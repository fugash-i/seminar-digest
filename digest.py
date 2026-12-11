#!/opt/anaconda3/bin/python3
"""オンライン説明会の録画ファイルから, 文字起こし・スライド・要約を端末内だけで作る.

使い方: digest.py 名前 録画1 [録画2 ...] [--memo メモ.md]
使い方の詳細は Obsidian の 個人開発/manuals/seminar-digest.md を参照.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import slides

HERE = Path(__file__).resolve().parent
FFMPEG = "/opt/homebrew/bin/ffmpeg"
ASR_PYTHON = "/opt/anaconda3/envs/asr/bin/python"
LLM_PYTHON = "/opt/anaconda3/envs/my-academic-writing/bin/python"
OUTPUT_ROOT = Path.home() / "Desktop" / "temporary" / "seminar-digest"

# モデルは取得済みのものだけを使い, 通信させない
ENV = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
       "PATH": f"/opt/homebrew/bin:{os.environ.get('PATH', '')}"}


def clock(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def audio_streams(video: Path) -> int:
    done = subprocess.run([FFMPEG, "-hide_banner", "-i", str(video)], capture_output=True, text=True)
    return len(re.findall(r"Stream #\d+:\d+.*Audio:", done.stderr))


def to_wav(video: Path, wav: Path) -> None:
    count = audio_streams(video)
    if count == 0:
        print("  警告: 音声トラックがありません. スライドだけを処理します.")
        return
    command = [FFMPEG, "-v", "error", "-y", "-i", str(video), "-vn"]
    if count > 1:  # システム音声とマイクが別トラックの録画は混ぜる
        inputs = "".join(f"[0:a:{i}]" for i in range(count))
        command += ["-filter_complex", f"{inputs}amix=inputs={count}:normalize=0[a]", "-map", "[a]"]
    subprocess.run(command + ["-ac", "1", "-ar", "16000", str(wav)], check=True)
    done = subprocess.run([FFMPEG, "-hide_banner", "-i", str(wav), "-af", "volumedetect",
                           "-f", "null", "-"], capture_output=True, text=True)
    level = re.search(r"max_volume: (-?[\d.]+) dB", done.stderr)
    if level and float(level.group(1)) < -50:
        print("  警告: 音声がほぼ無音です. 録画に相手の声が入っているか確認してください.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name", help="出力フォルダ名")
    parser.add_argument("videos", nargs="+", type=Path, help="録画ファイル(順番どおり)")
    parser.add_argument("--memo", type=Path, help="自分のメモ(md)も要約の材料にする")
    parser.add_argument("--prepare-only", action="store_true",
                        help="音声の取り出しとスライド抽出まで(モデルは動かさない)")
    parser.add_argument("--out", type=Path, help="出力先(既定: ~/Desktop/temporary/seminar-digest/名前)")
    args = parser.parse_args()

    for path in [*args.videos, *([args.memo] if args.memo else [])]:
        if not path.is_file():
            sys.exit(f"ファイルがありません: {path}")
    out = args.out or OUTPUT_ROOT / args.name
    out.mkdir(parents=True, exist_ok=True)

    parts = []
    for number, video in enumerate(args.videos, 1):
        folder = out / f"part{number}"
        folder.mkdir(exist_ok=True)
        wav, slide_json, transcript = folder / "audio.wav", folder / "slides.json", folder / "transcript.json"
        # 録画ファイルが変わったら, 途中結果を作り直す
        stamp = f"{video.resolve()} {video.stat().st_size} {video.stat().st_mtime_ns}"
        stamp_file = folder / "source.txt"
        if not stamp_file.exists() or stamp_file.read_text() != stamp:
            for old in (wav, slide_json, transcript):
                old.unlink(missing_ok=True)
            stamp_file.write_text(stamp)

        print(f"[パート{number}] {video.name}", flush=True)
        if not slide_json.exists():
            found = slides.extract(video, folder, FFMPEG)
            slide_json.write_text(json.dumps(found, ensure_ascii=False, indent=1))
        if not wav.exists() and not transcript.exists():
            to_wav(video, wav)
        if args.prepare_only:
            continue
        if not transcript.exists():
            if wav.exists():
                subprocess.run([ASR_PYTHON, str(HERE / "transcribe.py"), str(wav), str(transcript)],
                               check=True, env=ENV)
            else:
                transcript.write_text("[]")
        parts.append({"segments": json.loads(transcript.read_text()),
                      "slides": json.loads(slide_json.read_text())})

    if args.prepare_only:
        print(f"準備まで完了: {out}")
        return

    memo = args.memo.read_text() if args.memo else ""
    (out / "input.json").write_text(json.dumps({"parts": parts, "memo": memo}, ensure_ascii=False))
    subprocess.run([LLM_PYTHON, str(HERE / "summarize.py"), str(out)], check=True, env=ENV)

    full, gallery = [f"# {args.name} 文字起こし"], []
    for number, part in enumerate(parts, 1):
        full.append(f"\n## パート{number}\n")
        full += [f"- [{clock(s['start'])}] {s['text']}" for s in part["segments"]]
        gallery += [f"### パート{number} {clock(s['time'])}\n\n![](part{number}/slides/{s['file']})\n"
                    for s in part["slides"]]
    (out / "transcript.md").write_text("\n".join(full) + "\n")
    (out / "summary.md").write_text("\n".join([
        f"# {args.name}",
        "",
        "自分専用のメモ。録画・録音・複製が禁止された回の内容を含む場合があるため、共有や転載をしない。",
        "ローカルLLMの自動生成なので、固有名詞と数値は録画かスライドで確認する。",
        "",
        "## 全体まとめ",
        "",
        (out / "overall.md").read_text(),
        "## 時間帯ごとのメモ",
        "",
        (out / "sections.md").read_text(),
        "## スライド",
        "",
        *gallery,
    ]))
    for temporary in ("input.json", "overall.md", "sections.md"):
        (out / temporary).unlink()
    for wav in out.glob("part*/audio.wav"):
        wav.unlink()
    print(f"完了: {out / 'summary.md'}")


if __name__ == "__main__":
    main()
