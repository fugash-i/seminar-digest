"""録画からスライド画像を抜き出し, OCRする.

画面が静止していて, 直近の候補と異なるコマを候補にする. 文字がほとんど無いコマ
(参加者の顔だけの画面など)と, 文面がほぼ同じコマは捨てる.
"""

import difflib
import json
import shutil
import subprocess
from pathlib import Path

import cv2
from skimage.metrics import structural_similarity as ssim

HERE = Path(__file__).resolve().parent
INTERVAL = 2.0        # サンプリング間隔(秒)
STABLE = 0.95         # 直前のコマとの類似度がこれ以上なら静止とみなす
SAME = 0.92           # 直近の候補との類似度がこれ以上なら同じ画面とみなす
MIN_CHARS = 30        # OCRの文字数がこれ未満の画面は捨てる
SAME_TEXT = 0.9       # 文面の一致率がこれ以上なら重複とみなす


def ocr_binary() -> Path:
    source = HERE / "ocr.swift"
    binary = HERE / "bin" / "ocr"
    if not binary.exists() or binary.stat().st_mtime < source.stat().st_mtime:
        binary.parent.mkdir(exist_ok=True)
        subprocess.run(["swiftc", "-O", str(source), "-o", str(binary)], check=True)
    return binary


def candidates(frames: list[Path]) -> list[tuple[float, Path]]:
    found, saved, previous = [], [], None
    for index, path in enumerate(frames):
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        height, width = image.shape
        small = cv2.resize(image, (480, max(7, round(height * 480 / width))))
        stable = (previous is not None and previous.shape == small.shape
                  and ssim(small, previous) >= STABLE)
        previous = small
        if not stable:
            continue
        if any(s.shape == small.shape and ssim(small, s) >= SAME for s in saved[-20:]):
            continue
        saved.append(small)
        found.append((index * INTERVAL, path))
    return found


def extract(video: Path, out: Path, ffmpeg: str) -> list[dict]:
    """スライドを out/slides に保存し, [{time, file, text}] を返す."""
    frames_dir, slides_dir = out / "frames", out / "slides"
    for directory in (frames_dir, slides_dir):
        shutil.rmtree(directory, ignore_errors=True)
        directory.mkdir(parents=True)
    subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(video), "-vf", f"fps=1/{INTERVAL}",
         "-q:v", "3", str(frames_dir / "f_%06d.jpg")],
        check=True,
    )
    found = candidates(sorted(frames_dir.glob("f_*.jpg")))
    print(f"  画面の候補: {len(found)}枚", flush=True)

    texts: dict[str, str] = {}
    binary = ocr_binary()
    for start in range(0, len(found), 50):
        batch = [str(path) for _, path in found[start:start + 50]]
        done = subprocess.run([str(binary), *batch], check=True, capture_output=True)
        texts.update(json.loads(done.stdout))

    kept: list[dict] = []
    for time, path in found:
        text = texts.get(str(path), "")
        if len("".join(text.split())) < MIN_CHARS:
            continue
        duplicate = next(
            (k for k in kept
             if difflib.SequenceMatcher(None, k["text"], text, autojunk=False).ratio() >= SAME_TEXT),
            None,
        )
        if duplicate:
            # アニメーションで文字が増えた場合は, 情報の多い方を残す
            if len(text) > len(duplicate["text"]):
                shutil.copy(path, slides_dir / duplicate["file"])
                duplicate["text"] = text
            continue
        name = f"slide_{len(kept) + 1:03d}.jpg"
        shutil.copy(path, slides_dir / name)
        kept.append({"time": time, "file": name, "text": text})
    shutil.rmtree(frames_dir)
    print(f"  保存したスライド: {len(kept)}枚", flush=True)
    return kept
