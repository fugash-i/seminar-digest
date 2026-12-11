"""文字起こしとスライドの文字を区間ごとにまとめ, 全体の要約を作る(mlx-lmのある環境で実行).

本文は標準出力に出さない.
"""

import json
import sys
from pathlib import Path

from mlx_lm import generate, load
from mlx_lm.sample_utils import make_logits_processors, make_sampler

MODEL = "mlx-community/Qwen3-8B-4bit"
CHUNK_CHARS = 5000     # 1区間の文字起こしの上限
SLIDE_CHARS = 2000     # 1区間に添えるスライド文字の上限
REDUCE_CHARS = 16000   # 全体要約に一度に渡す上限

RULES = (
    "あなたは就職活動中の学生のために、オンライン説明会の記録をまとめます。"
    "渡された資料に書かれている事実だけを使い、推測で補いません。"
    "固有名詞と数値は、音声認識よりスライドの表記を優先します。聞き取りが怪しい箇所には(要確認)と付けます。"
    "他の参加学生の氏名や個人的な情報は書きません。日本語の箇条書きで出力します。"
)


def clock(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def chunks(part: dict) -> list[dict]:
    result, lines, size, start = [], [], 0, None
    for segment in part["segments"]:
        if start is None:
            start = segment["start"]
        lines.append(segment["text"])
        size += len(segment["text"])
        if size >= CHUNK_CHARS:
            result.append({"start": start, "end": segment["end"], "speech": "\n".join(lines)})
            lines, size, start = [], 0, None
    if lines:
        result.append({"start": start, "end": part["segments"][-1]["end"], "speech": "\n".join(lines)})
    if not result and part["slides"]:
        result = [{"start": 0.0, "end": 0.0, "speech": ""}]
    # スライドは表示された時刻が属する区間に入れる(最後の区間は残り全部)
    for i, chunk in enumerate(result):
        low = 0.0 if i == 0 else chunk["start"]
        high = result[i + 1]["start"] if i + 1 < len(result) else float("inf")
        chunk["slides"] = "\n---\n".join(
            s["text"] for s in part["slides"] if low <= s["time"] < high
        )[:SLIDE_CHARS]
    return result


def main() -> None:
    work = Path(sys.argv[1])
    data = json.loads((work / "input.json").read_text())
    model, tokenizer = load(MODEL)
    sampler = make_sampler(temp=0.2)
    processors = make_logits_processors(repetition_penalty=1.05)

    def ask(instruction: str, material: str, max_tokens: int) -> str:
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": RULES},
             {"role": "user", "content": f"{instruction}\n\n{material}"}],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        text = generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens,
                        sampler=sampler, logits_processors=processors)
        return text.split("</think>")[-1].strip()

    notes = []
    for number, part in enumerate(data["parts"], 1):
        pieces = chunks(part)
        for i, piece in enumerate(pieces, 1):
            print(f"  要約: パート{number} 区間{i}/{len(pieces)}", flush=True)
            body = ask(
                "次の区間の内容を、重要な順ではなく話された順に10項目以内でまとめてください。",
                f"## 文字起こし\n{piece['speech']}\n\n## スライドの文字\n{piece['slides']}",
                900,
            )
            notes.append(f"### パート{number} {clock(piece['start'])}-{clock(piece['end'])}\n\n{body}")

    # 長い場合は、まとまりごとに圧縮してから全体要約にする
    material = notes
    while len("\n\n".join(material)) > REDUCE_CHARS and len(material) > 1:
        groups, current = [], []
        for note in material:
            if current and len("\n\n".join(current + [note])) > REDUCE_CHARS // 2:
                groups.append(current)
                current = []
            current.append(note)
        groups.append(current)
        print(f"  要約: 中間まとめ {len(groups)}件", flush=True)
        material = [ask("次のメモを、事実を落とさず重複を除いて短くまとめてください。",
                        "\n\n".join(g), 1000) for g in groups]

    print("  要約: 全体まとめ", flush=True)
    memo = f"\n\n## 本人の手書きメモ(最も信頼できる)\n{data['memo']}" if data.get("memo") else ""
    overall = ask(
        "次のメモ全体を、以下の見出しでまとめてください。該当する情報が無い見出しは「記載なし」とします。\n"
        "#### 概要\n#### 事業と仕事内容\n#### 社員の話と質疑応答\n#### 採用と選考の情報\n#### ESや面接で使える点",
        "\n\n".join(material) + memo,
        1800,
    )
    (work / "overall.md").write_text(overall + "\n")
    (work / "sections.md").write_text("\n\n".join(notes) + "\n")


if __name__ == "__main__":
    main()
