"""Генерация ответов локальной моделью Ollama для практики 8 (вариант 8).

Примеры (Windows, cmd; Ollama должен быть запущен):
  python run_ollama.py --model qwen3.5:latest --check
  python run_ollama.py --model qwen3.5:latest --out data/generations_qwen3.5.jsonl
  python run_ollama.py --model gemma4:26b     --out data/generations_gemma4-26b.jsonl
Можно прерывать (Ctrl+C) и запускать снова: готовые вопросы пропускаются.
"""
import argparse
import json
import sys

import llmconf as L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--questions", default="data/questions.jsonl")
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None, help="сколько вопросов обработать (для пробы)")
    ap.add_argument("--check", action="store_true", help="один тестовый вызов и вывод сырого ответа API")
    a = ap.parse_args()

    be = L.OllamaBackend(a.model, host=a.host)
    if a.check:
        text, lps = be.chat("Ответь максимально кратко. Какой город является столицей Франции?",
                            0.0, 0, 16, True)
        print("текст:", repr(text))
        print("logprobs:", "НЕТ (проверьте версию Ollama)" if lps is None else f"{len(lps)} токенов, первые: {lps[:5]}")
        print("ключи ответа API:", list(be.last_raw.keys()))
        print(json.dumps(be.last_raw, ensure_ascii=False)[:1200])
        return 0 if lps else 1

    tag = a.model.replace(":", "-").replace("/", "-")
    out = a.out or f"data/generations_{tag}.jsonl"
    # в таблицах модель называется по имени файла/аргумента
    name = out.split("generations_")[-1].rsplit(".", 1)[0]
    Q = L.load_questions(a.questions)
    L.run_pipeline(be, name, Q, out, n_samples=a.samples, limit=a.limit)
    print("готово:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
