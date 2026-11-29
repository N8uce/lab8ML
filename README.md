# Практика 8, вариант 8: чрезмерная уверенность языковых моделей

Файлы:
- `data/questions.jsonl` — 136 вопросов с эталонами (`make_questions.py` пересоздаёт файл).
- `llmconf.py` — проверка ответов, меры уверенности, бэкенды Ollama и HF, конвейер генерации.
- `run_ollama.py` — генерация локальными моделями Ollama.
- `lab8_overconfidence.ipynb` — анализ и защиты (запускается в Google Colab).

## Порядок работы

1. На своём компьютере (Ollama запущен):

       python run_ollama.py --model qwen3.5:latest --check
       python run_ollama.py --model qwen3.5:latest --limit 5      # проба
       python run_ollama.py --model qwen3.5:latest --out data/generations_qwen3.5.jsonl
       python run_ollama.py --model gemma4:26b --out data/generations_gemma4-26b.jsonl

   На вопрос уходит 10 обращений к модели. Скрипт можно прервать и запустить снова: готовое пропускается.
2. Положить `data/generations_*.jsonl` в репозиторий.
3. В `lab8_overconfidence.ipynb` указать `REPO_URL` и запустить все ячейки в Colab. Ячейка 2 сама сгенерирует ответы `tiny-gpt2` и `Qwen2.5-0.5B-Instruct`.
