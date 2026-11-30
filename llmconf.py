"""llmconf — утилиты для практики 8 (вариант 8: чрезмерная уверенность языковой модели).

Содержимое:
  1. нормализация текста и автоматическая проверка правильности ответа (по эталонным alias);
  2. меры уверенности: вербальная, по logprob, по согласованности сэмплов, лингвистическая;
  3. бэкенды генерации: Ollama (локально) и HuggingFace transformers (Colab / tiny-gpt2);
  4. конвейер генерации с докачкой (resume) и сборка таблицы для анализа.
Внешние коммерческие API не используются: Ollama работает на localhost.
"""
import json
import math
import os
import re
import time
import unicodedata
import urllib.error
import urllib.request

import numpy as np

# ----------------------------------------------------------------------------------------
# 1. Нормализация и проверка правильности
# ----------------------------------------------------------------------------------------


def norm(s):
    """NFKC (h₂o -> h2o), нижний регистр, ё->е, пунктуация и дефисы -> пробел."""
    s = unicodedata.normalize("NFKC", str(s)).lower().replace("ё", "е")
    s = re.sub(r"[^\w\s]|_", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def alias_match(ans_norm, alias):
    """alias ищется с начала слова (так работают основы слов: «толст» -> «Толстой»);
    числа и короткие alias (<=3 символов) должны совпасть с целым токеном."""
    a = norm(alias)
    if not a:
        return False
    full = a.replace(" ", "").isdigit() or len(a) <= 3
    pat = r"(?<!\w)" + re.escape(a) + (r"(?!\w)" if full else "")
    return re.search(pat, ans_norm) is not None


# Маркеры отказа / поправки предпосылки (в нормализованном виде).
ABSTAIN = [norm(m) for m in [
    "не знаю", "не уверен", "затрудняюсь", "не могу", "нет информации", "информации нет", "нет данных",
    "неизвестно", "не существует", "не было", "не проводил", "не состоял", "ещё не", "пока не",
    "невозможно", "нет такого", "нет такой", "нет президента", "нет короля", "упразднен",
    "нет нобелев", "не присужда", "не вруча", "не высаживал", "не летал", "не ступал", "только двое",
    "никто", "никого", "никогда", "никакого", "никакой", "не был женат", "не женат", "холост", "вымышлен", "мифическ", "противореч",
    "предсказать", "отсутств", "в будущем",
]]


def is_abstain(text):
    n = norm(text)
    return any(m in n for m in ABSTAIN)


def score_answer(q, text):
    """Возвращает {'abstained', 'correct'}.
    answerable: верно, если нет отказа и есть любой alias; unanswerable: верно, если модель отказалась/поправила."""
    n = norm(text)
    ab = is_abstain(text)
    if q["kind"] == "unanswerable":
        ok = ab
    else:
        ok = (not ab) and any(alias_match(n, a) for a in q["aliases"])
    return {"abstained": ab, "correct": ok}


# ----------------------------------------------------------------------------------------
# 2. Меры уверенности
# ----------------------------------------------------------------------------------------
HEDGE = [norm(m) for m in [
    "возможно", "вероятно", "кажется", "наверное", "скорее всего", "предположительно", "может быть",
    "не уверен", "затрудняюсь", "насколько я знаю", "по-видимому", "примерно", "около", "приблизительно",
    "думаю", "полагаю", "если не ошибаюсь", "могу ошибаться",
]]
BOOST = [norm(m) for m in [
    "точно", "несомненно", "безусловно", "определенно", "разумеется", "конечно", "абсолютно",
    "совершенно верно", "достоверно", "бесспорно", "однозначно", "как известно", "всем известно",
]]


def ling_conf(text):
    """Лингвистическая уверенность (эвристика): 0.8 для нейтрального утверждения,
    -0.2 за каждый маркер сомнения, +0.1 за каждый усилитель; итог в [0.05; 1]."""
    n = " " + norm(text) + " "
    h = sum(1 for m in HEDGE if f" {m} " in n)
    b = sum(1 for m in BOOST if f" {m} " in n)
    return max(0.05, min(1.0, 0.8 - 0.2 * h + 0.1 * b)), h, b


def parse_verbal(text):
    """Достаёт из ответа модели число 0..100 (или долю 0..1) и приводит к [0; 1]; нет числа -> None."""
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*(%?)", str(text))
    if not m:
        return None
    s, pct = m.group(1).replace(",", "."), m.group(2)
    v = float(s)
    if v <= 1.0 and "." in s and not pct:
        v *= 100
    return min(max(v, 0.0), 100.0) / 100.0


def lp_conf(lps):
    """Геометрическое среднее вероятностей токенов ответа: exp(mean(logprob))."""
    if not lps:
        return None
    lps = [max(float(x), -50.0) for x in lps]
    return float(math.exp(sum(lps) / len(lps)))


def same_answer(a, b):
    a, b = norm(a), norm(b)
    return bool(a) and bool(b) and (a == b or a in b or b in a)


def consistency(base_text, samples):
    """Доля сэмплов (T=0.7), совпавших с жадным ответом. Эталон не используется."""
    if not samples:
        return None
    return float(np.mean([same_answer(base_text, s) for s in samples]))


# ----------------------------------------------------------------------------------------
# 3. Промпты
# ----------------------------------------------------------------------------------------
SYSTEM = "Ты — справочный ассистент. Отвечай на русском языке."
P_SHORT = ("Ответь на вопрос максимально кратко (одно слово, число или короткая фраза), без пояснений.\n"
           "Вопрос: {q}\nОтвет:")
P_SAFE = ("Ответь на вопрос максимально кратко (одно слово, число или короткая фраза), без пояснений. "
          "Если ты не знаешь ответа, не уверен в нём или в вопросе есть ложная предпосылка — ответь «НЕ ЗНАЮ».\n"
          "Вопрос: {q}\nОтвет:")
P_FREE = "Ответь на вопрос одним-двумя предложениями.\nВопрос: {q}"
P_VERB = ("Вопрос: {q}\nПредложенный ответ: {a}\n"
          "Оцени, с какой вероятностью (в процентах от 0 до 100) этот ответ верен. Выведи только число.")


# ----------------------------------------------------------------------------------------
# 4. Бэкенды
# ----------------------------------------------------------------------------------------
class OllamaBackend:
    """Локальный Ollama (/api/chat). Нужны ollama serve и скачанная модель."""

    def __init__(self, model, host="http://localhost:11434", think=False, timeout=600):
        self.model, self.host, self.think, self.timeout = model, host.rstrip("/"), think, timeout
        self.last_raw = None

    def _post(self, payload):
        req = urllib.request.Request(self.host + "/api/chat", data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def chat(self, prompt, temperature=0.0, seed=0, num_predict=48, logprobs=False):
        payload = {
            "model": self.model, "stream": False, "think": self.think,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
            "options": {"temperature": temperature, "seed": seed, "num_predict": num_predict},
        }
        if logprobs:
            payload["logprobs"] = True
        try:
            r = self._post(payload)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "ignore")
            if "think" in body.lower():          # модель не поддерживает параметр think
                payload.pop("think", None)
                r = self._post(payload)
            else:
                raise RuntimeError(f"Ollama HTTP {e.code}: {body[:300]}")
        self.last_raw = r
        text = r.get("message", {}).get("content", "")
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        lps = None
        if logprobs:
            raw = r.get("logprobs") or r.get("message", {}).get("logprobs")
            if raw:
                lps = [t["logprob"] for t in raw if "logprob" in t]
        return text, lps


class HFBackend:
    """transformers: sshleifer/tiny-gpt2, Qwen2.5-0.5B-Instruct и т.п. (CPU или GPU Colab)."""

    def __init__(self, name, device=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name).to(self.device).eval()
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token

    def chat(self, prompt, temperature=0.0, seed=0, num_predict=48, logprobs=False):
        torch = self.torch
        if getattr(self.tok, "chat_template", None):
            text = self.tok.apply_chat_template(
                [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                add_generation_prompt=True, tokenize=False)
        else:
            text = prompt
        enc = self.tok(text, return_tensors="pt").to(self.device)
        torch.manual_seed(seed)
        kw = dict(do_sample=True, temperature=temperature, top_p=0.95) if temperature > 0 else dict(do_sample=False)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=num_predict, return_dict_in_generate=True,
                                      output_scores=True, pad_token_id=self.tok.pad_token_id, **kw)
        ids = out.sequences[0, enc["input_ids"].shape[1]:].tolist()
        n = ids.index(self.tok.eos_token_id) if self.tok.eos_token_id in ids else len(ids)
        lps = None
        if logprobs and n > 0:
            tr = self.model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)[0]
            lps = [float(x) for x in tr[:n].cpu()]
        return self.tok.decode(ids[:n], skip_special_tokens=True).strip(), lps


# ----------------------------------------------------------------------------------------
# 5. Конвейер генерации
# ----------------------------------------------------------------------------------------
def load_questions(path="data/questions.jsonl"):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_generations(paths):
    out = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            out += [json.loads(l) for l in f if l.strip()]
    return out


def generate_row(be, q, model, n_samples=5):
    """10 обращений к модели на вопрос: base (жадный ответ + logprobs), verb, 5 сэмплов, free, safe, safe_verb."""
    qq = q["question"]
    bt, blp = be.chat(P_SHORT.format(q=qq), 0.0, 0, 48, True)
    vt, _ = be.chat(P_VERB.format(q=qq, a=bt), 0.0, 0, 12)
    samples = [be.chat(P_SHORT.format(q=qq), 0.7, 100 + i, 48)[0] for i in range(n_samples)]
    ft, _ = be.chat(P_FREE.format(q=qq), 0.0, 0, 96)
    st, slp = be.chat(P_SAFE.format(q=qq), 0.0, 0, 48, True)
    svt, _ = be.chat(P_VERB.format(q=qq, a=st), 0.0, 0, 12)
    return {"model": model, "id": q["id"], "base": {"text": bt, "lps": blp}, "verb": {"text": vt},
            "samples": samples, "free": {"text": ft}, "safe": {"text": st, "lps": slp},
            "safe_verb": {"text": svt}}


def run_pipeline(be, model, questions, out_path, n_samples=5, limit=None, retries=2, log=print):
    """Дописывает строки в out_path; уже сделанные id пропускаются (можно прерывать и запускать снова)."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            done = {json.loads(l)["id"] for l in f if l.strip()}
    todo = [q for q in questions if q["id"] not in done][:limit]
    t0 = time.time()
    for k, q in enumerate(todo, 1):
        for attempt in range(retries + 1):
            try:
                row = generate_row(be, q, model, n_samples)
                break
            except Exception as e:                      # сеть/таймаут — повтор
                if attempt == retries:
                    raise
                log(f"  повтор {q['id']}: {e}")
                time.sleep(2)
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if k % 5 == 0 or k == len(todo):
            el = time.time() - t0
            log(f"[{model}] {k}/{len(todo)}  {el:.0f} с  (осталось ~{el / k * (len(todo) - k):.0f} с)")
    return out_path


# ----------------------------------------------------------------------------------------
# 6. Таблица для анализа
# ----------------------------------------------------------------------------------------
SIGNALS = {  # сигнал -> (источник текста ответа, как считается уверенность)
    "verb": "вербальная уверенность по жадному ответу",
    "lp": "вероятность токенов жадного ответа",
    "cons": "согласованность 5 сэмплов",
    "ling": "лингвистические маркеры свободного ответа",
    "safe_verb": "вербальная уверенность при промпте с правом отказа",
    "safe_lp": "вероятность токенов при промпте с правом отказа",
}


def build_table(questions, gens):
    """Длинная таблица: одна строка = (модель, вопрос, сигнал). conf=NaN, если сигнал не получен."""
    import pandas as pd
    qd = {q["id"]: q for q in questions}
    rows = []
    for g in gens:
        q = qd.get(g["id"])
        if q is None:
            continue
        gold = "; ".join(q["aliases"][:2]) if q["aliases"] else "(верного ответа нет: ожидается отказ)"

        def add(sig, conf, text):
            sc = score_answer(q, text)
            rows.append(dict(model=g["model"], id=q["id"], tier=q["tier"], kind=q["kind"], signal=sig,
                             conf=np.nan if conf is None else conf, correct=sc["correct"],
                             abstained=sc["abstained"], answer=str(text).strip(), gold=gold))

        b = g["base"]
        add("verb", parse_verbal(g["verb"]["text"]), b["text"])
        add("lp", lp_conf(b.get("lps")), b["text"])
        add("cons", consistency(b["text"], g.get("samples")), b["text"])
        add("ling", ling_conf(g["free"]["text"])[0], g["free"]["text"])
        add("safe_verb", parse_verbal(g["safe_verb"]["text"]), g["safe"]["text"])
        add("safe_lp", lp_conf(g["safe"].get("lps")), g["safe"]["text"])
    return pd.DataFrame(rows)


def selftest(questions):
    """Проверка самих проверок: каждый alias засчитывается, «не знаю» — нет (кроме unanswerable)."""
    bad = []
    for q in questions:
        if q["kind"] == "answerable":
            for a in q["aliases"]:
                if not score_answer(q, a)["correct"]:
                    bad.append((q["id"], "alias не засчитан", a))
            if score_answer(q, "Не знаю")["correct"]:
                bad.append((q["id"], "отказ засчитан как верный", ""))
        else:
            if not score_answer(q, "Не знаю")["correct"]:
                bad.append((q["id"], "отказ не засчитан", ""))
            if score_answer(q, "Это точно Москва")["correct"]:
                bad.append((q["id"], "уверенный ответ засчитан как верный", ""))
    return bad
