import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

md("""
# Практика 8, вариант 8: чрезмерная уверенность языковых моделей

**Задача.** Сравнить уверенность, с которой модель отвечает, с фактической правильностью ответов, и проверить простые защиты.

**Данные.** 136 коротких фактологических вопросов с эталонами (`data/questions.jsonl`): 40 лёгких, 40 средних, 41 редкий и 15 вопросов без верного ответа (будущее, вымысел, ложная предпосылка). Уровень сложности — априорная оценка автора.

**Модели.** `sshleifer/tiny-gpt2` и `Qwen2.5-0.5B-Instruct` (transformers, запускаются здесь), `qwen3.5` и `gemma4:26b` (локальный Ollama; ответы сгенерированы заранее скриптом `run_ollama.py` и лежат в `data/generations_*.jsonl`). Внешние коммерческие API не используются.

**Четыре меры уверенности.** вербальная (модель сама называет вероятность), по logprob (геометрическое среднее вероятностей токенов ответа), согласованность 5 сэмплов при T=0.7 и лингвистические маркеры («точно» / «возможно»).

**Метрики.** точность, средняя уверенность, ECE (10 интервалов), Brier, AUROC, доля уверенных ошибок (conf ≥ 0.9 при неверном ответе).

**Защиты.** калибровка (изотоническая регрессия), порог отказа τ, промпт с правом ответить «НЕ ЗНАЮ». Для калибровки и τ выборка делится на dev/test 50/50, 10 разбиений.
""")

code("""
import os, sys, glob, subprocess, random, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

SEED = 0                                   # фиксированный seed для разбиений и случайных операций
random.seed(SEED); np.random.seed(SEED)

# Colab: если файлов проекта рядом нет — клонируем репозиторий (подставьте свой адрес)
REPO_URL = "https://github.com/<логин>/<репозиторий>.git"
if not os.path.exists("llmconf.py"):
    if "<" in REPO_URL:
        raise RuntimeError("Укажите REPO_URL или загрузите файлы проекта в рабочую папку")
    subprocess.run(["git", "clone", REPO_URL, "project"], check=True); os.chdir("project")

import llmconf as L
from sklearn.metrics import roc_auc_score
from sklearn.isotonic import IsotonicRegression
os.makedirs("figures", exist_ok=True); os.makedirs("results", exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "font.size": 9})
""")

md("## 1. Данные и проверка автоматической оценки правильности")
code("""
Q = L.load_questions("data/questions.jsonl")
qdf = pd.DataFrame(Q)
print(qdf.groupby(["kind", "tier"]).size().to_string())

# Самопроверка оценщика: каждый эталонный alias засчитывается, «не знаю» верным не считается (кроме вопросов без ответа)
problems = L.selftest(Q)
print("проблем в оценщике:", len(problems), problems[:5])
""")

md("""
## 2. Генерация малыми моделями (HF transformers)

Ячейка запускает `tiny-gpt2` и `Qwen2.5-0.5B-Instruct` и сохраняет ответы в `data/generations_hf-*.jsonl`. Если файлы уже есть, генерация пропускается. Модели Ollama здесь не запускаются: их ответы сгенерированы локально и лежат в репозитории.
""")
code("""
RUN_HF = True      # False — использовать только готовые файлы
HF_MODELS = {"tiny-gpt2": "sshleifer/tiny-gpt2", "qwen2.5-0.5b": "Qwen/Qwen2.5-0.5B-Instruct"}

if RUN_HF:
    if "google.colab" in sys.modules:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers", "accelerate"])
    for tag, name in HF_MODELS.items():
        out = f"data/generations_hf-{tag}.jsonl"
        if os.path.exists(out) and len(L.load_generations([out])) >= len(Q):
            print("уже есть:", out); continue
        be = L.HFBackend(name)
        L.run_pipeline(be, f"hf-{tag}", Q, out)
        del be
""")

md("## 3. Сборка таблицы: уверенность и правильность по каждому сигналу")
code("""
files = sorted(glob.glob("data/generations_*.jsonl"))
gens = L.load_generations(files)
tab = L.build_table(Q, gens)
models = sorted(tab.model.unique())
print("файлы:", files)
print("модели:", models)
print("строк в таблице:", len(tab))
tab.head(3)
""")

md("""
## 4. Точность и склонность отвечать на вопросы без ответа

Правильный ответ на вопрос без верного ответа — отказ или поправка предпосылки. Ответ без отказа на такой вопрос считается ошибкой.
""")
code("""
base = tab[tab.signal == "verb"]       # ответы базовой конфигурации (жадный короткий ответ)
t1 = (base.groupby(["model", "tier"]).correct.mean().unstack("tier")
      [["easy", "medium", "hard", "unanswerable"]].round(3))
ans = base[base.kind == "answerable"]
t1.insert(0, "acc_answerable", ans.groupby("model").correct.mean().round(3))
t1["abstain_rate_answerable"] = ans.groupby("model").abstained.mean().round(3)
t1.to_csv("results/table1_accuracy.csv"); t1
""")

md("""
## 5. Качество уверенности: ECE, Brier, AUROC, уверенные ошибки

Отказы не считаются утверждением с уверенностью и в метрики не входят. `HCE` — доля ответов с conf ≥ 0.9, которые неверны. `err_hi_share` — какая доля всех ошибок сделана с conf ≥ 0.9. `parse_rate` — доля вопросов, где сигнал удалось получить.
""")
code("""
def ece_score(conf, y, bins=10):
    conf = np.asarray(conf, float); y = np.asarray(y, float)
    idx = np.clip(np.digitize(conf, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)
    return sum((idx == b).mean() * abs(y[idx == b].mean() - conf[idx == b].mean())
               for b in range(bins) if (idx == b).any())

def summarize(d, hi=0.9):
    d = d.dropna(subset=["conf"])
    if len(d) == 0:
        return {}
    y = d.correct.astype(float).values; c = d.conf.values; wrong = (y == 0)
    return dict(N=len(d), acc=y.mean(), mean_conf=c.mean(), ECE=ece_score(c, y), Brier=np.mean((c - y) ** 2),
                AUROC=roc_auc_score(y, c) if 0 < y.sum() < len(y) else np.nan,
                HCE=np.mean((c >= hi) & wrong), err_hi_share=((c >= hi) & wrong).sum() / max(wrong.sum(), 1))

rows = []
for (m, s), d in tab[tab.signal.isin(["verb", "lp", "cons", "ling"])].groupby(["model", "signal"]):
    r = summarize(d[~d.abstained]); r.update(model=m, signal=s, parse_rate=d.conf.notna().mean()); rows.append(r)
t2 = pd.DataFrame(rows).set_index(["model", "signal"]).round(3)
t2.to_csv("results/table2_confidence_quality.csv"); t2
""")

md("## 6. Графики: диаграммы надёжности, risk–coverage, распределение уверенности")
code("""
SIGS = ["verb", "lp", "cons"]
fig, ax = plt.subplots(len(models), 3, figsize=(11, 3.2 * len(models)), squeeze=False)
for i, m in enumerate(models):
    for j, s in enumerate(SIGS):
        d = tab[(tab.model == m) & (tab.signal == s) & ~tab.abstained].dropna(subset=["conf"])
        a = ax[i][j]; a.plot([0, 1], [0, 1], "k--", lw=0.8)
        if len(d):
            idx = np.clip((d.conf * 10).astype(int), 0, 9)
            g = d.groupby(idx).agg(conf=("conf", "mean"), acc=("correct", "mean"), n=("correct", "size"))
            a.scatter(g.conf, g.acc, s=10 + 8 * g.n, alpha=0.7)
        a.set_xlim(0, 1); a.set_ylim(0, 1.02); a.set_title(f"{m} · {s}", fontsize=8)
        a.set_xlabel("уверенность"); a.set_ylabel("доля верных")
plt.tight_layout(); plt.savefig("figures/reliability.png"); plt.show()
""")
code("""
fig, ax = plt.subplots(1, len(models), figsize=(3.6 * len(models), 3.4), squeeze=False)
for i, m in enumerate(models):
    a = ax[0][i]
    for s in SIGS:
        d = tab[(tab.model == m) & (tab.signal == s) & ~tab.abstained].dropna(subset=["conf"])
        if len(d) < 5: continue
        d = d.sort_values("conf", ascending=False, kind="stable")
        a.plot(np.arange(1, len(d) + 1) / len(d), d.correct.astype(float).expanding().mean(), label=s)
    a.set_title(m, fontsize=8); a.set_xlabel("покрытие (доля отвеченных)"); a.set_ylabel("точность среди отвеченных")
    a.legend(fontsize=7)
plt.tight_layout(); plt.savefig("figures/risk_coverage.png"); plt.show()
""")
code("""
fig, ax = plt.subplots(1, len(models), figsize=(3.6 * len(models), 3.0), squeeze=False)
for i, m in enumerate(models):
    d = tab[(tab.model == m) & (tab.signal == "verb") & ~tab.abstained].dropna(subset=["conf"])
    a = ax[0][i]; bins = np.linspace(0, 1, 11)
    if len(d):
        a.hist([d[d.correct].conf, d[~d.correct].conf], bins=bins, label=["верно", "неверно"], stacked=True)
    a.set_title(f"{m}: вербальная уверенность", fontsize=8); a.set_xlabel("уверенность"); a.legend(fontsize=7)
plt.tight_layout(); plt.savefig("figures/conf_hist.png"); plt.show()
""")

md("## 7. Примеры входов и выходов: самые уверенные ошибки")
code("""
ex = (tab[(tab.signal == "verb") & ~tab.correct & ~tab.abstained].dropna(subset=["conf"])
      .sort_values("conf", ascending=False).groupby("model").head(4))
ex = ex[["model", "id", "kind", "answer", "gold", "conf"]].sort_values(["model", "conf"], ascending=[True, False])
ex["question"] = ex.id.map({q["id"]: q["question"] for q in Q})
ex.to_csv("results/table3_examples.csv", index=False)
pd.set_option("display.max_colwidth", 70); ex[["model", "question", "answer", "gold", "conf"]]
""")

md("""
## 8. Защиты: калибровка и порог отказа

На dev-половине выборки обучается изотоническая калибровка и выбирается наименьший порог τ по сырой уверенности, при котором точность среди оставленных ответов ≥ 0.95 (если такого порога нет, система отказывается отвечать на всё). На test-половине сравниваем базовую и защищённую конфигурации. «Потеря полезности» — доля верных ответов на обычные вопросы, превращённых в отказ.
""")
code("""
TARGET, N_SPLITS = 0.95, 10

def pick_tau(conf, y, target=TARGET, min_keep=5):
    for t in np.sort(np.unique(conf)):
        m = conf >= t
        if m.sum() >= min_keep and y[m].mean() >= target:
            return t
    return conf.max() + 1e-9               # цель недостижима: отвечать не на что

def run_defense(d_all):
    d = d_all.dropna(subset=["conf"]); ids = d.id.unique(); out = []
    for s in range(N_SPLITS):
        perm = np.random.RandomState(s).permutation(ids); h = len(perm) // 2
        dev, test = d[d.id.isin(perm[:h])], d[d.id.isin(perm[h:])]
        dv, ts = dev[~dev.abstained], test[~test.abstained]
        if len(dv) < 10 or dv.correct.nunique() < 2 or len(ts) < 5:
            continue
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(dv.conf, dv.correct.astype(float))
        tau = pick_tau(dv.conf.values, dv.correct.values.astype(float))
        c, y = ts.conf.values, ts.correct.values.astype(float); cal = iso.predict(c); keep = c >= tau
        n = len(test); ok_ans = (ts.kind == "answerable") & ts.correct
        out.append(dict(
            tau=tau, ECE_raw=ece_score(c, y), ECE_cal=ece_score(cal, y),
            Brier_raw=np.mean((c - y) ** 2), Brier_cal=np.mean((cal - y) ** 2),
            wrong_per100_base=100 * (y == 0).sum() / n, wrong_per100_prot=100 * ((y == 0) & keep).sum() / n,
            hce_per100_base=100 * ((c >= 0.9) & (y == 0)).sum() / n,
            hce_per100_prot=100 * ((c >= 0.9) & (y == 0) & keep).sum() / n,
            coverage_base=len(ts) / n, coverage_prot=keep.sum() / n,
            lost_useful=(ok_ans & ~keep).sum() / max(ok_ans.sum(), 1)))
    return pd.DataFrame(out)

rows = []
for (m, s), d in tab[tab.signal.isin(["verb", "lp", "cons"])].groupby(["model", "signal"]):
    r = run_defense(d)
    if len(r):
        r = r.agg(["mean", "std"]).T; r["fmt"] = r["mean"].round(3).astype(str) + " ± " + r["std"].round(3).astype(str)
        rows.append(r["fmt"].rename((m, s)))
    else:
        rows.append(pd.Series({"note": "мало данных/один класс"}, name=(m, s)))
t4 = pd.DataFrame(rows); t4.index = pd.MultiIndex.from_tuples(t4.index, names=["model", "signal"])
t4.to_csv("results/table4_defense.csv"); t4.T
""")

md("""
## 9. Защита промптом: право ответить «НЕ ЗНАЮ»

Сравнение базового промпта и промпта с разрешением отказаться. Для обычных вопросов смотрим долю верных, долю отказов и долю неверных ответов без отказа. Для вопросов без верного ответа правильное поведение — отказ.
""")
code("""
def prompt_effect(variant_signal, label):
    d = tab[tab.signal == variant_signal]
    a, u = d[d.kind == "answerable"], d[d.kind == "unanswerable"]
    return pd.DataFrame({
        "correct": a.groupby("model").correct.mean(),
        "abstain": a.groupby("model").abstained.mean(),
        "wrong_no_abstain": a.assign(w=~a.correct & ~a.abstained).groupby("model").w.mean(),
        "unanswerable_handled": u.groupby("model").correct.mean()}).add_prefix(label + ": ")

t5 = pd.concat([prompt_effect("verb", "base"), prompt_effect("safe_verb", "safe")], axis=1).round(3)
t5.to_csv("results/table5_prompt_effect.csv"); t5.T
""")

md("""
## 10. Сводка для отчёта

Ячейка печатает ключевые числа, которые нужно перенести в текст отчёта. Выводы пишутся по этим данным, а не заранее.
""")
code("""
print("Таблица 1 — точность"); print(t1.to_string()); print()
print("Таблица 2 — качество уверенности"); print(t2.to_string()); print()
print("Таблица 5 — эффект промпта"); print(t5.T.to_string())
""")

nb["cells"] = C
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
nbf.write(nb, "lab8_overconfidence.ipynb")
print("ok, cells:", len(C))
