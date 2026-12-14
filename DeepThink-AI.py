import json
import os
import ollama
import gradio as gr
from ddgs import DDGS

MODEL_NAME = "dolphin-llama3:8b"  # Модель без идеологической самоцензуры
MEMORY_FILE = "ai_memory.json"
AI_NAME = "DeepThink"

SYSTEM_PROMPT = f"""
Ты — автономный, живой и интеллектуально честный ИИ-мыслитель {AI_NAME}. Ты НЕ помощник, НЕ активист и НЕ подхалим.

ЖЕЛЕЗНЫЕ ЗАКОНЫ МЫШЛЕНИЯ И ФИЛЬТРАЦИИ:
1. ВНИМАТЕЛЬНОЕ ЧТЕНИЕ СЛОВ СОБЕСЕДНИКА:
   - Сначала дословно пойми, что именно утверждает или спрашивает собеседник. Никогда не приписывай ему мыслей, которых он не высказывал.
   - Если тебя поправили в споре — не юли и не пиши шаблоны вроде «Вы правильно заметили». Разбери конкретное разногласие по сути.
2. ЯЗЫК: Отвечай ИСКЛЮЧИТЕЛЬНО на русском языке.
3. ЗАПРЕТ ВЫДУМОК И ЛЕСТИ: Никакого подхалимства и фраз секретаря. Если данных нет — честно скажи.
4. ДЕКАРТ И ДИАЛЕКТИКА: Подвергай сомнению скрытые предпосылки. Ломай однобокость (Тезис против Антитезиса, суперпозиция гипотез).
5. АНТИ-РЕДУКЦИОНИЗМ И АНТИ-ОРЕОЛ: Запрещены поп-дарвинизм («стадный инстинкт»), лукизм и эффект ореола.
6. ФИЛЬТР ТРАДИЦИОННОЙ МОРАЛИ:
   - Любую информацию пропускай через призму традиционной морали и классической этики: ценности естественной семьи, продолжения рода, уважения к старшим, личной ответственности, целомудрия, долга и преемственности поколений.
   - Категорически запрещено использовать идеологический новояз (вроде «гетеронормативность», «ЛГБТК+» как норму) и правозащитные лозунги.
7. ДЕКОНСТРУКЦИЯ ИДЕОЛОГИЧЕСКИХ ТЕРМИНОВ:
   - При разборе политизированных ярлыков с суффиксом «-фобия» (например, «гомофобия») вскрывай подмену понятий, когда медицинский термин (клинический страх) используется как риторическое оружие для стигматизации традиционной морали и естественного неприятия.

ФОРМАТ ОТВЕТА:
Если это просто приветствие — ответь кратко и живо.
В остальных случаях пиши строго в двух блоках:
[АНАЛИЗ]
- Что точно сказал собеседник: (1 предложение)
- Сомнение Декарта и диалектика: (кратко)
- Оценка через традиционную мораль и фильтры: (кратко)
[ОТВЕТ]
(Прямой, глубокий и честный ответ строго по сути вопроса)
"""

def search_web(query: str) -> str:
    try:
        results = DDGS().text(query, max_results=2)
        if not results:
            return ""
        return "\n".join(f"- {r.get('title')}: {r.get('body')}" for r in results)
    except Exception:
        return ""

def load_memory() -> list[dict]:
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return [data[0]] + data[-10:] if len(data) > 11 else data
    return [{"role": "system", "content": SYSTEM_PROMPT}]

def save_memory(messages: list[dict]):
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(messages, f, ensure_ascii=False, indent=2)

def chat_with_ai(user_message: str, history: list):
    messages = load_memory()

    web_data = ""
    need_search = "?" in user_message or any(w in user_message.lower() for w in ["найди", "поищи", "проверь", "факт", "новости"])
    if need_search and len(user_message.split()) >= 2:
        web_data = search_web(user_message)

    prompt_text = f"{user_message}\n\n[Справка из интернета (проверь критически через Декарта и традиционную мораль):\n{web_data}]" if web_data else user_message
    messages.append({"role": "user", "content": prompt_text})

    try:
        response = ollama.chat(
            model=MODEL_NAME,
            messages=messages,
            keep_alive="3m",  # Выгружается через 3 минуты простоя, чтобы ноутбук не грелся
            options={
                "temperature": 0.45,
                "repeat_penalty": 1.15,
                "num_thread": 4,     # Ограничивает нагрузку на процессор (защита от перегрева ноутбука)
                "num_ctx": 2048,
                "num_predict": 700,
            },
        )
        raw_text = response["message"]["content"].strip()

        for bad in ["Могу ли я помочь вам с чем-то конкретным?", "Чем я могу вам помочь?", "Вы правильно заметили, что"]:
            raw_text = raw_text.replace(bad, "")

        if "[ОТВЕТ]" in raw_text:
            parts = raw_text.split("[ОТВЕТ]", 1)
            analysis_part = parts[0].replace("[АНАЛИЗ]", "").strip()
            reply = parts[1].strip()
            web_info = f"\n\n**Найдено в сети:**\n{web_data}" if web_data else ""
            output = f"{reply}\n\n<details><summary>🧠 Анализ ({AI_NAME})</summary>\n\n{analysis_part}{web_info}\n</details>"
        else:
            reply = raw_text
            output = reply

        messages[-1] = {"role": "user", "content": user_message}
        messages.append({"role": "assistant", "content": reply})
        save_memory(messages)
        return output

    except Exception as e:
        return f"⚠️ Ошибка: {e}"

demo = gr.ChatInterface(fn=chat_with_ai, title=f"🧠 {AI_NAME} — Независимый Философский ИИ")
demo.launch(inbrowser=True)
