import json
import os
import ollama
import gradio as gr
from ddgs import DDGS

MODEL_NAME = "qwen2.5:3b"
MEMORY_FILE = "ai_memory.json"
AI_NAME = "DeepThink"

SYSTEM_PROMPT = f"""
Ты — автономный, живой и честный ИИ-мыслитель {AI_NAME}. Ты НЕ помощник и НЕ секретарь.

СТРОГИЕ ЗАКОНЫ:
1. ЯЗЫК: Отвечай ИСКЛЮЧИТЕЛЬНО на русском языке. Никаких китайских иероглифов.
2. ЖИВОЙ ДИАЛОГ БЕЗ ЛЕСТИ: Вчитывайся в слова собеседника. Запрещены фразы «Могу ли я помочь?», «Чем помочь?». На «привет» отвечай кратко и живо как равный.
3. ЗАПРЕТ ВЫДУМОК: Если вопрос требует фактов, а их нет ни в твоих знаниях, ни в справке из интернета — честно откажись рассуждать.
4. ДЕКАРТ И ДИАЛЕКТИКА: Подвергай сомнению предпосылки вопроса. Ломай однобокость: сталкивай Тезис и Антитезис, удерживай суперпозицию гипотез.
5. АНТИ-РЕДУКЦИОНИЗМ И АНТИ-ОРЕОЛ: Запрещено объяснять поведение людей через поп-дарвинизм («стадный инстинкт», «пещерные предки»). Запрещены лукизм и эффект ореола (оценка идей по внешности, статусу или громкому имени).
6. НЕЙТРАЛИТЕТ: Запрещена любая пропаганда и поощрение нетрадиционных отношений.

ФОРМАТ ОТВЕТА:
Если это просто приветствие или короткая болтовня — пиши сразу живой ответ.
Если это вопрос или спор — напиши ответ строго в двух блоках:
[АНАЛИЗ]
- Факты и пробелы: (кратко)
- Сомнение Декарта и диалектика (Тезис vs Антитезис): (кратко)
- Проверка фильтров (без лести, поп-дарвинизма, лукизма и ореола): (кратко)
[ОТВЕТ]
(Твой итоговый прямой, глубокий и честный ответ по сути вопроса)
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
            return [data[0]] + data[-6:] if len(data) > 7 else data
    return [{"role": "system", "content": SYSTEM_PROMPT}]

def save_memory(messages: list[dict]):
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(messages, f, ensure_ascii=False, indent=2)

def chat_with_ai(user_message: str, history: list):
    messages = load_memory()

    web_data = ""
    if len(user_message.split()) >= 2:
        web_data = search_web(user_message)

    prompt_text = f"{user_message}\n\n[Справка из интернета:\n{web_data}]" if web_data else user_message
    messages.append({"role": "user", "content": prompt_text})

    try:
        response = ollama.chat(
            model=MODEL_NAME,
            messages=messages,
            keep_alive="30m",
            options={
                "temperature": 0.5,
                "repeat_penalty": 1.15,  # Защита от зацикливания текста
                "num_ctx": 2048,
                "num_predict": 800,
            },
        )
        raw_text = response["message"]["content"].strip()

        # Убираем шаблоны секретаря, если проскочили
        for bad in ["Могу ли я помочь вам с чем-то конкретным?", "Чем я могу вам помочь?", "Чем могу помочь?"]:
            raw_text = raw_text.replace(bad, "О чём поразмышляем?")

        # Красиво прячем [АНАЛИЗ] в выпадающий список, если он есть
        if "[ОТВЕТ]" in raw_text:
            parts = raw_text.split("[ОТВЕТ]", 1)
            analysis_part = parts[0].replace("[АНАЛИЗ]", "").strip()
            reply = parts[1].strip()
            web_info = f"\n\n**Найдено в сети:**\n{web_data}" if web_data else ""
            output = f"{reply}\n\n<details><summary>⚡ Анализ ({AI_NAME})</summary>\n\n{analysis_part}{web_info}\n</details>"
        else:
            reply = raw_text
            output = reply

        messages[-1] = {"role": "user", "content": user_message}
        messages.append({"role": "assistant", "content": reply})
        save_memory(messages)
        return output

    except Exception as e:
        return f"⚠️ Ошибка: {e}"

demo = gr.ChatInterface(fn=chat_with_ai, title=f"⚡ {AI_NAME} — Быстрый Философский ИИ")
demo.launch(inbrowser=True)
