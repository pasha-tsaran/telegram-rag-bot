"""Telegram bot and service checks. Run python main.py --help."""
import argparse
import logging
from pathlib import Path

import telebot
from dotenv import load_dotenv
from openai import OpenAIError
from pinecone.exceptions import PineconeException
from telebot import types, util

from rag import RagAgent, check_index, connect_index, required
from web_sources import SourceError, cat_fact

HELP = (
    "Пришлите ссылку командой /add_url, затем задайте вопрос по странице. "
    "Я поищу ответ в материалах этого чата и приложу источники.\n\n"
    "/add_url <адрес> — сохранить страницу\n"
    "/search <вопрос> — найти ответ (можно просто написать вопрос)\n"
    "/fact — получить случайный факт о кошках на английском\n"
    "/help — показать команды"
)
LOG = logging.getLogger("ragbot")


def reply_for(agent: RagAgent, chat_id: int, text: str) -> str:
    text = text.strip()
    if not text:
        return HELP
    head, *rest = text.split(maxsplit=1)
    command = head.split("@", 1)[0].lower()
    argument = rest[0] if rest else ""
    if command in {"/start", "/help"}:
        return HELP
    if command == "/fact":
        return f"{cat_fact()}\n\nИсточник: https://catfact.ninja"
    if command == "/add_url":
        if not argument:
            return "После /add_url укажите адрес страницы."
        return agent.add_url(chat_id, argument)
    if command == "/search":
        if not argument:
            return "После /search напишите вопрос по добавленным страницам."
        return agent.answer(chat_id, argument)
    if command.startswith("/"):
        return "Такой команды нет. Список команд — /help."
    return agent.answer(chat_id, text)


def make_bot(token: str, agent: RagAgent) -> telebot.TeleBot:
    bot = telebot.TeleBot(token, threaded=False)

    @bot.message_handler(content_types=["text"], chat_types=["private"])
    def handle(message):
        try:
            bot.send_chat_action(message.chat.id, "typing")
            answer = reply_for(agent, message.chat.id, message.text)
        except SourceError as exc:
            answer = str(exc)
        except (OpenAIError, PineconeException) as exc:
            LOG.warning("Ошибка внешнего сервиса: %s", type(exc).__name__)
            answer = "Не удалось обратиться к базе или к модели. Попробуйте позже."
        except Exception as exc:
            LOG.error("Ошибка обработки сообщения: %s", type(exc).__name__)
            answer = "Не удалось обработать сообщение. Попробуйте ещё раз."
        for part in util.smart_split(answer, chars_per_string=1800):
            bot.send_message(message.chat.id, part, disable_web_page_preview=True)
    return bot


def main():
    parser = argparse.ArgumentParser(description="Telegram-бот с поиском по сохранённым страницам")
    parser.add_argument("command", nargs="?", default="bot", choices=["bot", "check", "fact"],
                        help="bot — запустить бота; check — проверить Pinecone; fact — проверить открытый API")
    args = parser.parse_args()
    load_dotenv(Path(__file__).with_name(".env"), encoding="utf-8-sig")
    if args.command == "fact":
        print(cat_fact())
        return
    if args.command == "check":
        check_index(connect_index())
        print("Pinecone: запись сохранена, найдена векторным запросом и удалена.")
        return
    token = required("TELEGRAM_BOT_TOKEN")
    bot = make_bot(token, RagAgent.from_env())
    bot.set_my_commands([
        types.BotCommand("add_url", "Добавить страницу"),
        types.BotCommand("search", "Задать вопрос"),
        types.BotCommand("fact", "Случайный факт о кошках"),
        types.BotCommand("help", "Помощь"),
    ], scope=types.BotCommandScopeAllPrivateChats())
    print(f"Бот @{bot.get_me().username} запущен. Для остановки нажмите Ctrl+C.", flush=True)
    bot.infinity_polling(allowed_updates=["message"])


if __name__ == "__main__":
    logging.basicConfig(format="%(levelname)s %(name)s: %(message)s", level=logging.WARNING)
    try:
        main()
    except (ValueError, TimeoutError) as error:
        raise SystemExit(str(error)) from None
    except (PineconeException, OpenAIError, telebot.apihelper.ApiException) as error:
        raise SystemExit(f"Сервис недоступен ({type(error).__name__}). Проверьте сеть и настройки .env.") from None
