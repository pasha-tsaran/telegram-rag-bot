import json
import os
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import httpx
import telebot
from openai import OpenAI
from pinecone import Pinecone

from main import make_bot, reply_for
from rag import BATCH_SIZE, DIMENSION, RagAgent, check_index
from web_sources import CHUNK_SIZE, SourceError, cat_fact, parse_page, public_target, split_text


class BotTests(unittest.TestCase):
    def test_extracts_article_and_keeps_last_chunk(self):
        html = ("<title>Орбита</title><article><nav>Меню</nav>" + "На орбите. " * 4500
                + "Последний абзац.</article>")
        page = parse_page("https://example.org/orbit", html.encode(), "utf-8")
        self.assertEqual(page.title, "Орбита")
        self.assertNotIn("Меню", page.chunks[0])
        self.assertGreater(len(page.chunks), BATCH_SIZE)
        self.assertIn("Последний абзац.", page.chunks[-1])
        self.assertTrue(all(0 < len(chunk) <= CHUNK_SIZE for chunk in page.chunks))
        self.assertEqual(split_text(""), [])

    def test_only_accepts_public_web_links(self):
        for url in ["file:///a", "http://127.0.0.1", "http://[::1]", "https://user:pass@example.org"]:
            with self.subTest(url=url), self.assertRaises(SourceError):
                public_target(url)

    @patch("web_sources.requests.get")
    def test_fact_validates_http_and_json(self, get):
        get.return_value.json.return_value = {"fact": "  A fact. "}
        self.assertIn("A fact.", reply_for(Mock(), 42, "/fact"))
        get.return_value.raise_for_status.assert_called_once()
        for data in [{}, [], {"fact": 3}, {"fact": "  "}]:
            with self.subTest(data=data), self.assertRaises(SourceError):
                get.return_value.json.return_value = data
                cat_fact()
        get.return_value.json.side_effect = ValueError()
        with self.assertRaises(SourceError):
            cat_fact()

    def test_routes_questions_and_commands(self):
        agent = Mock()
        agent.answer.return_value = "Ответ"
        self.assertEqual(reply_for(agent, 7, "/search@TestBot Что такое орбита?"), "Ответ")
        agent.answer.assert_called_once_with(7, "Что такое орбита?")
        self.assertEqual(reply_for(agent, 7, "Второй вопрос?"), "Ответ")
        self.assertIn("адрес", reply_for(agent, 7, "/add_url"))
        self.assertIn("/add_url", reply_for(agent, 7, "/help"))
        self.assertIn("/help", reply_for(agent, 7, "/unknown"))


@unittest.skipUnless(os.getenv("RAG_TEST_INDEX_HOST"), "Для интеграционного теста укажите RAG_TEST_INDEX_HOST")
class PineconeFlow(unittest.TestCase):
    """Real Pinecone data plane; only the model and Telegram transports are test doubles."""

    def setUp(self):
        self.index = Pinecone(api_key=os.getenv("RAG_TEST_INDEX_KEY", "local-test")).Index(
            host=os.environ["RAG_TEST_INDEX_HOST"])
        self.chat_id = uuid4().int >> 76
        self.addCleanup(self.index.delete, namespace=f"chat-{self.chat_id}", delete_all=True)
        self.fail_after_one_batch = False
        self.embedding_calls = 0

        def model_api(request):
            body = json.loads(request.content)
            if request.url.path.endswith("/embeddings"):
                self.embedding_calls += 1
                if self.fail_after_one_batch and self.embedding_calls == 2:
                    return httpx.Response(503, json={"error": {"message": "Unavailable"}})
                data = [{"index": i, "object": "embedding", "embedding": [1.0] + [0.0] * (DIMENSION - 1)}
                        for i, _ in enumerate(body["input"])]
                return httpx.Response(200, json={"object": "list", "model": "test", "data": data,
                                                 "usage": {"prompt_tokens": 1, "total_tokens": 1}})
            context = json.loads(body["messages"][-1]["content"])
            self.assertEqual(context["вопрос"], "Где находится архив?")
            self.assertIn("Туле", context["фрагменты"][0]["текст"])
            answer = {"index": 0, "finish_reason": "stop",
                      "message": {"role": "assistant", "content": "В Туле [1]."}}
            return httpx.Response(200, json={"id": "test", "created": 1, "object": "chat.completion",
                                             "model": "test", "choices": [answer]})

        client = OpenAI(api_key="local-test", max_retries=0,
                        http_client=httpx.Client(transport=httpx.MockTransport(model_api)))
        self.addCleanup(client.close)
        self.agent = RagAgent(self.index, client, "test-embedding", "test-chat")

    def test_private_chat_and_interrupted_import(self):
        from openai import APIStatusError

        check_index(self.index)
        url = "https://example.org/archive"
        html = "<article>" + ("Городской архив находится в Туле. " * 1000) + "</article>"
        page = parse_page(url, html.encode(), "utf-8")
        self.assertGreater(len(page.chunks), BATCH_SIZE)
        self.fail_after_one_batch = True
        with self.assertRaises(APIStatusError):
            self.agent.save_page(self.chat_id, page)
        self.assertIn("нет материалов", self.agent.answer(self.chat_id, "Где находится архив?"))
        self.fail_after_one_batch = False

        bot = make_bot("12345:test", self.agent)
        with patch.object(bot, "send_chat_action"), patch.object(bot, "send_message") as send:
            def dispatch(text, chat):
                update = telebot.types.Update.de_json({"update_id": 1, "message": {"message_id": 1,
                    "date": 1, "chat": {"id": chat, "type": "private"}, "text": text}})
                bot.process_new_updates([update])
                return send.call_args.args[1]

            with patch("rag.read_page", return_value=page):
                self.assertIn("Сохранено", dispatch("/add_url " + url, self.chat_id))
                self.assertIn("уже есть", dispatch("/add_url " + url, self.chat_id))
            response = dispatch("Где находится архив?", self.chat_id)
            self.assertIn("В Туле [1]", response)
            self.assertIn(url, response)
            self.assertIn("нет материалов", dispatch("Где находится архив?", self.chat_id + 1))
