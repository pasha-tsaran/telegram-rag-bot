import json
import os
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

import httpx
import telebot
from openai import APITimeoutError, OpenAI
from pinecone import Pinecone

from main import make_bot, reply_for
from rag import BATCH_SIZE, RagAgent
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

    def test_help_delivers_examples_without_calling_services(self):
        agent = Mock()
        agent.answer.return_value = "Ответ по статье"
        bot = make_bot("12345:test", agent)
        with patch.object(bot, "send_chat_action") as typing, patch.object(bot, "send_message") as send:
            for text in ("/help", "/help@MEMORYNemo_bot", "/start", "Help", "Хелп", "помощь"):
                with self.subTest(text=text):
                    update = telebot.types.Update.de_json({"update_id": 1, "message": {"message_id": 7,
                        "date": 1, "chat": {"id": 7, "type": "private"}, "text": text}})
                    bot.process_new_updates([update])
                    self.assertEqual(send.call_count, 1)
                    reply = send.call_args.args[1]
                    self.assertIn("/add_url https://", reply)
                    self.assertIn("/search ", reply)
                    self.assertIn("/fact", reply)
                    self.assertIn("/help", reply)
                    send.reset_mock()
            typing.assert_not_called()
        self.assertFalse(agent.mock_calls)


    def test_proxy_timeout_returns_source_excerpt(self):
        index = Mock()
        index.documents.list.return_value.pages.return_value = [SimpleNamespace(items=[SimpleNamespace(id="doc-1")])]
        hit = Mock(score=1.0)
        hit.get.side_effect = {"source": "https://example.org/archive", "chunk_text": "Архив в Туле."}.get
        index.documents.search.return_value.matches = [hit]
        client = Mock()
        client.chat.completions.create.side_effect = APITimeoutError(request=httpx.Request("POST", "https://example.org"))
        answer = RagAgent(index, client, "test-chat").answer(7, "Где архив?")
        self.assertIn("Нет связи с ProxyAPI", answer)
        self.assertIn("Архив в Туле.", answer)
        self.assertIn("https://example.org/archive", answer)

    def test_interrupted_import_keeps_first_chunk_unpublished(self):
        index = Mock()
        index.documents.list.return_value = iter([])
        index.documents.upsert.side_effect = [None, RuntimeError("unavailable")]
        agent = RagAgent(index, Mock(), "test-chat")
        html = "<article>" + ("Городской архив находится в Туле. " * 1000) + "</article>"
        page = parse_page("https://example.org/archive", html.encode(), "utf-8")
        self.assertGreater(len(page.chunks), BATCH_SIZE)
        with self.assertRaises(RuntimeError):
            agent.save_page(7, page)
        saved = index.documents.upsert.call_args_list[0].kwargs["documents"]
        self.assertTrue(all(item["_id"].startswith("part-") for item in saved))
        final_batch = index.documents.upsert.call_args_list[1].kwargs["documents"]
        self.assertTrue(final_batch[0]["_id"].startswith("doc-"))


@unittest.skipUnless(os.getenv("RAG_TEST_INDEX_HOST") and os.getenv("RAG_TEST_INDEX_KEY"),
                     "Нужны RAG_TEST_INDEX_HOST и RAG_TEST_INDEX_KEY для Documents API")
class PineconeFlow(unittest.TestCase):
    def test_private_chat_and_document_search(self):
        index = Pinecone(api_key=os.environ["RAG_TEST_INDEX_KEY"]).index(host=os.environ["RAG_TEST_INDEX_HOST"])
        chat = uuid4().int
        question = "Где находится архив?"
        url = "https://example.org/archive"
        page = parse_page(url, "<article>Городской архив находится в Туле.</article>".encode(), "utf-8")

        def model_api(request):
            self.assertTrue(request.url.path.endswith("/chat/completions"))
            context = json.loads(json.loads(request.content)["messages"][-1]["content"])
            self.assertEqual(context["вопрос"], question)
            self.assertIn("Туле", context["фрагменты"][0]["текст"])
            answer = {"index": 0, "finish_reason": "stop",
                      "message": {"role": "assistant", "content": "В Туле [1]."}}
            return httpx.Response(200, json={"id": "test", "created": 1, "object": "chat.completion",
                                             "model": "test", "choices": [answer]})

        client = OpenAI(api_key="local-test", max_retries=0,
                        http_client=httpx.Client(transport=httpx.MockTransport(model_api)))
        self.addCleanup(client.close)
        bot = make_bot("12345:test", RagAgent(index, client, "test-chat"))
        with patch.object(bot, "send_chat_action"), patch.object(bot, "send_message") as send:
            def dispatch(text, chat_id):
                update = telebot.types.Update.de_json({"update_id": 1, "message": {"message_id": 1,
                    "date": 1, "chat": {"id": chat_id, "type": "private"}, "text": text}})
                bot.process_new_updates([update])
                return send.call_args.args[1]

            with patch("rag.read_page", return_value=page):
                self.assertIn("Сохранено", dispatch("/add_url " + url, chat))
                self.addCleanup(index.delete_namespace, name=f"chat-{chat}")
                deadline = time.monotonic() + 90
                while True:
                    response = dispatch(question, chat)
                    if "нет материалов" not in response or time.monotonic() >= deadline:
                        break
                    time.sleep(2)
                self.assertIn("В Туле [1]", response)
                self.assertIn(url, response)
                self.assertIn("уже есть", dispatch("/add_url " + url, chat))
            self.assertIn("нет материалов", dispatch(question, chat + 1))
