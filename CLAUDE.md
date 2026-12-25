# Kazakh-Russian Legal RAG

Цель: публичный пример кода для резюме AI Engineer — двуязычный (русский + казахский)
RAG-ассистент по законодательству РК с ответами и точными ссылками на статьи.

Этапы: [PLAN.md](PLAN.md).

## Постоянные правила

- Источник данных: только официальный adilet.zan.kz. Соблюдать robots.txt и условия
  сайта. Не использовать закрытые endpoints (/api/documents/*/content,
  /api/documents/search, /search). Не обходить Cloudflare, авторизацию, rate limits.
  Вежливый доступ: паузы между запросами, кэш сырого HTML в data/raw, повторно не скачивать.
- Если выгрузка заблокирована или запрещена — остановись и предложи разрешённую
  альтернативу (официальный экспорт, вручную сохранённые страницы, лицензированный датасет).
- Секреты только из .env (MILVUS_URI, MILVUS_TOKEN, MILVUS_COLLECTION, ключ LLM).
  .env, data/raw и большие артефакты — в .gitignore. Секреты не печатать в вывод.
- Docker, WSL2 и виртуализация недоступны. Всё должно работать нативно на Windows
  через Python venv (или uv); внешние сервисы — только облачные (Zilliz Cloud, API LLM).
  Не создавай Dockerfile и не предлагай решения, требующие Docker или виртуализации.
- Моё железо: Windows, 16 GB RAM, RTX 3050 Ti Laptop (4 GB VRAM) — выбирай модели,
  которые здесь реально работают; если нужно — CPU-фолбэк.
- Не фальсифицировать метрики. Recall/MRR считать только на размеченном eval-наборе.
- Экономь контекст: не выводи целиком HTML, большие файлы и длинные логи; pytest -q.
- Каждый завершённый этап: тесты зелёные → обнови HANDOFF.md и docs/INTERVIEW_NOTES.md →
  один логический commit (conventional commits) → остановись и покажи итог
  (что сделано, цифры, что дальше).
- Не переходи к следующему этапу без моего «ок».

## Команды (PowerShell, из корня проекта)

- Окружение: `py -3.12 -m venv .venv`, затем PyTorch с CUDA
  `.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu126`
  (без видеокарты этот шаг пропустить), затем `.venv\Scripts\python.exe -m pip install -e ".[dev]"`
- Тесты: `.venv\Scripts\python.exe -m pytest -q`
- Скачать акты в data/raw (только если их нет в кэше): `.venv\Scripts\python.exe -X utf8 -m legal_rag.fetch`
- Собрать корпус и показать статистику: `.venv\Scripts\python.exe -X utf8 -m legal_rag.corpus`
- Синхронизировать коллекцию Zilliz с корпусом: `.venv\Scripts\python.exe -X utf8 -m legal_rag.index`
- Поиск из консоли: `.venv\Scripts\python.exe -X utf8 -m legal_rag.search "вопрос" --mode all`
- Интерфейс: `.venv\Scripts\python.exe -X utf8 -m streamlit run streamlit_app.py`
- Проверка разметки: `.venv\Scripts\python.exe -X utf8 -m legal_rag.review export` или `import`
- Метрики поиска: `.venv\Scripts\python.exe -X utf8 -m legal_rag.evaluate`
- Метрики ответов (вызывает платный LLM): `.venv\Scripts\python.exe -X utf8 -m legal_rag.evaluate_answers`
- Обновить версии: `.venv\Scripts\python.exe -m pip freeze --exclude-editable` в requirements.txt, у torch убрать `+cu126`
