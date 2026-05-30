"""Бизнес-логика МУИВ (без GUI)."""
import json
import os
import re
import sqlite3
import shutil
import csv
from datetime import datetime

try:
    import requests
    from bs4 import BeautifulSoup
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False

try:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    import torch
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    torch = None


class UserManager:
    def __init__(self, users_file="users.json"):
        self.users_file = users_file
        self.users = self._load_users()

    def _load_users(self):
        if os.path.exists(self.users_file):
            try:
                with open(self.users_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception:
                pass
        default_users = {
            "student": {"password": "student", "role": "student", "full_name": "Студент Петров", "email": "student@muiv.ru"},
            "admin": {"password": "admin", "role": "admin", "full_name": "Администратор", "email": "admin@muiv.ru"}
        }
        self._save_users(default_users)
        return default_users

    def _save_users(self, users_data=None):
        if users_data is None:
            users_data = self.users
        with open(self.users_file, 'w', encoding='utf-8') as f:
            json.dump(users_data, f, ensure_ascii=False, indent=2)

    def authenticate(self, username, password):
        user = self.users.get(username)
        if user and user.get("password") == password:
            return user.get("role")
        return None

    def register(self, username, password, role="student", full_name="", email=""):
        if not username or not password:
            return False, "Логин и пароль не могут быть пустыми"
        if username in self.users:
            return False, "Пользователь с таким логином уже существует"
        self.users[username] = {"password": password, "role": role, "full_name": full_name, "email": email}
        self._save_users()
        return True, "Регистрация успешна"

    def list_users(self):
        return [(name, data["role"], data.get("full_name", ""), data.get("email", "")) for name, data in self.users.items()]

    def delete_user(self, username):
        if username in self.users and username not in ("admin", "student"):
            del self.users[username]
            self._save_users()
            return True
        return False

    def change_role(self, username, new_role):
        if username in self.users and username not in ("admin", "student"):
            self.users[username]["role"] = new_role
            self._save_users()
            return True
        return False

    def get_user_info(self, username):
        return self.users.get(username)


class IntentClassifier:
    """RuBERT-классификатор интентов для чат-бота."""

    def __init__(self, model_path="./rubert_intent_model_final", pt_path="model.pt"):
        self.model = None
        self.tokenizer = None
        self.model_path = model_path
        self.pt_path = pt_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if torch else "cpu"
        self._load_model()

    def _load_model(self):
        """Загружает model.pt или каталог HuggingFace."""
        if not TRANSFORMERS_AVAILABLE:
            return
        try:
            from model import load_model_from_pt, INTENT_ID_TO_HANDLER
            self._intent_map = INTENT_ID_TO_HANDLER
            if os.path.exists(self.pt_path) or os.path.exists(self.model_path):
                self.model, self.tokenizer = load_model_from_pt(self.pt_path, self.model_path)
                self.model = self.model.to(self.device)
                self.model.eval()
                print(f"Модель загружена, устройство: {self.device}")
        except Exception as e:
            print(f"Ошибка загрузки модели: {e}")
            self.model = None

    def reload(self):
        """Перезагрузка модели после обучения в ML-лаборатории."""
        self._load_model()

    def unload(self):
        """Освобождает файлы model.pt / safetensors перед перезаписью (Windows)."""
        if self.model is not None:
            del self.model
        if self.tokenizer is not None:
            del self.tokenizer
        self.model = None
        self.tokenizer = None
        import gc
        gc.collect()
        if torch and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def predict(self, text, threshold=0.7):
        """Возвращает имя обработчика интента и уверенность."""
        if self.model is None or self.tokenizer is None:
            return None, 0.0
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)
            conf, pred = torch.max(probs, dim=1)
        conf = conf.item()
        pred_id = pred.item()
        handler = getattr(self, "_intent_map", {}).get(pred_id)
        if conf >= threshold and handler:
            return handler, conf
        return None, conf


class UniversityDatabase:
    def __init__(self):
        self.data_file = "university_data.json"
        self.data = {
            "spo": {"title": "Среднее профессиональное образование (колледж)", "specialties": [], "costs": {}},
            "bachelor": {"title": "Бакалавриат", "specialties": [], "costs": {}},
            "specialist": {"title": "Специалитет", "specialties": [], "costs": {}}
        }
        self.qa_pairs = []
        self._load_or_init_data()

    def _load_or_init_data(self):
        if os.path.exists(self.data_file):
            try:
                with open(self.data_file, 'r', encoding='utf-8') as f:
                    saved = json.load(f)
                    self.data = saved.get("data", self.data)
                    self.qa_pairs = saved.get("qa_pairs", [])
                    if not self.qa_pairs:
                        self._init_default_qa()
                return
            except Exception:
                pass
        self._init_default_data()
        self._init_default_qa()
        self.save_to_file()

    def _init_default_data(self):
        spo_specialties = [
            {"code": "38.02.07", "name": "Банковское дело", "qualification": "Специалист банковского дела",
             "duration_full_9": "2г 10м", "duration_full_11": "1г 10м", "form": "очная", "costs": {"full_9": 100000, "full_11": 110000}}
        ]
        self.data["spo"]["specialties"] = spo_specialties
        bachelor_specialties = [
            {"code": "38.03.01", "name": "Экономика", "profiles": ["Бизнес-аналитика"], "duration": "4 года", "form": "очная", "costs": {"full": 166000}}
        ]
        self.data["bachelor"]["specialties"] = bachelor_specialties
        self.data["specialist"]["specialties"] = []

    def _init_default_qa(self):
        self.qa_pairs = [
            {"keywords": ["привет", "здравствуй", "добрый день"], "answer": "Здравствуйте! Я - информационный помощник МУИВ."},
            {"keywords": ["кто ты", "ты кто"], "answer": "Я - виртуальный помощник Московского университета имени С.Ю. Витте."},
            {"keywords": ["спо", "колледж"], "answer": self._get_spo_overview},
            {"keywords": ["бакалавриат"], "answer": self._get_bachelor_overview},
            {"keywords": ["стоимость", "цена"], "answer": self._get_cost_info},
            {"keywords": ["срок", "длится"], "answer": self._get_duration_info},
            {"keywords": ["поступление", "документы"], "answer": "📄 Для поступления нужны аттестат, паспорт, фото, заявление."},
        ]

    def _get_spo_overview(self, query=""):
        return "СПО – среднее профессиональное образование, сроки от 1г 10м до 4г 4м."

    def _get_bachelor_overview(self, query=""):
        return "Бакалавриат – 4-5 лет, стоимость от 43 000 до 166 000 руб/семестр."

    def _get_cost_info(self, query=""):
        return "Стоимость: СПО от 50 000, бакалавриат от 43 000 до 166 000 руб/семестр."

    def _get_duration_info(self, query=""):
        return "Сроки: СПО 1-4 года, бакалавриат 4-5 лет, специалитет 5-6 лет."

    def save_to_file(self):
        safe_qa = []
        for qa in self.qa_pairs:
            ans = qa["answer"]
            if callable(ans):
                ans = ans("")
            safe_qa.append({"keywords": qa["keywords"], "answer": ans})
        to_save = {"data": self.data, "qa_pairs": safe_qa}
        with open(self.data_file, 'w', encoding='utf-8') as f:
            json.dump(to_save, f, ensure_ascii=False, indent=2)

    def get_specialties(self, level):
        return self.data[level]["specialties"]

    def add_specialty(self, level, spec):
        self.data[level]["specialties"].append(spec)
        self.save_to_file()

    def update_specialty(self, level, index, spec):
        if 0 <= index < len(self.data[level]["specialties"]):
            self.data[level]["specialties"][index] = spec
            self.save_to_file()

    def delete_specialty(self, level, index):
        if 0 <= index < len(self.data[level]["specialties"]):
            self.data[level]["specialties"].pop(index)
            self.save_to_file()

    def get_qa_pairs(self):
        return self.qa_pairs

    def add_qa_pair(self, keywords, answer):
        self.qa_pairs.append({"keywords": keywords, "answer": answer})
        self.save_to_file()

    def update_qa_pair(self, index, keywords, answer):
        if 0 <= index < len(self.qa_pairs):
            self.qa_pairs[index] = {"keywords": keywords, "answer": answer}
            self.save_to_file()

    def delete_qa_pair(self, index):
        if 0 <= index < len(self.qa_pairs):
            self.qa_pairs.pop(index)
            self.save_to_file()

    def search(self, query):
        query_lower = query.lower()
        results = []
        for level_key in ["spo", "bachelor", "specialist"]:
            for spec in self.data[level_key]["specialties"]:
                if (query_lower in spec.get("name", "").lower() or
                    query_lower in spec.get("code", "").lower() or
                    query_lower in spec.get("qualification", "").lower()):
                    results.append((self.data[level_key]["title"], spec))
        return results


class AdminDatabase:
    def __init__(self, db_path="muiv_admin.db"):
        self.conn = sqlite3.connect(db_path, detect_types=sqlite3.PARSE_DECLTYPES, check_same_thread=False)
        self.cursor = self.conn.cursor()
        self._init_tables()
        self._import_csv_if_needed()

    def _init_tables(self):
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS data_sources (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL, url TEXT NOT NULL, data_type TEXT, category TEXT,
                last_updated TIMESTAMP, is_active INTEGER DEFAULT 1, update_frequency TEXT DEFAULT 'weekly'
            )
        ''')
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS update_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT, source_id INTEGER,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, status TEXT,
                items_added INTEGER, error_message TEXT
            )
        ''')
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS academic_files (
                id INTEGER PRIMARY KEY AUTOINCREMENT, filename TEXT NOT NULL, filepath TEXT NOT NULL,
                category TEXT, uploaded_by INTEGER, uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                description TEXT
            )
        ''')
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS bot_settings (
                key TEXT PRIMARY KEY, value TEXT, updated_at TIMESTAMP
            )
        ''')
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS student_questions (
                id INTEGER PRIMARY KEY AUTOINCREMENT, student_id TEXT, question TEXT NOT NULL,
                answer TEXT, status TEXT DEFAULT 'open', assigned_to TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, resolved_at TIMESTAMP
            )
        ''')
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS faq_sqlite (
                id INTEGER PRIMARY KEY AUTOINCREMENT, question TEXT NOT NULL, answer TEXT NOT NULL,
                category TEXT, source_url TEXT, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        self.conn.commit()

    def _import_csv_if_needed(self):
        self.cursor.execute("SELECT COUNT(*) FROM faq_sqlite")
        if self.cursor.fetchone()[0] == 0 and os.path.exists("university.csv"):
            with open("university.csv", 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    q = row.get("question", "").strip()
                    a = row.get("answer", "").strip()
                    if q and a:
                        self.cursor.execute(
                            'INSERT INTO faq_sqlite (question, answer, category) VALUES (?, ?, ?)',
                            (q, a, "Импортированные вопросы"))
            self.conn.commit()

    def get_data_sources(self):
        self.cursor.execute("SELECT id, name, url, data_type, category, is_active, last_updated FROM data_sources")
        return self.cursor.fetchall()

    def add_data_source(self, name, url, data_type, category, update_frequency):
        self.cursor.execute(
            '''INSERT INTO data_sources (name, url, data_type, category, update_frequency, last_updated, is_active)
               VALUES (?, ?, ?, ?, ?, ?, 1)''',
            (name, url, data_type, category, update_frequency, datetime.now()))
        self.conn.commit()
        return self.cursor.lastrowid

    def update_data_source(self, source_id, name, url, data_type, category, update_frequency, is_active):
        self.cursor.execute(
            '''UPDATE data_sources SET name=?, url=?, data_type=?, category=?, update_frequency=?, is_active=?
               WHERE id=?''',
            (name, url, data_type, category, update_frequency, is_active, source_id))
        self.conn.commit()

    def delete_data_source(self, source_id):
        self.cursor.execute("DELETE FROM data_sources WHERE id=?", (source_id,))
        self.conn.commit()

    def set_last_updated(self, source_id):
        self.cursor.execute("UPDATE data_sources SET last_updated=? WHERE id=?", (datetime.now(), source_id))
        self.conn.commit()

    def log_update(self, source_id, status, items_added=0, error_message=None):
        self.cursor.execute(
            "INSERT INTO update_log (source_id, status, items_added, error_message) VALUES (?, ?, ?, ?)",
            (source_id, status, items_added, error_message))
        self.conn.commit()

    def get_academic_files(self, category=None):
        if category:
            self.cursor.execute(
                '''SELECT id, filename, filepath, category, description, uploaded_at
                   FROM academic_files WHERE category=? ORDER BY uploaded_at DESC''', (category,))
        else:
            self.cursor.execute(
                '''SELECT id, filename, filepath, category, description, uploaded_at
                   FROM academic_files ORDER BY uploaded_at DESC''')
        return self.cursor.fetchall()

    def add_academic_file(self, filename, filepath, category, uploaded_by, description):
        self.cursor.execute(
            '''INSERT INTO academic_files (filename, filepath, category, uploaded_by, description)
               VALUES (?, ?, ?, ?, ?)''',
            (filename, filepath, category, uploaded_by, description))
        self.conn.commit()
        return self.cursor.lastrowid

    def delete_academic_file(self, file_id):
        self.cursor.execute("SELECT filepath FROM academic_files WHERE id=?", (file_id,))
        row = self.cursor.fetchone()
        if row and os.path.exists(row[0]):
            os.remove(row[0])
        self.cursor.execute("DELETE FROM academic_files WHERE id=?", (file_id,))
        self.conn.commit()
        return True

    def get_setting(self, key, default=None):
        self.cursor.execute("SELECT value FROM bot_settings WHERE key=?", (key,))
        row = self.cursor.fetchone()
        return row[0] if row else default

    def set_setting(self, key, value):
        self.cursor.execute(
            "INSERT OR REPLACE INTO bot_settings (key, value, updated_at) VALUES (?, ?, ?)",
            (key, value, datetime.now()))
        self.conn.commit()

    def create_student_question(self, student_id, question):
        self.cursor.execute(
            "INSERT INTO student_questions (student_id, question, status) VALUES (?, ?, 'open')",
            (student_id, question))
        self.conn.commit()
        return self.cursor.lastrowid

    def get_open_questions(self):
        self.cursor.execute(
            "SELECT id, student_id, question, created_at, status FROM student_questions WHERE status='open' ORDER BY created_at")
        return self.cursor.fetchall()

    def answer_question(self, question_id, answer, assigned_to):
        self.cursor.execute(
            '''UPDATE student_questions SET answer=?, assigned_to=?, status='resolved', resolved_at=?
               WHERE id=?''',
            (answer, assigned_to, datetime.now(), question_id))
        self.conn.commit()

    def search_faq(self, question):
        def normalize(text):
            text = text.lower()
            text = re.sub(r'[^a-zа-яё\s]', '', text)
            return [w for w in text.split() if len(w) > 2]

        query_words = normalize(question)
        if not query_words:
            return None

        self.cursor.execute("SELECT id, question, answer, source_url FROM faq_sqlite")
        all_rows = self.cursor.fetchall()

        best_match = None
        best_score = 0
        best_question = ""
        best_answer = ""
        best_url = None

        for fid, q_text, a_text, url in all_rows:
            db_words = normalize(q_text)
            if not db_words:
                continue
            common = set(query_words) & set(db_words)
            score = len(common)
            if score >= max(2, len(query_words) * 0.3):
                if score > best_score:
                    best_score = score
                    best_match = fid
                    best_question = q_text
                    best_answer = a_text
                    best_url = url

        if best_match:
            return (best_question, best_answer, best_url)
        return None

    def get_stats(self, user_manager):
        users = user_manager.list_users()
        roles = {'admin': 0, 'student': 0}
        for _, role, _, _ in users:
            roles[role] = roles.get(role, 0) + 1
        self.cursor.execute("SELECT COUNT(*) FROM faq_sqlite")
        faq_cnt = self.cursor.fetchone()[0]
        self.cursor.execute("SELECT COUNT(*) FROM data_sources WHERE is_active=1")
        src_cnt = self.cursor.fetchone()[0]
        self.cursor.execute("SELECT COUNT(*) FROM academic_files")
        files_cnt = self.cursor.fetchone()[0]
        self.cursor.execute("SELECT COUNT(*) FROM student_questions WHERE status='open'")
        open_q = self.cursor.fetchone()[0]
        return {
            "admins": roles.get('admin', 0),
            "students": roles.get('student', 0),
            "faq_count": faq_cnt,
            "sources_count": src_cnt,
            "files_count": files_cnt,
            "open_questions": open_q,
        }


def parse_web_source(url, data_type):
    """Парсинг внешнего источника данных."""
    if not REQUESTS_AVAILABLE:
        return None, "Установите requests и beautifulsoup4"
    try:
        headers = {'User-Agent': 'Mozilla/5.0'}
        resp = requests.get(url, headers=headers, timeout=30)
        if resp.status_code != 200:
            return None, f"HTTP {resp.status_code}"
        soup = BeautifulSoup(resp.text, 'html.parser')
        if data_type == 'faq':
            return _parse_faq(soup), None
        if data_type == 'prices':
            return _parse_prices(soup), None
        if data_type == 'news':
            return _parse_news(soup), None
        return {'text': soup.get_text()[:5000]}, None
    except Exception as e:
        return None, str(e)


def _parse_faq(soup):
    faqs = []
    for block in soup.find_all(['div', 'section'], class_=re.compile(r'faq|question|answer', re.I)):
        q = block.find(['h3', 'h4', 'div'], class_=re.compile(r'question|title', re.I))
        a = block.find(['div', 'p'], class_=re.compile(r'answer|content|text', re.I))
        if q and a:
            faqs.append({'question': q.get_text(strip=True), 'answer': a.get_text(strip=True)})
    return {'faqs': faqs}


def _parse_prices(soup):
    prices = []
    for table in soup.find_all('table'):
        for row in table.find_all('tr'):
            cells = row.find_all('td')
            if cells:
                prices.append([c.get_text(strip=True) for c in cells])
    return {'prices': prices}


def _parse_news(soup):
    news = []
    for block in soup.find_all(['article', 'div'], class_=re.compile(r'news|post', re.I))[:10]:
        title = block.find(['h2', 'h3', 'h4'])
        date = block.find(['time', 'span'], class_=re.compile(r'date', re.I))
        content = block.find(['p', 'div'], class_=re.compile(r'content|excerpt', re.I))
        news.append({
            'title': title.get_text(strip=True) if title else 'Новость',
            'date': date.get_text(strip=True) if date else '',
            'content': content.get_text(strip=True)[:500] if content else ''
        })
    return {'news': news}


def process_parsed_data(admin_db, sid, data, category, source_url):
    added = 0
    if 'faqs' in data:
        for faq in data['faqs']:
            admin_db.cursor.execute(
                'INSERT INTO faq_sqlite (question, answer, category, source_url) VALUES (?, ?, ?, ?)',
                (faq['question'], faq['answer'], category, source_url))
            added += 1
    elif 'prices' in data:
        for row in data['prices']:
            if len(row) >= 2:
                q = f"Информация о стоимости: {row[0]}"
                a = f"Стоимость: {' '.join(row[1:])}"
                admin_db.cursor.execute(
                    'INSERT INTO faq_sqlite (question, answer, category, source_url) VALUES (?, ?, ?, ?)',
                    (q, a, category, source_url))
                added += 1
    elif 'news' in data:
        for news in data['news']:
            q = f"Новость: {news['title']}"
            a = f"{news['date']}\n{news['content']}"
            admin_db.cursor.execute(
                'INSERT INTO faq_sqlite (question, answer, category, source_url) VALUES (?, ?, ?, ?)',
                (q, a, category, source_url))
            added += 1
    admin_db.conn.commit()
    admin_db.set_last_updated(sid)
    admin_db.log_update(sid, 'success', added)
    return added


class MUIvChatBot:
    def __init__(self, json_db, admin_db, user_manager):
        self.json_db = json_db
        self.admin_db = admin_db
        self.user_manager = user_manager
        self.intent_classifier = IntentClassifier()
        self.intent_threshold = float(self.admin_db.get_setting("intent_threshold", "0.7"))

    def _handle_greeting(self, text):
        return "Здравствуйте! Я помощник МУИВ. Спросите о специальностях, стоимости или поступлении."

    def _handle_general_info(self, text):
        return "Я — виртуальный помощник Московского университета имени С.Ю. Витте. Могу ответить о программах, стоимости и поступлении."

    def _handle_spo(self, text):
        return self.json_db._get_spo_overview(text)

    def _handle_bachelor(self, text):
        return self.json_db._get_bachelor_overview(text)

    def _handle_specialist(self, text):
        return "Специалитет – программы 5-6 лет, углублённая подготовка."

    def _handle_cost(self, text):
        return self.json_db._get_cost_info(text)

    def _handle_duration(self, text):
        return self.json_db._get_duration_info(text)

    def _handle_admission(self, text):
        return "Поступление: аттестат/диплом, паспорт, заявление, фото, результаты ЕГЭ (для бакалавриата/специалитета)."

    def _handle_documents(self, text):
        return "Документы: паспорт, аттестат (или диплом), 4 фото, заявление, СНИЛС (при наличии)."

    def _handle_schedule(self, text):
        return "Расписание занятий доступно в разделе 'Академические файлы' у администратора."

    def _handle_library(self, text):
        return "Электронная библиотека: https://muiv.ru/elibrary"

    def _handle_passing_score(self, text):
        return "Проходные баллы зависят от программы и формы обучения. Уточните направление — подскажу подробнее."

    def _handle_entrance_exams(self, text):
        return "Вступительные испытания: русский язык, профильные дисциплины по направлению. После СПО — без ЕГЭ."

    def answer_question(self, question, student_id=None):
        faq_row = self.admin_db.search_faq(question)
        if faq_row:
            q_text, a_text, url = faq_row
            return f"📘 {a_text}\n(Источник: {url or 'база знаний МУИВ'})"

        if self.intent_classifier.model is not None:
            intent, conf = self.intent_classifier.predict(question, threshold=self.intent_threshold)
            if intent:
                handler = getattr(self, f"_handle_{intent}", None)
                if handler:
                    answer = handler(question)
                    if answer:
                        return answer

        q_lower = question.lower()
        for qa in self.json_db.qa_pairs:
            for kw in qa["keywords"]:
                if kw in q_lower:
                    ans = qa["answer"]
                    if callable(ans):
                        return ans(question)
                    return ans

        res = self.json_db.search(q_lower)
        if res:
            answer = "🔍 Найдено в специальностях:\n"
            for level, spec in res[:3]:
                answer += f"**{level}**: {spec['code']} {spec['name']}\n"
            return answer

        if self.admin_db.get_setting("academic_online_enabled", "true") == "true":
            success, answer = self.search_online(question)
            if success:
                return f"🌐 {answer}"

        if student_id:
            ticket_id = self.admin_db.create_student_question(student_id, question)
            return f"❓ Ответ не найден. Ваш вопрос передан в поддержку (№{ticket_id})."

        return "❓ Не понял вопрос. Пожалуйста, уточните или обратитесь в приёмную комиссию."

    def search_online(self, question):
        if not REQUESTS_AVAILABLE:
            return False, ""
        success, answer = False, ""
        try:
            url = "https://api.duckduckgo.com/"
            params = {'q': question, 'format': 'json', 'no_html': 1}
            resp = requests.get(url, params=params, timeout=10)
            if resp.status_code == 200:
                data = resp.json()
                if data.get('AbstractText'):
                    answer = data['AbstractText']
                    success = True
                elif data.get('RelatedTopics'):
                    first = data['RelatedTopics'][0]
                    if 'Text' in first:
                        answer = first['Text']
                        success = True
        except Exception:
            pass
        return success, answer
