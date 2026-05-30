"""Веб-интерфейс МУИВ с внутренним хостингом."""
import os
import sys

# Кодировка UTF-8 для Windows-консоли (обучение модели в фоне)
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

import secrets
from functools import wraps
from datetime import datetime

from flask import (
    Flask, render_template, request, redirect, url_for,
    session, jsonify, flash, send_from_directory
)
from werkzeug.utils import secure_filename

from core import (
    UserManager, UniversityDatabase, AdminDatabase,
    MUIvChatBot, parse_web_source, process_parsed_data
)
from ml_service import ml_service

app = Flask(__name__, static_folder="static", template_folder="templates")
app.secret_key = os.environ.get("SECRET_KEY", secrets.token_hex(32))

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "academic_files")
os.makedirs(UPLOAD_DIR, exist_ok=True)

user_manager = UserManager()
json_db = UniversityDatabase()
admin_db = AdminDatabase()
chatbot = MUIvChatBot(json_db, admin_db, user_manager)


def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "username" not in session:
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated


def admin_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if session.get("role") != "admin":
            flash("Доступ только для администратора", "error")
            return redirect(url_for("chat"))
        return f(*args, **kwargs)
    return decorated


@app.route("/")
def index():
    if "username" in session:
        return redirect(url_for("chat"))
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        role = user_manager.authenticate(username, password)
        if role:
            session["username"] = username
            session["role"] = role
            info = user_manager.get_user_info(username)
            session["full_name"] = info.get("full_name", username)
            return redirect(url_for("chat"))
        flash("Неверное имя пользователя или пароль", "error")
    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        fullname = request.form.get("fullname", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "").strip()
        confirm = request.form.get("confirm", "").strip()
        if password != confirm:
            flash("Пароли не совпадают", "error")
        elif not all([username, fullname, email, password]):
            flash("Заполните все поля", "error")
        else:
            ok, msg = user_manager.register(username, password, "student", fullname, email)
            if ok:
                flash("Регистрация успешна! Войдите в систему.", "success")
                return redirect(url_for("login"))
            flash(msg, "error")
    return render_template("register.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/chat")
@login_required
def chat():
    role_display = {"student": "Студент", "admin": "Администратор"}.get(session["role"], session["role"])
    return render_template("chat.html", role=session["role"], role_display=role_display,
                           username=session.get("full_name", session["username"]))


@app.route("/api/chat", methods=["POST"])
@login_required
def api_chat():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"error": "Пустой вопрос"}), 400
    student_id = session["username"] if session["role"] == "student" else None
    answer = chatbot.answer_question(question, student_id)
    return jsonify({"question": question, "answer": answer})


@app.route("/admin")
@login_required
@admin_required
def admin_panel():
    stats = admin_db.get_stats(user_manager)
    return render_template("admin.html", stats=stats, active_tab=request.args.get("tab", "stats"))


@app.route("/admin/specialties/<level>")
@login_required
@admin_required
def admin_specialties(level):
    if level not in ("spo", "bachelor", "specialist"):
        return jsonify({"error": "Неверный уровень"}), 400
    return jsonify(json_db.get_specialties(level))


@app.route("/admin/specialties/<level>", methods=["POST"])
@login_required
@admin_required
def admin_specialties_save(level):
    if level not in ("spo", "bachelor", "specialist"):
        return jsonify({"error": "Неверный уровень"}), 400
    specs = request.get_json()
    if not isinstance(specs, list):
        return jsonify({"error": "Ожидается список"}), 400
    json_db.data[level]["specialties"] = specs
    json_db.save_to_file()
    return jsonify({"ok": True})


@app.route("/admin/qa")
@login_required
@admin_required
def admin_qa_list():
    pairs = []
    for p in json_db.get_qa_pairs():
        ans = p["answer"] if isinstance(p["answer"], str) else "Функция"
        pairs.append({"keywords": p["keywords"], "answer": ans})
    return jsonify(pairs)


@app.route("/admin/qa", methods=["POST"])
@login_required
@admin_required
def admin_qa_save():
    pairs = request.get_json()
    if not isinstance(pairs, list):
        return jsonify({"error": "Ожидается список"}), 400
    json_db.qa_pairs = [{"keywords": p["keywords"], "answer": p["answer"]} for p in pairs]
    json_db.save_to_file()
    return jsonify({"ok": True})


@app.route("/admin/users")
@login_required
@admin_required
def admin_users_list():
    users = [{"username": u[0], "role": u[1], "full_name": u[2], "email": u[3]}
             for u in user_manager.list_users()]
    return jsonify(users)


@app.route("/admin/users/<username>/delete", methods=["POST"])
@login_required
@admin_required
def admin_user_delete(username):
    if username in ("admin", "student"):
        return jsonify({"error": "Нельзя удалить встроенного пользователя"}), 400
    if user_manager.delete_user(username):
        return jsonify({"ok": True})
    return jsonify({"error": "Не удалось удалить"}), 400


@app.route("/admin/users/<username>/role", methods=["POST"])
@login_required
@admin_required
def admin_user_role(username):
    new_role = request.json.get("role")
    if new_role not in ("student", "admin"):
        return jsonify({"error": "Неверная роль"}), 400
    if user_manager.change_role(username, new_role):
        return jsonify({"ok": True})
    return jsonify({"error": "Не удалось изменить роль"}), 400


@app.route("/admin/sources")
@login_required
@admin_required
def admin_sources_list():
    sources = []
    for row in admin_db.get_data_sources():
        sources.append({
            "id": row[0], "name": row[1], "url": row[2], "data_type": row[3],
            "category": row[4], "is_active": bool(row[5]),
            "last_updated": str(row[6])[:19] if row[6] else "никогда"
        })
    return jsonify(sources)


@app.route("/admin/sources", methods=["POST"])
@login_required
@admin_required
def admin_source_add():
    data = request.get_json()
    sid = admin_db.add_data_source(
        data["name"], data["url"], data["data_type"],
        data["category"], data.get("update_frequency", "weekly"))
    return jsonify({"id": sid})


@app.route("/admin/sources/<int:source_id>", methods=["PUT"])
@login_required
@admin_required
def admin_source_update(source_id):
    data = request.get_json()
    admin_db.update_data_source(
        source_id, data["name"], data["url"], data["data_type"],
        data["category"], data.get("update_frequency", "weekly"),
        1 if data.get("is_active", True) else 0)
    return jsonify({"ok": True})


@app.route("/admin/sources/<int:source_id>", methods=["DELETE"])
@login_required
@admin_required
def admin_source_delete(source_id):
    admin_db.delete_data_source(source_id)
    return jsonify({"ok": True})


@app.route("/admin/sources/<int:source_id>/refresh", methods=["POST"])
@login_required
@admin_required
def admin_source_refresh(source_id):
    admin_db.cursor.execute(
        "SELECT name, url, data_type, category FROM data_sources WHERE id=?", (source_id,))
    row = admin_db.cursor.fetchone()
    if not row:
        return jsonify({"error": "Источник не найден"}), 404
    name, url, dt, cat = row
    data, err = parse_web_source(url, dt)
    if err:
        admin_db.log_update(source_id, 'error', error_message=err)
        return jsonify({"error": err}), 500
    added = process_parsed_data(admin_db, source_id, data, cat, url)
    return jsonify({"ok": True, "added": added, "name": name})


@app.route("/admin/files")
@login_required
@admin_required
def admin_files_list():
    files = []
    for row in admin_db.get_academic_files():
        files.append({
            "id": row[0], "filename": row[1], "category": row[3],
            "description": row[4] or "", "uploaded_at": str(row[5])[:19] if row[5] else ""
        })
    return jsonify(files)


@app.route("/admin/files/upload", methods=["POST"])
@login_required
@admin_required
def admin_file_upload():
    if "file" not in request.files:
        return jsonify({"error": "Файл не выбран"}), 400
    f = request.files["file"]
    if not f.filename:
        return jsonify({"error": "Файл не выбран"}), 400
    category = request.form.get("category", "Общие")
    description = request.form.get("description", "")
    filename = secure_filename(f.filename)
    dest = os.path.join(UPLOAD_DIR, filename)
    if os.path.exists(dest):
        name, ext = os.path.splitext(filename)
        filename = f"{name}_{datetime.now().strftime('%Y%m%d%H%M%S')}{ext}"
        dest = os.path.join(UPLOAD_DIR, filename)
    f.save(dest)
    fid = admin_db.add_academic_file(filename, dest, category, 0, description)
    return jsonify({"id": fid, "filename": filename})


@app.route("/admin/files/<int:file_id>", methods=["DELETE"])
@login_required
@admin_required
def admin_file_delete(file_id):
    admin_db.delete_academic_file(file_id)
    return jsonify({"ok": True})


@app.route("/files/<path:filename>")
@login_required
def serve_file(filename):
    return send_from_directory(UPLOAD_DIR, filename)


@app.route("/admin/settings", methods=["GET", "POST"])
@login_required
@admin_required
def admin_settings():
    if request.method == "POST":
        data = request.get_json()
        admin_db.set_setting("academic_welcome", data.get("welcome", ""))
        admin_db.set_setting("academic_search_enabled", "true" if data.get("search_local") else "false")
        admin_db.set_setting("academic_online_enabled", "true" if data.get("search_online") else "false")
        admin_db.set_setting("intent_threshold", str(data.get("intent_threshold", "0.7")))
        chatbot.intent_threshold = float(data.get("intent_threshold", "0.7"))
        return jsonify({"ok": True})
    return jsonify({
        "welcome": admin_db.get_setting("academic_welcome", "Добро пожаловать!"),
        "search_local": admin_db.get_setting("academic_search_enabled", "true") == "true",
        "search_online": admin_db.get_setting("academic_online_enabled", "true") == "true",
        "intent_threshold": admin_db.get_setting("intent_threshold", "0.7"),
    })


@app.route("/admin/questions")
@login_required
@admin_required
def admin_open_questions():
    questions = []
    for row in admin_db.get_open_questions():
        questions.append({
            "id": row[0], "student_id": row[1], "question": row[2],
            "created_at": str(row[3])[:19] if row[3] else ""
        })
    return jsonify(questions)


@app.route("/admin/questions/<int:qid>/answer", methods=["POST"])
@login_required
@admin_required
def admin_answer_question(qid):
    data = request.get_json()
    answer = data.get("answer", "").strip()
    if not answer:
        return jsonify({"error": "Пустой ответ"}), 400
    admin_db.answer_question(qid, answer, session["username"])
    return jsonify({"ok": True})


# ======================== ML-ЛАБОРАТОРИЯ ========================

@app.route("/ml")
@login_required
def ml_lab():
    """Страница обучения, оценки и применения модели интентов."""
    role_display = {"student": "Студент", "admin": "Администратор"}.get(session["role"], session["role"])
    return render_template(
        "ml.html",
        role=session["role"],
        role_display=role_display,
        username=session.get("full_name", session["username"]),
    )


@app.route("/api/ml/status")
@login_required
def api_ml_status():
    return jsonify({
        "capabilities": ml_service.get_capabilities(),
        "dataset": ml_service.get_dataset_info(),
        "model": ml_service.get_model_info(),
        "training": ml_service.get_training_status(),
        "metrics": ml_service.get_metrics(),
    })


@app.route("/api/ml/dataset/upload", methods=["POST"])
@login_required
def api_ml_dataset_upload():
    """Загрузка обучающих данных из локального CSV/JSON."""
    if "file" not in request.files:
        return jsonify({"error": "Файл не выбран"}), 400
    f = request.files["file"]
    if not f.filename:
        return jsonify({"error": "Файл не выбран"}), 400
    try:
        info = ml_service.load_dataset_from_upload(f, f.filename)
        return jsonify({"ok": True, "dataset": info})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/ml/dataset/url", methods=["POST"])
@login_required
def api_ml_dataset_url():
    """Импорт датасета по URL (облако, прямая ссылка)."""
    url = (request.get_json() or {}).get("url", "").strip()
    if not url:
        return jsonify({"error": "Укажите URL"}), 400
    try:
        info = ml_service.import_dataset_from_url(url)
        return jsonify({"ok": True, "dataset": info})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/ml/dataset/kaggle", methods=["POST"])
@login_required
def api_ml_dataset_kaggle():
    """Импорт датасета с Kaggle (owner/dataset)."""
    data = request.get_json() or {}
    slug = data.get("slug", "").strip()
    if not slug:
        return jsonify({"error": "Укажите slug датасета Kaggle"}), 400
    try:
        info = ml_service.import_kaggle_dataset(slug, data.get("file_name", ""))
        return jsonify({"ok": True, "dataset": info})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/ml/dataset/save", methods=["POST"])
@login_required
def api_ml_dataset_save():
    """Сохраняет копию датасета в data/ и university.csv."""
    try:
        path = ml_service.save_dataset_copy()
        return jsonify({"ok": True, "path": path})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/ml/train", methods=["POST"])
@login_required
def api_ml_train():
    """Запуск обучения RuBERT (.fit) в фоновом потоке."""
    data = request.get_json() or {}

    def release_models():
        ml_service.unload_models()
        chatbot.intent_classifier.unload()

    def reload_models():
        ml_service.reload_default_model()
        chatbot.intent_classifier.reload()

    try:
        status = ml_service.start_training(
            epochs=data.get("epochs", 10),
            batch_size=data.get("batch_size", 16),
            before_train=release_models,
            after_train=reload_models,
        )
        return jsonify({"ok": True, "training": status})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/ml/train/status")
@login_required
def api_ml_train_status():
    return jsonify(ml_service.get_training_status())


@app.route("/api/ml/model/upload", methods=["POST"])
@login_required
def api_ml_model_upload():
    """Загрузка обученной модели model.pt."""
    if "file" not in request.files:
        return jsonify({"error": "Файл не выбран"}), 400
    f = request.files["file"]
    try:
        result = ml_service.load_model_file(f, f.filename)
        chatbot.intent_classifier.reload()
        return jsonify({"ok": True, **result})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/ml/model/reload", methods=["POST"])
@login_required
def api_ml_model_reload():
    """Перезагрузка model.pt из репозитория."""
    result = ml_service.reload_default_model()
    chatbot.intent_classifier.reload()
    return jsonify({"ok": True, **result})


@app.route("/api/ml/predict", methods=["POST"])
@login_required
def api_ml_predict():
    """Применение модели: классификация текста пользователя."""
    data = request.get_json() or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Пустой текст"}), 400
    threshold = float(data.get("threshold", 0.5))
    result = ml_service.predict(text, threshold=threshold)
    return jsonify(result)


@app.route("/api/ml/evaluate", methods=["POST"])
@login_required
def api_ml_evaluate():
    """Сравнение вариантов моделей и сохранение метрик."""
    try:
        result = ml_service.evaluate_variants()
        return jsonify({"ok": True, "comparison": result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/ml/metrics")
@login_required
def api_ml_metrics():
    return jsonify(ml_service.get_metrics())


@app.route("/ml/confusion_matrix.png")
@login_required
def ml_confusion_matrix():
    path = os.path.join(BASE_DIR, "confusion_matrix.png")
    if os.path.exists(path):
        return send_from_directory(BASE_DIR, "confusion_matrix.png")
    return jsonify({"error": "Матрица ошибок ещё не построена"}), 404


def _get_lan_ip():
    """Локальный IP в сети (для доступа с других устройств)."""
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return None


def _firewall_rule_exists(port):
    """Проверяет, есть ли правило брандмауэра для порта (Windows)."""
    import subprocess
    try:
        r = subprocess.run(
            ["netsh", "advfirewall", "firewall", "show", "rule", f"name=MUIV Web {port}"],
            capture_output=True, text=True, timeout=5,
        )
        return r.returncode == 0 and "MUIV Web" in (r.stdout or "")
    except Exception:
        return False


def main():
    # 0.0.0.0 — слушать все интерфейсы (доступ по LAN и внешнему IP)
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", 8080))
    debug = os.environ.get("DEBUG", "false").lower() == "true"
    lan_ip = _get_lan_ip()
    print(f"\n{'='*50}")
    print(f"  МУИВ — веб-интерфейс запущен")
    print(f"  Локально:     http://127.0.0.1:{port}")
    if lan_ip:
        print(f"  >>> С ДРУГОГО УСТРОЙСТВА (та же Wi-Fi): http://{lan_ip}:{port}")
    print(f"  Слушает:      {host}:{port}")
    if host == "0.0.0.0" and not _firewall_rule_exists(port):
        print(f"  [!] Брандмауэр: запустите open_firewall.bat (от администратора)")
    print(f"  Логин: student/student или admin/admin")
    print(f"  ML-лаборатория: /ml")
    if host == "0.0.0.0":
        print(f"  Для доступа из интернета: проброс порта {port} на роутере + firewall")
    print(f"{'='*50}\n")
    # reloader отключён: PyTorch/ML + auto-reload на Windows вызывает падение процесса
    app.run(host=host, port=port, debug=debug, use_reloader=False, threaded=True)


if __name__ == "__main__":
    main()
