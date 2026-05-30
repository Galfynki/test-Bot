"""
Сервис машинного обучения для веб-интерфейса МУИВ.
Загрузка данных, обучение RuBERT, сохранение model.pt, инференс и сравнение моделей.
"""
import json
import os
import shutil
import threading
from datetime import datetime
from urllib.parse import urlparse

import pandas as pd

try:
    import requests
    REQUESTS_OK = True
except ImportError:
    REQUESTS_OK = False

try:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from model import (
        INTENTS, INTENT_ID_TO_HANDLER, INTENT_HANDLER_TO_NAME,
        load_csv_qa, generate_all_examples, get_intent_by_keywords,
        evaluate_keyword_baseline, train_and_evaluate,
        load_model_from_pt, save_model_pt,
    )
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False
    torch = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASET = os.path.join(BASE_DIR, "university.csv")
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_PT = os.path.join(BASE_DIR, "model.pt")
MODEL_HF_DIR = os.path.join(BASE_DIR, "rubert_intent_model_final")
METRICS_FILE = os.path.join(BASE_DIR, "model_metrics.json")
CONFUSION_IMG = os.path.join(BASE_DIR, "confusion_matrix.png")

os.makedirs(DATA_DIR, exist_ok=True)


class MLService:
    """Управление ML-пайплайном: данные → обучение → сохранение → применение."""

    def __init__(self):
        self.dataset_path = DEFAULT_DATASET
        self._lock = threading.Lock()
        self._train_thread = None
        self.status = {
            "running": False,
            "progress": 0,
            "message": "Готов к работе",
            "error": None,
            "last_metrics": None,
        }
        # Загруженная для инференса модель (отдельно от чат-бота)
        self._model = None
        self._tokenizer = None
        self.device = torch.device("cuda" if torch and torch.cuda.is_available() else "cpu") if torch else "cpu"
        self._try_load_active_model()

    def _try_load_active_model(self):
        """Пробует загрузить model.pt или каталог HuggingFace при старте."""
        if not ML_AVAILABLE:
            return
        try:
            self._model, self._tokenizer = load_model_from_pt(MODEL_PT, MODEL_HF_DIR)
            self._model.to(self.device)
            self._model.eval()
        except Exception:
            self._model = None
            self._tokenizer = None

    def unload_models(self):
        """Выгружает модель из памяти, чтобы можно было перезаписать model.pt."""
        if self._model is not None:
            del self._model
        if self._tokenizer is not None:
            del self._tokenizer
        self._model = None
        self._tokenizer = None
        import gc
        gc.collect()
        if torch and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def get_capabilities(self):
        """Возвращает доступность библиотек и устройства."""
        return {
            "ml_available": ML_AVAILABLE,
            "device": str(self.device),
            "cuda": bool(torch and torch.cuda.is_available()),
            "requests": REQUESTS_OK,
        }

    def get_dataset_info(self):
        """Информация о текущем датасете для обучения."""
        path = self.dataset_path
        if not os.path.exists(path):
            return {"path": path, "exists": False, "rows": 0, "columns": []}
        df = pd.read_csv(path, encoding="utf-8-sig")
        preview = df.head(5).fillna("").to_dict(orient="records")
        return {
            "path": path,
            "exists": True,
            "rows": len(df),
            "columns": list(df.columns),
            "unique_questions": int(df["question"].nunique()) if "question" in df.columns else 0,
            "preview": preview,
        }

    def save_dataset_copy(self, dest_name=None):
        """Сохраняет копию датасета в каталог data/ для сдачи в репозиторий."""
        if not os.path.exists(self.dataset_path):
            raise FileNotFoundError("Датасет не найден")
        dest_name = dest_name or f"training_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        dest = os.path.join(DATA_DIR, dest_name)
        shutil.copy2(self.dataset_path, dest)
        # Также поддерживаем основной файл university.csv
        shutil.copy2(self.dataset_path, DEFAULT_DATASET)
        return dest

    def load_dataset_from_upload(self, file_storage, filename):
        """Загружает CSV/JSON с обучающими данными из локального файла."""
        safe = os.path.basename(filename)
        dest = os.path.join(DATA_DIR, safe)
        file_storage.save(dest)
        if safe.endswith(".json"):
            with open(dest, "r", encoding="utf-8") as f:
                data = json.load(f)
            df = pd.DataFrame(data)
        else:
            df = pd.read_csv(dest, encoding="utf-8-sig")
        if "question" not in df.columns or "answer" not in df.columns:
            raise ValueError("Файл должен содержать столбцы question и answer")
        out = os.path.join(DATA_DIR, "training_dataset.csv")
        df.to_csv(out, index=False, encoding="utf-8-sig")
        self.dataset_path = out
        shutil.copy2(out, DEFAULT_DATASET)
        return self.get_dataset_info()

    def import_dataset_from_url(self, url):
        """Импорт CSV/JSON по URL (облачное хранилище, прямая ссылка)."""
        if not REQUESTS_OK:
            raise RuntimeError("Установите requests для загрузки по URL")
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        ext = os.path.splitext(urlparse(url).path)[1].lower() or ".csv"
        dest = os.path.join(DATA_DIR, f"imported{ext}")
        with open(dest, "wb") as f:
            f.write(resp.content)
        if ext == ".json":
            df = pd.read_json(dest)
        else:
            df = pd.read_csv(dest, encoding="utf-8-sig")
        if "question" not in df.columns or "answer" not in df.columns:
            raise ValueError("Датасет должен содержать question и answer")
        out = os.path.join(DATA_DIR, "training_dataset.csv")
        df.to_csv(out, index=False, encoding="utf-8-sig")
        self.dataset_path = out
        shutil.copy2(out, DEFAULT_DATASET)
        return self.get_dataset_info()

    def import_kaggle_dataset(self, kaggle_slug, file_name=""):
        """
        Импорт с Kaggle: slug вида 'owner/dataset'.
        Требует настроенный kaggle.json (~/.kaggle/kaggle.json).
        """
        try:
            from kaggle.api.kaggle_api_extended import KaggleApi
        except ImportError:
            raise RuntimeError("Установите kaggle: pip install kaggle")
        api = KaggleApi()
        api.authenticate()
        dest_dir = os.path.join(DATA_DIR, "kaggle")
        os.makedirs(dest_dir, exist_ok=True)
        api.dataset_download_files(kaggle_slug, path=dest_dir, unzip=True)
        # Ищем CSV в распакованных файлах
        csv_files = [f for f in os.listdir(dest_dir) if f.endswith(".csv")]
        if file_name:
            target = file_name
        elif csv_files:
            target = csv_files[0]
        else:
            raise FileNotFoundError("В датасете Kaggle не найден CSV")
        src = os.path.join(dest_dir, target)
        df = pd.read_csv(src, encoding="utf-8-sig")
        if "question" not in df.columns or "answer" not in df.columns:
            # Пробуем первые два столбца
            cols = list(df.columns)
            if len(cols) >= 2:
                df = df.rename(columns={cols[0]: "question", cols[1]: "answer"})
            else:
                raise ValueError("Не удалось определить столбцы question/answer")
        out = os.path.join(DATA_DIR, "training_dataset.csv")
        df.to_csv(out, index=False, encoding="utf-8-sig")
        self.dataset_path = out
        shutil.copy2(out, DEFAULT_DATASET)
        return self.get_dataset_info()

    def get_training_status(self):
        """Текущий статус фонового обучения."""
        with self._lock:
            return dict(self.status)

    def start_training(self, epochs=10, batch_size=16, before_train=None, after_train=None):
        """Запускает обучение в отдельном потоке (не блокирует веб-сервер)."""
        if not ML_AVAILABLE:
            raise RuntimeError("Установите torch, transformers, scikit-learn, pandas")
        with self._lock:
            if self.status["running"]:
                raise RuntimeError("Обучение уже выполняется")
            self.status = {
                "running": True, "progress": 0,
                "message": "Старт обучения...", "error": None, "last_metrics": None,
            }

        def progress_cb(msg, pct=None):
            with self._lock:
                self.status["message"] = msg
                if pct is not None:
                    self.status["progress"] = pct

        def run():
            import sys
            for stream in (sys.stdout, sys.stderr):
                if hasattr(stream, "reconfigure"):
                    try:
                        stream.reconfigure(encoding="utf-8", errors="replace")
                    except Exception:
                        pass
            try:
                if before_train:
                    before_train()
                self.unload_models()
                import gc
                gc.collect()
                _, _, acc, metrics = train_and_evaluate(
                    csv_path=self.dataset_path,
                    epochs=int(epochs),
                    batch_size=int(batch_size),
                    pt_path=MODEL_PT,
                    hf_output_dir=MODEL_HF_DIR,
                    progress_callback=progress_cb,
                )
                self._try_load_active_model()
                if after_train:
                    after_train()
                with self._lock:
                    self.status["last_metrics"] = metrics
                    self.status["message"] = f"Готово. Точность: {acc:.4f}"
                    self.status["progress"] = 100
            except Exception as e:
                with self._lock:
                    self.status["error"] = str(e)
                    self.status["message"] = f"Ошибка: {e}"
            finally:
                with self._lock:
                    self.status["running"] = False

        self._train_thread = threading.Thread(target=run, daemon=True)
        self._train_thread.start()
        return self.get_training_status()

    def load_model_file(self, file_storage, filename):
        """Загружает model.pt или каталог модели из загруженного файла (.pt / .zip)."""
        if not ML_AVAILABLE:
            raise RuntimeError("ML-библиотеки недоступны")
        safe = os.path.basename(filename)
        if safe.endswith(".pt"):
            dest = MODEL_PT
            file_storage.save(dest)
            self._model, self._tokenizer = load_model_from_pt(dest, MODEL_HF_DIR)
        else:
            raise ValueError("Поддерживается загрузка файла model.pt")
        self._model.to(self.device)
        self._model.eval()
        return {"loaded": True, "path": MODEL_PT}

    def reload_default_model(self):
        """Перезагружает модель из model.pt / rubert_intent_model_final."""
        self._try_load_active_model()
        return {"loaded": self._model is not None}

    def predict(self, text, threshold=0.5):
        """Классификация интента — применение обученной модели."""
        if self._model is None or self._tokenizer is None:
            # Fallback: ключевые слова
            intent_id = get_intent_by_keywords(text)
            if intent_id == -1:
                return {"intent": None, "confidence": 0.0, "method": "keyword_baseline"}
            handler = INTENT_ID_TO_HANDLER.get(intent_id)
            return {
                "intent_id": intent_id,
                "intent": INTENT_HANDLER_TO_NAME.get(handler, handler),
                "handler": handler,
                "confidence": 0.5,
                "method": "keyword_baseline",
            }
        inputs = self._tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self._model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)
            conf, pred = torch.max(probs, dim=1)
        conf_val = float(conf.item())
        pred_id = int(pred.item())
        handler = INTENT_ID_TO_HANDLER.get(pred_id, "unknown")
        result = {
            "intent_id": pred_id,
            "intent": INTENTS.get(pred_id, {}).get("name", handler),
            "handler": handler if conf_val >= threshold else None,
            "confidence": conf_val,
            "method": "rubert_tiny2",
            "all_probs": {
                INTENTS[i]["name"]: float(probs[0][i].item()) for i in range(len(INTENTS))
            },
        }
        return result

    def evaluate_variants(self):
        """Сравнивает keyword-baseline и RuBERT на валидационной выборке."""
        if not ML_AVAILABLE:
            raise RuntimeError("ML-библиотеки недоступны")
        csv_questions, _ = load_csv_qa(self.dataset_path)
        examples = generate_all_examples(csv_questions)
        texts = [ex[0] for ex in examples]
        labels = [ex[1] for ex in examples]
        split = max(1, int(len(texts) * 0.2))
        val_texts, val_labels = texts[-split:], labels[-split:]

        keyword = evaluate_keyword_baseline(val_texts, val_labels)

        rubert_acc = None
        if self._model and self._tokenizer:
            preds = []
            for t in val_texts:
                r = self.predict(t, threshold=0.0)
                preds.append(r["intent_id"])
            rubert_acc = float(__import__("sklearn.metrics", fromlist=["accuracy_score"]).accuracy_score(
                val_labels, preds
            ))

        variants = {
            "keyword_baseline": keyword,
            "rubert_tiny2": {"accuracy": rubert_acc, "samples": len(val_texts)} if rubert_acc is not None else None,
        }
        payload = {
            "evaluated_at": datetime.now().isoformat(timespec="seconds"),
            "val_samples": len(val_texts),
            "variants": variants,
        }
        # Дополняем или создаём model_metrics.json
        existing = {}
        if os.path.exists(METRICS_FILE):
            with open(METRICS_FILE, "r", encoding="utf-8") as f:
                existing = json.load(f)
        existing["comparison"] = payload
        with open(METRICS_FILE, "w", encoding="utf-8") as f:
            json.dump(existing, f, ensure_ascii=False, indent=2)
        return payload

    def get_metrics(self):
        """Читает сохранённые метрики обучения."""
        if os.path.exists(METRICS_FILE):
            with open(METRICS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        # Метрики из trainer_state, если model_metrics.json ещё нет
        ts_path = os.path.join(BASE_DIR, "rubert_intent_model", "checkpoint-216", "trainer_state.json")
        if os.path.exists(ts_path):
            with open(ts_path, "r", encoding="utf-8") as f:
                ts = json.load(f)
            return {
                "source": "trainer_state",
                "best_accuracy": ts.get("best_metric"),
                "epochs": ts.get("epoch"),
            }
        return {}

    def get_model_info(self):
        """Информация о файлах модели в репозитории."""
        pt_size = os.path.getsize(MODEL_PT) if os.path.exists(MODEL_PT) else 0
        hf_exists = os.path.isdir(MODEL_HF_DIR)
        return {
            "model_pt": {"path": MODEL_PT, "exists": os.path.exists(MODEL_PT), "size_mb": round(pt_size / 1024 / 1024, 2)},
            "hf_dir": {"path": MODEL_HF_DIR, "exists": hf_exists},
            "loaded_in_memory": self._model is not None,
            "intents": {str(k): v["name"] for k, v in INTENTS.items()},
            "confusion_matrix": os.path.exists(CONFUSION_IMG),
        }


# Глобальный экземпляр для Flask
ml_service = MLService()
