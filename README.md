# Оцінка тональності відгуків: fine-tuning DistilBERT (Transformers)

Навчальний NLP-проєкт: дотренування (fine-tuning) трансформера для бінарної класифікації тональності відгуків на датасеті IMDB за допомогою бібліотек Hugging Face Transformers і PyTorch.

## Задача

За текстом відгуку передбачити його тональність:

- `1` — позитивний (Positive)
- `0` — негативний (Negative)

## Дані

[stanfordnlp/imdb](https://huggingface.co/datasets/stanfordnlp/imdb) (Hugging Face Datasets): відгуки на фільми з мітками тональності.

| Параметр | Значення |
|----------|----------|
| Використана вибірка | `train` (25 000 відгуків) |
| Поділ | 80% навчання / 20% тест (`train_test_split`, `random_state=42`) |
| Навчальних відгуків | 20 000 |
| Тестових відгуків | 5 000 |
| Для fine-tuning взято | перші 2 000 навчальних прикладів (для швидкості) |

## Модель

[`distilbert/distilbert-base-uncased-finetuned-sst-2-english`](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english): полегшена версія BERT, яка вже дотренована на SST-2 (тональність речень з відгуків на фільми). Ми дотреновуємо її на IMDB.

## Підхід

1. Завантаження IMDB із Hugging Face (`pd.read_parquet`).
2. Токенізація: `AutoTokenizer`, `truncation=True`, `max_length=256`.
3. Підготовка `TensorDataset` (`input_ids`, `attention_mask`, `labels`) і `DataLoader` (batch size 16).
4. Fine-tuning у власному циклі навчання PyTorch:
   - оптимізатор: `AdamW`, `lr = 5e-5`;
   - 2 епохи на підвибірці з 2 000 прикладів;
   - пристрій: GPU, якщо доступний, інакше CPU.
5. Оцінка на тестовій вибірці (5 000 відгуків): `accuracy_score`.
6. Перевірка на власному реченні та збереження моделі й токенізатора в `./distilbert-imdb-sentiment`.

## Результати

| Метрика | Значення |
|---------|----------|
| Accuracy (тест, 5 000 відгуків) | _впиши свій результат_ |

Приклад передбачення:

```python
text = "This movie was absolutely amazing"
# -> Positive
```

## Запуск

```bash
pip install transformers torch pandas scikit-learn pyarrow huggingface_hub
```

Рекомендовано запускати в Google Colab з GPU (Runtime → Change runtime type → T4 GPU): на CPU навчання й оцінка на 5 000 текстах дуже повільні.

Використання збереженої моделі:

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

path = "./distilbert-imdb-sentiment"
tokenizer = AutoTokenizer.from_pretrained(path)
model = AutoModelForSequenceClassification.from_pretrained(path)
model.eval()

inputs = tokenizer("Terrible plot and bad acting", return_tensors="pt", truncation=True)
with torch.no_grad():
    pred = torch.argmax(model(**inputs).logits, dim=1).item()
print("Positive" if pred == 1 else "Negative")
```

## Обмеження

- Базова модель уже дотренована на тональності (SST-2) схожого домену, тому висока точність частково походить від попереднього навчання, а не лише від наших 2 000 прикладів.
- Для швидкості використано лише 2 000 навчальних прикладів і 2 епохи.
- Відгуки обрізаються до 256 токенів, тож кінець довгих відгуків модель не бачить.
- Немає окремої валідаційної вибірки, тому гіперпараметри не підбиралися.
- Тест береться з того ж розподілу (IMDB), на відгуках інших доменів (товари, сервіси) якість може бути нижчою.

## Порівняння з класичним підходом

У попередньому проєкті тональність класифікувалась через TF-IDF + Logistic Regression на синтетичних даних. Трансформер враховує контекст слів і працює на реальних відгуках, але вимагає значно більше обчислень.

## Можливі покращення

- Збільшити навчальну вибірку та кількість епох, додати валідаційну вибірку.
- Використати `Trainer` з Hugging Face замість власного циклу.
- Додати learning rate scheduler і `weight_decay`.
- Порівняти з базовою моделлю без fine-tuning та з TF-IDF + LogisticRegression на тих самих даних IMDB.
