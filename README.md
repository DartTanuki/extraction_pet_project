# Resume Parser with PEFT

Pet-проект по извлечению структурированных данных из англоязычных резюме с помощью LLM и parameter-efficient fine-tuning.

Модель получает текст резюме и возвращает JSON с целевой позицией, summary, опытом работы, образованием и навыками. Основная задача проекта — сравнить zero-shot prompting, LoRA и QLoRA и понять, насколько дообучение улучшает качество при ограниченных вычислительных ресурсах.

## Что реализуется

- подготовка и очистка датасета резюме;
- генерация synthetic labels с помощью LLM-teacher;
- автоматическая проверка JSON-схемы и grounding;
- обучение student-моделей с LoRA и QLoRA;
- сравнение качества, скорости и потребления памяти;
- анализ ошибок на вручную проверенном test-сете.

## Постановка задачи

**Вход:** текст резюме в формате plaintext.

**Выход:** JSON фиксированной структуры.

```json
{
  "resume_position": "Designer",
  "summary": "Summary Text",
  "experience": [
    {
      "experience_position": "CEO",
      "date": {
        "from_date": "2015",
        "to_date": "2016"
      },
      "position_description": "Text about this experience"
    }
  ],
  "education": [
    {
      "education_position": "Bachelor in Design",
      "education_year": "2015",
      "education_place": "University of Phoenix"
    }
  ],
  "skills": ["Adobe Photoshop", "Canva", "Figma"]
}
```

## Датасет

Используется [Kaggle Resume Dataset](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset/data), содержащий около 2,5 тысяч англоязычных резюме из разных профессиональных категорий.

Основные поля исходного файла:

- `ID` — идентификатор резюме;
- `Resume_str` — текст резюме;
- `Category` — профессиональная категория.

`Category` используется только для стратификации и анализа результатов. Модель не получает её на вход.

Датасет обезличен: названия компаний и географические данные заменены placeholder-токенами вроде `Company Name`, `City` и `State`. Поэтому эти поля не включены в итоговую схему.

## Подготовка данных

Перед разметкой выполняется минимальная очистка текста:

- исправление mojibake;
- Unicode-нормализация;
- нормализация пробелов и переносов строк.

```bash
python clean_raw.py resume_clean.csv resume_fixed.csv
```

Очистка применяется до разбиения данных и teacher-разметки, чтобы train, validation и test использовали одинаковую версию текста.

## Synthetic labeling

Train-разметка создаётся с помощью `Qwen2.5-32B-Instruct-AWQ`, запущенной через vLLM на NVIDIA A100.

Teacher-модель получает строгий prompt с правилами извлечения:

- `resume_position` берётся только из заголовка резюме;
- `summary` и `position_description` копируются из исходного текста без перефразирования;
- даты сохраняются в исходном формате;
- ongoing employment нормализуется в `Current`;
- отсутствующее значение записывается как `""`;
- отсутствующая секция записывается как `[]`;
- placeholder-токены не должны попадать в итоговый JSON;
- модель не должна добавлять новые ключи.

Пилотная разметка:

```bash
python label_vllm_fixed.py \
  --csv resume_fixed.csv \
  --out pilot_labels.jsonl \
  --failed pilot_failed.jsonl \
  --limit 100
```

Сначала размечается небольшая выборка. После ручной проверки prompt корректируется, и только затем запускается полная разметка.

## Проверка разметки

Synthetic labels проходят несколько фильтров.

### Schema validation

Проверяются:

- наличие всех обязательных полей;
- правильные типы значений;
- отсутствие лишних ключей;
- корректная вложенность объектов и списков.

### Grounding check

Каждое извлечённое значение проверяется на наличие в исходном резюме после небольшой нормализации пробелов и регистра.

```bash
python grounding_check.py labels.jsonl resume_fixed.csv
```

Grounding помогает находить галлюцинации и перефразирование, но не заменяет ручную проверку: модель может пропустить запись опыта и всё равно пройти grounding.

### Placeholder check

Дополнительно проверяется, что в labels не осталось `Company Name`, `City`, `State` и повреждённых символов.

```bash
python check_placeholders.py labels.jsonl
```

## Разбиение данных

Планируется два режима оценки:

- **IID split** — все категории встречаются в train и test;
- **Category-OOD split** — несколько категорий полностью исключаются из train и используются для проверки переноса на новые типы резюме.

Test-set размечается или полностью проверяется вручную и не используется при настройке prompt и гиперпараметров.

## Эксперименты

Планируемые подходы:

1. Zero-shot prompting.
2. Few-shot prompting.
3. LoRA.
4. QLoRA.

Для PEFT-конфигураций сравниваются:

- rank `r`;
- набор target modules;
- FP16/BF16 и NF4;
- число обучаемых параметров;
- peak GPU memory;
- время обучения и инференса.

Student-модели обучаются на NVIDIA T4 16 GB. Full fine-tuning не рассматривается, поскольку проект сфокусирован на доступных и воспроизводимых PEFT-методах.

## Метрики

Основные метрики:

- JSON validity rate;
- schema validity rate;
- exact match для простых полей;
- precision, recall и F1 для списков;
- token-level F1 для длинных текстовых полей;
- micro-F1 и macro-F1;
- unsupported value rate;
- peak VRAM и inference latency.

Главный критерий успеха — PEFT-модель должна показать устойчивое улучшение относительно zero-shot baseline на вручную проверенном test-сете.

Для ключевых сравнений планируется использовать paired bootstrap confidence intervals и несколько random seeds.


## Вычислительные ресурсы

### Teacher labeling

- NVIDIA A100;
- vLLM;
- Qwen2.5-32B-Instruct-AWQ.

### Student fine-tuning

- NVIDIA T4 16 GB;
- LoRA / QLoRA;
- mixed precision;
- gradient checkpointing при необходимости.