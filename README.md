# Суть
AI агент доступный по апи имеет вокруг себя лишь минимальные обвзяки харнесса.
Цель дать агенту тулзы для работы с различными форматами входных данных, что бы не забивать контекст написанием в 10-ый раз просмотрщика *.docx
# Установка
Требуется Python 3.13 или новее.

```bash
uv tool install .
agentkit --help
```
Для разработки:
```bash
uv tool install --editable .
```

Для OCR можно выбрать один из двух вариантов:

```bash
uv tool install --python 3.13 ".[ocr]"
uv tool install --python 3.13 ".[ocr-lite]"
```

`[ocr]` подключает RapidOCR с ONNX Runtime. `[ocr-lite]` подключает RapidOCRLite для совместимых моделей PP-OCRv6. Оба пакета используют модуль `rapidocr`, поэтому для одного окружения выбирается один вариант.

Путь к конфигу OCR можно передать через `--config`. Команда использует профиль `default_model` из этого файла.

```bash
agentkit image ocr screenshot.png --config ./ocr.json --out text.json
```

Без `--out` команда выводит JSON в stdout. В отчёте есть общий текст, строки с оценками уверенности и их координаты в исходном изображении. `--region x1,y1,x2,y2` ограничивает область. `--rec-size WIDTH HEIGHT` задаёт размер входа распознавателя для моделей, которым он нужен. Базовая установка обходится без OCR-библиотек. Для вызова OCR нужны выбранный бэкенд и подготовленные файлы модели.

Если OCR замечает подозрительное смешение кириллицы и латиницы внутри слова или в инициалах, либо знак `№` внутри слова, в отчёте появляется `warnings` с кодом, фрагментом текста и номером элемента `lines` с единицы. Распознанный текст сохраняется в исходном виде.

При использовании профиля поле `model` показывает его имя, в том числе при выборе по умолчанию. Несколько изображений или один каталог можно обработать за один вызов.

```bash
agentkit image ocr page-01.png page-02.png --model eslav --out text.json
agentkit image ocr ./pages --region 20,30,800,600
```

Файлы из каталога обрабатываются по имени без обхода вложенных каталогов. Модель загружается один раз, а `--region` применяется к каждому изображению. Пакетный отчёт содержит `results` с результатом или ошибкой для каждого файла. Если какой-либо файл не удалось обработать, команда всё равно выдаёт отчёт и завершается с кодом 1.

В [`ocr.json.example`](src/agentkit/ocr.json.example) настроены два профиля для `[ocr]`. По умолчанию используется `eslav` для русского и английского. Профиль `en` использует отдельный английский распознаватель.

Чтобы включить профили, скопируйте `ocr.json.example` в `ocr.json` в той же папке.

AgentKit читает OCR-конфиг из `site-packages/agentkit/ocr.json`. При editable-установке сначала проверяется `ocr.json` рядом с `pyproject.toml`, затем `src/agentkit/ocr.json`. Команда `agentkit image ocr-models` показывает путь к конфигу. Другой файл можно указать через `--config`, а относительные пути к моделям отсчитываются от папки конфига.

Файлы для выбранных профилей нужно положить в `models/ocr` рядом с конфигом:

- Общий детектор [`ch_PP-OCRv5_det_mobile.onnx`](https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/det/ch_PP-OCRv5_det_mobile.onnx).
- Для `eslav` нужны [`eslav_PP-OCRv5_rec_mobile.onnx`](https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec/eslav_PP-OCRv5_rec_mobile.onnx) и [`ppocrv5_eslav_dict.txt`](https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/main/ppocr/utils/dict/ppocrv5_eslav_dict.txt).
- Для `en` нужны [`en_PP-OCRv5_rec_mobile.onnx`](https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec/en_PP-OCRv5_rec_mobile.onnx) и [`ppocrv5_en_dict.txt`](https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/main/ppocr/utils/dict/ppocrv5_en_dict.txt).

```bash
agentkit image ocr-models
agentkit image ocr screenshot.png
agentkit image ocr screenshot.png --model en --out text.json
```

`ocr-models` выводит настройки профилей даже без OCR-библиотек. Для распознавания должен быть установлен бэкенд выбранного профиля. `languages` помогает выбрать профиль из списка, а язык распознавания задают веса и словарь.

# Зависимости
- Pillow
- pypdfium2
- python-docx
- lxml

Для рендеринга DOCX на Windows требуется Microsoft Word
# Упрощенная структура
```
─src/agentkit
    cli.py              # интерфейс командной строки для доступа к инструментам
    └───image           # модуль с инcтрументами для изображений
        annotate.py     # нарисовать на ихображении простой геометрический объект
        cli.py          # регистрация инструментов для изображений
        crop.py         # обрезать изображение
        diff.py         # сравнить два изображения и выделить различия
        find.py         # найти области заданного цвета
        grid.py         # наложить сетку на изображения с отметкой координат
        info.py         # информация об изображении(размер)
        ocr.py          # распознать текст с локальными моделями
        pipeline.py     # выполнить несколько преобразований и сохранить только итог
        resize.py       # изменить размер изображения с учетом пропорций
        rotate.py       # повернуть изображение
        sample.py       # получить цвета пикселей и статистику цветов области
        sheet.py        # объеденить несколько изображений в сетку
    └───pdf             # модуль с инcтрументами для pdf
        info.py         # получить информацию о pdf
        render.py       # рендерит страницу/страницы с указанным dpi
        text.py         # извлекает доступный текстовый слой
    └── docx/           # модуль для работы с word (render windows only)
        structure.py    # Структура и форматирование
        render.py       # Рендеринг страниц
```
# Политика image-инструментов
- Геометрические преобразования выполняются в пространстве хранимых пикселей.
- EXIF Orientation автоматически не применяется.
- Сохранение метаданных, включая EXIF, ICC и DPI, не гарантируется.

Несколько преобразований одного изображения можно объединить в цепочку:
```bash
agentkit image pipeline input.png --step "crop 0 0 100 80" --step "rotate 90" --step "resize 0.5" --out result.png
```
Шаги выполняются по порядку. Координаты относятся к изображению на текущем шаге.

# Ограничения PDF

Команды `pdf info`, `pdf text` и `pdf render` принимают PDF до 150 МиБ. Для каждого выходного PNG или JSON действует лимит 100 МиБ.

# DEV COMMANDS
```bash
ruff check --fix --diff # посмотреть безопасные правки
ruff check --fix # применить
uv run ty check	# проверить весь проект
```
