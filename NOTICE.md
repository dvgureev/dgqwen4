# Происхождение компонентов и лицензии

## dgqwen4

Copyright (c) 2026 Dmitry Gureev

Авторский код dgqwen4, включая ядра CUDA, C++ и Triton, инструменты сборки, сценарии запуска и тесты, распространяется по [лицензии MIT](LICENSE). При распространении копий или существенных частей этого кода сохраните уведомление об авторском праве и текст MIT.

В `benchmarks/agent.py`, `benchmarks/client.py` и `benchmarks/contexts.py` адаптированы [сценарии dgscriptguard](https://github.com/dvgureev/dgscriptguard/tree/865cfa7ff0545a301e04f6a64eaddc57b007d6da/benchmarks). У них тот же правообладатель. [Исходная лицензия dgscriptguard](https://github.com/dvgureev/dgscriptguard/blob/865cfa7ff0545a301e04f6a64eaddc57b007d6da/LICENSE) полностью совпадает с файлом `LICENSE` в этом проекте.

## vLLM

Copyright contributors to the vLLM project

В `patches/` есть фрагменты [vLLM](https://github.com/vllm-project/vllm) версии `0.1.dev26393+gf247de72b`. Для исходного кода vLLM действует [Apache License 2.0](licenses/Apache-2.0.txt). В [engine.lock.json](engine.lock.json) указаны точный образ, имена патчей, пути к модулям и SHA-256 файлов до и после изменений.

У каждого из 12 изменённых файлов сохранены исходные заголовки SPDX. Добавленная строка `Modified by the dgqwen4 project` указывает, кто и для чего изменил файл. Она видна как в патче, так и в установленном модуле.

| Патчи | Что изменено в vLLM |
|---|---|
| `mtp.patch`, `utils.patch` | Словарь черновой головы и инициализация выходной проекции |
| `cuda_communicator.patch` | Обмен между двумя процессами тензорного параллелизма |
| `model.patch`, `hyperconnection.patch`, `fused_moe.patch` | Проекции, гиперсвязи и вычисления экспертов |
| `qsa_indexer.patch` | Выбор блоков разреженного внимания |
| `qwen_gdn_linear_attn.patch` | Повторное выполнение операций Gated DeltaNet в CUDA Graph |
| `checkpoint.patch`, `kv_cache_manager.patch`, `scheduler.patch`, `model_runner.patch` | Сохранение и восстановление состояния между ходами, выбор числа предложений MTP |

В исходных модулях `cuda_communicator.py` и `fused_moe.py` сохранены ссылки авторов vLLM на [QuickReduce](https://github.com/mk1-project/quickreduce) и [SGLang](https://github.com/sgl-project/sglang/pull/2628). При распространении изменённых файлов сохраняйте относящиеся к ним уведомления, отметки об изменениях и копию Apache License 2.0.

## Qwen4 и ScriptGuard

Copyright 2026 Alibaba Cloud

Модель, токенизатор и код модели загружаются отдельно. В [model.lock.json](model.lock.json) зафиксированы версии и контрольные суммы. Все перечисленные ниже ревизии содержат один и тот же текст лицензии Apache 2.0 с уведомлением Alibaba Cloud.

| Компонент | Источник и условия |
|---|---|
| Основные веса FP8, токенизатор и [штатный ScriptGuard](https://huggingface.co/cloud19/Qwen4-35B-A3B-Uncensored-FP8/tree/d2f8f01cd27a06dc3f77879f3aab8fa7e2344650/extras/script_guard) | [cloud19/Qwen4-35B-A3B-Uncensored-FP8](https://huggingface.co/cloud19/Qwen4-35B-A3B-Uncensored-FP8/blob/d2f8f01cd27a06dc3f77879f3aab8fa7e2344650/LICENSE) |
| Официальное обновление MTP | [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/96ea0a8503cae69ab63ba4710bce595e50d2998e/LICENSE) |
| Модель, от которой получена версия cloud19 | [OpenUncensored/Qwen4-35B-A3B-Uncensored](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored/blob/15ce532f46dc7bf6a542b48f87fc869454c16046/LICENSE) |
| Базовая модель | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/LICENSE) |

При локальной подготовке `weights.py` заменяет тензоры `mtp.*` в частях 31, 32 и 33 из 33 и добавляет пустое поле метаданных. Остальные тензоры сохраняются. Оба профиля работают с одинаковыми подготовленными весами. Оригинальная лицензия модели находится в `data/model/LICENSE` на хосте и `/model/LICENSE` в работающем контейнере. При отдельном распространении весов сохраните их лицензию и атрибуцию и обозначьте изменения в каждом изменённом файле.

## Базовый образ и внешние библиотеки

Исходники проекта поставляются без образа, весов, драйверов и скомпилированных библиотек. Docker получает [vllm/vllm-openai](https://hub.docker.com/r/vllm/vllm-openai) по digest из `engine.lock.json`. Лицензия MIT проекта распространяется только на авторские материалы. Для программ внутри образа действуют условия их поставщиков.

- При сборке используются [CUDA Toolkit 13.2 и cuBLASLt](https://docs.nvidia.com/cuda/archive/13.2.0/eula/index.html), а также заголовки [CCCL, включая CUB и libcu++](https://github.com/NVIDIA/cccl/blob/main/LICENSE).
- Исполнение и загрузка модели используют [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE), [Triton](https://github.com/triton-lang/triton/blob/main/LICENSE), [NumPy](https://numpy.org/doc/stable/license.html) и [Hugging Face Hub](https://github.com/huggingface/huggingface_hub/blob/main/LICENSE). Точные версии и сопровождающие уведомления доступны в базовом образе.
- В базовом образе сохранён файл `/NGC-DL-CONTAINER-LICENSE`. При передаче готового образа или предоставлении сервиса учитывайте [условия NVIDIA для контейнеров](https://developer.download.nvidia.com/licenses/NVIDIA_Deep_Learning_Container_License.pdf), условия компонентов и [лицензию драйвера](https://www.nvidia.com/en-us/drivers/nvidia-license/linux/). Пункты 2.7 и 2.8 лицензии драйвера содержат ограничения для коммерческого хостинга и размещения GeForce или Titan в дата-центрах.

Для компонентов NVIDIA в собранном образе приводим уведомление из раздела 2(b) лицензии контейнера.

> This software contains source code provided by NVIDIA Corporation.

В ускоренном образе `LICENSE`, `NOTICE.md`, `licenses/Apache-2.0.txt` и оба манифеста доступны в `/usr/local/share/doc/dgqwen4/`. Эти документы дополняют исходные уведомления поставщиков.

Имена проектов и продуктов приведены для обозначения совместимости и происхождения компонентов. dgqwen4 — независимый проект.
