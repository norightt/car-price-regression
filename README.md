# Car price regression — ML HW1

## Запуск
1. Установить Python 3.11 или 3.12 и зависимости: `pip install -r requirements.txt`.
2. Открыть `HW1_solved.ipynb` в Jupyter или Colab (в Colab загрузить также `preprocess.py` и `requirements.txt`). Выполнить все ячейки сверху вниз, сохранить outputs. При первой установке зависимостей перезапустить kernel при необходимости.
3. Последняя ячейка создаёт `model.pickle`, `eda.csv`, `RESULTS.md`. Добавить эти файлы и ноутбук с outputs в GitHub.
4. Локально: `streamlit run app.py` из корня проекта.
5. В Streamlit Community Cloud выбрать New app, репозиторий, ветку и `app.py`. Проверить публичную ссылку, добавить её в этот README.

## Содержание
- EDA, парсинг характеристик, обработка дубликатов и пропусков.
- OLS, Lasso, ElasticNet, L0 best subset selection и Ridge; сравнение по R², MSE и двум бизнес-метрикам.
- OHE и новые признаки, выбор финального пайплайна по CV на train.
- Streamlit: CSV-инференс, EDA и коэффициенты.

Фактические метрики и выводы создаются в `RESULTS.md` после запуска ноутбука. 
