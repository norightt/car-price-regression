from pathlib import Path
import pickle
import pandas as pd
import streamlit as st
from preprocess import RAW_COLUMNS

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Car price prediction', layout='wide')
st.title('Прогноз стоимости автомобиля')
missing_files = [name for name in ('model.pickle', 'eda.csv') if not (ROOT / name).is_file()]
if missing_files:
    st.error('Отсутствуют файлы: ' + ', '.join(missing_files))
    st.stop()
@st.cache_resource
def load_model():
    with open(ROOT / 'model.pickle', 'rb') as f:
        return pickle.load(f)
@st.cache_data
def load_eda():
    return pd.read_csv(ROOT / 'eda.csv')

section = st.radio('Раздел', ['Прогноз', 'EDA', 'Коэффициенты'], horizontal=True, label_visibility='collapsed')

if section == 'Прогноз':
    st.write('Загрузите CSV с исходными характеристиками (единицы измерения как в обучающих данных).')
    st.caption(', '.join(RAW_COLUMNS))
    example = pd.DataFrame([dict(name='Maruti Swift', year=2015, km_driven=60000, fuel='Petrol', seller_type='Individual', transmission='Manual', owner='First Owner', mileage='18 kmpl', engine='1197 CC', max_power='82 bhp', torque='115Nm@ 4000rpm', seats=5)])
    st.download_button('Скачать пример CSV', example.to_csv(index=False), 'example.csv', 'text/csv')
    file = st.file_uploader('CSV-файл', type='csv')
    if file is not None:
        try:
            data = pd.read_csv(file)
            missing = sorted(set(RAW_COLUMNS) - set(data.columns))
            if missing:
                st.error('Не хватает столбцов: ' + ', '.join(missing))
            elif data.empty:
                st.warning('Файл не содержит строк.')
            else:
                with st.spinner('Расчёт прогноза...'):
                    model = load_model()['model']
                    result = data.copy()
                    result['predicted_price'] = model.predict(data[RAW_COLUMNS]).round(2)

                st.success('Прогноз успешно выполнен!')

                if len(result) == 1:
                    price = result['predicted_price'].iloc[0]
                    st.metric(
                        'Прогнозируемая стоимость автомобиля',
                        f'{price:,.2f}'.replace(',', ' ')
                    )
                    st.caption('Стоимость в единицах исходного датасета.')
                else:
                    st.metric('Количество оценённых автомобилей', len(result))

                columns = ['name', 'predicted_price'] + [
                    c for c in result.columns
                    if c not in ['name', 'predicted_price']
                ]
                result = result[columns]
                st.dataframe(result, hide_index=True)
                if (result['predicted_price'] < 0).any():
                    st.warning('Линейная модель иногда выдаёт отрицательные прогнозы.')
                st.download_button('Скачать прогнозы', result.to_csv(index=False), 'predictions.csv', 'text/csv')
        except Exception as e:
            st.error(f'Не удалось обработать файл: {e}')
elif section == 'EDA':
    import matplotlib.pyplot as plt
    import seaborn as sns

    eda = load_eda()
    col = st.selectbox('Числовой признак', eda.columns)
    fig, ax = plt.subplots()
    ax.hist(eda[col].dropna(), bins=35)
    ax.set(xlabel=col, ylabel='Количество')
    st.pyplot(fig)
    plt.close(fig)
    col2 = st.selectbox('Связь с ценой', [c for c in eda if c != 'selling_price'])
    fig, ax = plt.subplots()
    ax.scatter(eda[col2], eda['selling_price'], alpha=.25, s=8)
    ax.set(xlabel=col2, ylabel='selling_price')
    st.pyplot(fig)
    plt.close(fig)
    st.subheader('Корреляционная матрица')

    fig, ax = plt.subplots(figsize=(10, 7))

    sns.heatmap(
        eda.corr(numeric_only=True),
        annot=True,
        fmt='.2f',
        cmap='coolwarm',
        center=0,
        ax=ax
    )

    st.pyplot(fig)
    plt.close(fig)
elif section == 'Коэффициенты':
    import matplotlib.pyplot as plt

    try:
        bundle = load_model()
    except Exception as e:
        st.error(f'Не удалось загрузить модель: {e}')
        st.stop()
    weights = pd.Series(bundle['coefficients'], index=bundle['feature_names'])
    n = st.slider('Количество признаков', 5, max(5, min(50, len(weights))), min(20, len(weights)))
    selected = weights.loc[weights.abs().nlargest(n).index].sort_values()
    fig, ax = plt.subplots(figsize=(8, max(4, n*.28)))
    selected.plot.barh(ax=ax)
    ax.set_xlabel('Коэффициент регрессии')
    st.pyplot(fig)
    plt.close(fig)
    st.caption('Числовые признаки стандартизованы, OHE-признаки бинарны. Коэффициенты показывают условные ассоциации, а не причинный эффект.')
